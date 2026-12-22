//! Patterns of one character. Its score in an item is that of the first
//! occurrence with a bonus of 8 or more, or else of the one with the highest
//! bonus. That takes no batches: from sets of 64 occurrences at a time one can
//! tell for each item in a few steps where the first of a kind is.
// See `lanes`: a caller vouches for the CPU and the pointers, and there is
// nothing to add in each function.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::front::{AHEAD, Engine, ones, wanted};
use crate::lanes::Lanes;
use crate::nibble::{pair, table};
use crate::plan::Plan;
use crate::sparse::Rows;
use fzr_core::Chunk;
use fzr_core::chunk::ItemSpan;
use fzr_core::kernel::*;
use std::hint::select_unpredictable;

/// Kinds of occurrences.
const ANY: usize = 0;
/// With a bonus of 8 or more.
const STRONG: usize = 1;
/// With a bonus above the lowest there is, but below 8.
const BETTER: usize = 2;

pub struct Single<L: Lanes> {
    /// See `Lanes::sets`.
    pair: [L::V; 2],
    /// Which characters are the pattern's; which of these may be `BETTER`;
    /// which make the next one `STRONG`, and which make it `BETTER`.
    sets: [u8; 4],
    /// All occurrences are strong.
    pub all_strong: bool,
    /// Scores of a strong one after each character, and then as many zeros.
    after: [u8; 512],
    /// Score at an item's start.
    at_start: u8,
    /// Scores if there is no occurrence, a weak one, or a `BETTER` one.
    weak: [u8; 3],
}

/// 64 characters of text.
#[derive(Clone, Copy, Default)]
struct Block {
    /// The occurrences of each kind.
    at: [u64; 3],
    /// Where the first one in this block or later is.
    next: [u32; 3],
}
#[derive(Default)]
pub struct Blocks(Vec<Block>);
impl Blocks {
    /// Position of the first occurrence of a kind from `from` on, or the end of
    /// the last block.
    ///
    /// # Safety
    /// `from` must be in one of the blocks, or right behind the last.
    #[inline(always)]
    unsafe fn next(&self, kind: usize, from: usize) -> usize {
        let block = self.0.as_ptr().add(from / 64);
        let here = (*block).at[kind] >> (from % 64);
        let later = (*block.add(1)).next[kind] as usize;
        select_unpredictable(here != 0, from + here.trailing_zeros() as usize, later)
    }
}

/// The most text to look at in one go, if it is more than one item.
const PIECE: usize = 32 << 10;

/// Appends the characters below 128 that `has` holds for to `sets`, as sets of
/// upper halves that go with a set of lower halves. Returns the bits of these.
fn add_sets(sets: &mut Vec<(u8, u16)>, has: impl Fn(u8) -> bool) -> u8 {
    let first = sets.len();
    for high in 0..8u8 {
        let low = (0..16).filter(|l| has(high << 4 | l)).fold(0u16, |s, l| s | 1 << l);
        match sets[first..].iter_mut().find(|s| s.1 == low) {
            _ if low == 0 => {}
            Some(s) => s.0 |= 1 << high,
            None => sets.push((1 << high, low)),
        }
    }
    (first..sets.len()).fold(0, |bits, i| bits | 1u8.checked_shl(i as u32).unwrap_or(0))
}

impl<L: Lanes> Single<L> {
    /// None if the pattern has more characters, or if its scores are not as
    /// expected.
    ///
    /// # Safety
    /// The CPU must have what `L` needs.
    #[inline(always)]
    pub unsafe fn new(p: &Plan) -> Option<Self> {
        let [c] = p.pattern[..] else { return None };
        let upper = if p.case_sensitive { c } else { c.to_ascii_uppercase() };
        let class = |c: u8| p.tables.class[c as usize];
        let bonus = |prev: u8, c: u8| p.tables.bonus[prev as usize][class(c) as usize];
        let score = |bonus: i16| (SCORE_MATCH + FIRST_CHAR_MULTIPLIER * bonus) as u8;

        // Before a strong one, both forms of the character score the same.
        let strong = |prev: u8| bonus(prev, c) >= BONUS_BOUNDARY;
        let same = |prev: u8| bonus(prev, c) == bonus(prev, upper);
        let initial = p.tables.initial;
        if !(0..128).all(|b| same(class(b)) || !strong(class(b)) && bonus(class(b), upper) < 8)
            || !(same(initial) && strong(initial))
        {
            return None;
        }
        // The others have one of two bonuses, and in lower case the lower one.
        let weak = || (0..128).map(class).filter(|&b| !strong(b)).map(|b| bonus(b, upper));
        let (least, better) = (weak().min().unwrap_or(0), weak().max().unwrap_or(0));
        let two = weak().all(|b| b == least || b == better);
        let lower_least = |b: u8| strong(class(b)) || bonus(class(b), c) == least;
        if !two || c != upper && !(0..128).all(lower_least) {
            return None;
        }
        let mut sets = Vec::new();
        let bits = [
            add_sets(&mut sets, |b| b == c || b == upper),
            add_sets(&mut sets, |b| b == upper),
            add_sets(&mut sets, |b| strong(class(b))),
            add_sets(&mut sets, |b| {
                !strong(class(b)) && better > least && bonus(class(b), upper) == better
            }),
        ];
        if sets.len() > 8 {
            return None;
        }
        let [low, high] = pair(&sets);
        Some(Single {
            pair: [table::<L>(&low), table::<L>(&high)],
            sets: bits,
            all_strong: weak().next().is_none(),
            after: std::array::from_fn(
                |b| if b < 256 { score(bonus(class(b as u8), c)) } else { 0 },
            ),
            at_start: score(bonus(initial, c)),
            weak: [0, score(least), score(better)],
        })
    }

    /// `FuzzyKernel::run`.
    ///
    /// # Safety
    /// The CPU must have what `L` and `E` need.
    #[inline(always)]
    pub unsafe fn run<E: Engine>(
        &self,
        e: &E,
        p: &Plan,
        chunk: &Chunk,
        candidates: Option<&[u64]>,
        blocks: &mut Blocks,
        rows: &mut Rows,
        out: &mut Vec<Hit>,
    ) {
        let (items, sigs) = (chunk.items(), &chunk.meta().sig[..]);
        assert!(sigs.len() == items.len() && items.len() < u32::MAX as usize);
        let before = out.len();
        out.reserve(items.len() + 1);
        let mut by_v1 = Vec::new();
        for (g, sigs) in sigs.chunks(64).enumerate() {
            let base = 64 * g;
            let mut bits = wanted(chunk, candidates, g, e.with_signature(sigs, p.sig));
            let group = &items[base..][..sigs.len()];
            if group.iter().fold(0, |any, s| any | s.len) as usize > p.max_v2_len {
                for i in ones(bits).filter(|&i| group[i].len as usize > p.max_v2_len) {
                    bits &= !(1 << i);
                    let item = (base + i) as u32;
                    by_v1.extend(
                        rows.score(p, chunk.text(base + i)).map(|score| Hit { item, score }),
                    );
                }
            }
            while bits != 0 {
                let first = bits.trailing_zeros() as usize;
                // If few are wanted, there may be much between them.
                let span = if bits.count_ones() >= 16 { !0 } else { 0xFF };
                let mut part = bits & span << first;
                let last = |part: u64| 63 - part.leading_zeros() as usize;
                let end = |part| (group[last(part)].off + group[last(part)].len) as usize;
                while end(part) - group[first].off as usize > PIECE && last(part) > first {
                    part &= !(1 << last(part));
                }
                bits &= !part;
                let (base, group) = (base + first, &group[first..=last(part)]);
                if self.all_strong {
                    self.piece::<true>(chunk.raw(), group, base, part >> first, blocks, out);
                } else {
                    self.piece::<false>(chunk.raw(), group, base, part >> first, blocks, out);
                }
            }
        }
        if !by_v1.is_empty() {
            out.append(&mut by_v1);
            // This kind of sort only merges what is in order already.
            out[before..].sort_by_key(|h| h.item);
        }
    }

    /// Appends the hits among the items set in `bits`. The first one has the
    /// index `base`. `out` must have room.
    #[inline(always)]
    unsafe fn piece<const ALL_STRONG: bool>(
        &self,
        text: &[u8],
        items: &[ItemSpan],
        base: usize,
        mut bits: u64,
        blocks: &mut Blocks,
        out: &mut Vec<Hit>,
    ) {
        let (from, last) = (items[0].off as usize, items[items.len() - 1]);
        // Each block starts inside of an item, so `PAD` is enough for it.
        let count = ((last.off + last.len) as usize - from).div_ceil(64);
        if blocks.0.len() < count + 2 {
            blocks.0.resize((count + 2).next_power_of_two(), Block::default());
        }
        let b = blocks.0.as_mut_ptr();
        // Of the character before. What comes before the first is not used.
        let (mut strong, mut better) = (0, 0);
        for i in 0..count {
            let p = text.as_ptr().add(from + 64 * i);
            L::prefetch(p.wrapping_add(AHEAD));
            if ALL_STRONG {
                let [any] = L::sets(&self.pair, &[self.sets[0]], p);
                (*b.add(i)).at = [any, 0, 0];
            } else {
                let [any, may, to_strong, to_better] = L::sets(&self.pair, &self.sets, p);
                (*b.add(i)).at =
                    [any, any & (to_strong << 1 | strong), may & (to_better << 1 | better)];
                (strong, better) = (to_strong >> 63, to_better >> 63);
            }
        }
        let mut next = [64 * count as u32; 3];
        for i in [count + 1, count] {
            b.add(i).write(Block { at: [0; 3], next });
        }
        for i in (0..count).rev() {
            for kind in 0..if ALL_STRONG { 1 } else { 3 } {
                let at = (*b.add(i)).at[kind];
                let here = (64 * i) as u32 + at.trailing_zeros();
                next[kind] = select_unpredictable(at != 0, here, next[kind]);
            }
            (*b.add(i)).next = next;
        }

        // All bits of `a < b`. Compilers make jumps of comparisons that lead to
        // a choice, and the CPU would guess half of these wrong.
        let below = |a: usize, b: usize| (a as isize).wrapping_sub(b as isize) >> (isize::BITS - 1);
        let mut n = out.len();
        let to = out.as_mut_ptr();
        for (i, s) in items.iter().enumerate() {
            let at = s.off as usize - from;
            let end = at + s.len as usize;
            let any = blocks.next(ANY, at);
            let has = below(any, end);
            let (strong, mut score);
            if ALL_STRONG {
                (strong, score) = (any, 0);
            } else {
                strong = blocks.next(STRONG, at + 1);
                let better = below(blocks.next(BETTER, at + 1), end);
                score = self.weak[((has as usize) & 1) + (better as usize & 1)] as isize;
            }
            // Blocks can be read to their end. A strong one has the higher score.
            let prev = *text.as_ptr().add((from + strong).saturating_sub(1)) as usize;
            let none = below(strong, end) as usize & 256 ^ 256;
            score = score.max(self.after[prev | none] as isize);
            let start = !below(at, any) & below(at, end);
            score ^= (score ^ self.at_start as isize) & start;
            to.add(n).write(Hit { item: (base + i) as u32, score: score as u16 });
            n += bits as usize & has as usize & 1;
            bits >>= 1;
        }
        out.set_len(n);
    }
}
