//! The parts that AVX2 and NEON share. They have neither lookups in large
//! tables nor an instruction that moves selected bytes together, so classes
//! come from pairs of 16-entry tables, one per half of a byte, and bytes are
//! moved together 8 at a time by a shuffle that a table of 256 supplies.
// See `lanes`: a caller vouches for the CPU and the pointers, and there is
// nothing to add in each function.
#![allow(unsafe_op_in_unsafe_fn)]
use crate::front::{AHEAD, Front, Stream, mask};
use crate::lanes::{Decode, Lanes, MAX_ROWS};
use crate::plan::Plan;
use fzr_core::kernel::*;

/// What `Codes` needs besides `Lanes`.
pub trait Bytes: Lanes {
    /// `v >> 4`
    unsafe fn high(v: Self::V) -> Self::V;
    /// `v & 15`
    unsafe fn low(v: Self::V) -> Self::V;
    /// Which of 64 characters have a bit in common in `low[c & 15]` and
    /// `high[c >> 4]`, in the first or, if `both` is set, either pair.
    unsafe fn find(pairs: &[[Self::V; 2]; 2], both: bool, text: *const u8) -> u64;
    /// Stores 16 bytes at `to`: those at `from` in the order given.
    unsafe fn shuffle(from: *const u8, order: &[u8; 16], to: *mut u8);
}

/// Items carry their characters as they are, each with the one before it.
#[derive(Clone, Copy)]
pub struct Codes<L: Bytes> {
    /// Finds the characters of the pattern: each has a bit of its own.
    find: [[L::V; 2]; 2],
    /// More than 8 characters need the second pair.
    many: bool,
    /// Finds sets of characters that are followed by the same bonus.
    sets: [L::V; 2],
    /// That bonus, for a letter in lower case: the difference of what the two
    /// halves of the set's bit give.
    bonus: [L::V; 2],
    /// Joins upper and lower case.
    fold: u8,
    /// The pattern has nothing but letters.
    letters: bool,
    /// Bonus of white space.
    white: u8,
    /// A character of the class that is assumed before an item.
    initial: u8,
    rows: [u8; MAX_ROWS + 1],
}

const CASE_BIT: u8 = 32;
/// Not ASCII, so in no item.
const PAST_END: u8 = 0xFF;

/// Pairs of tables: `low[c & 15] & high[c >> 4]` has bit `i` if `c` is in the
/// `i`-th set. Each set is some upper halves combined with some lower halves.
pub fn pair(sets: &[(u8, u16)]) -> [[u8; 16]; 2] {
    let mut t = [[0; 16]; 2];
    for (i, &(high, low)) in sets.iter().enumerate() {
        for h in 0..8 {
            t[1][h] |= (high >> h & 1) << i;
        }
        for l in 0..16 {
            t[0][l] |= ((low >> l & 1) as u8) << i;
        }
    }
    t
}

/// Loads a table of 16 so that `Lanes::lookup` can use it.
#[inline(always)]
pub unsafe fn table<L: Lanes>(t: &[u8; 16]) -> L::V {
    let wide: [u8; 64] = std::array::from_fn(|i| t[i % 16]);
    // SAFETY: vectors have at most 64 bytes.
    L::load(wide.as_ptr())
}

impl<L: Bytes> Codes<L> {
    /// None if the pattern or the scoring does not fit into the tables.
    ///
    /// # Safety
    /// The CPU must have what `L` needs.
    #[inline(always)]
    pub unsafe fn new(p: &Plan) -> Option<Self> {
        let class = |c: u8| p.tables.class[c as usize];
        let bonus = |prev: u8, class: u8| p.tables.bonus[prev as usize][class as usize] as u8;
        let letter = |c: &u8| c.is_ascii_alphabetic();
        let fold = if p.case_sensitive || !p.distinct.iter().any(letter) { 0 } else { CASE_BIT };
        // Characters that folding would make equal, or no longer tell from
        // the zeros behind an item's last.
        let folds: Vec<u8> = p.distinct.iter().map(|c| c | fold).collect();
        if (1..folds.len()).any(|i| folds[..i].contains(&folds[i])) || p.distinct.contains(&0) {
            return None;
        }
        if p.distinct.len() > 16 || p.pattern.len() > MAX_ROWS {
            return None;
        }
        let of_char = |&c: &u8| {
            let mut high = 1u8 << (c >> 4);
            if fold != 0 && c.is_ascii_alphabetic() {
                high |= 1 << (c >> 4 ^ 2);
            }
            (high, 1u16 << (c & 15))
        };
        let chars: Vec<(u8, u16)> = p.distinct.iter().map(of_char).collect();
        let (first, second) = chars.split_at(chars.len().min(8));

        // The sets for bonuses; what is in none is followed by `other`.
        let other = bonus(NON_WORD, LOWER);
        let mut sets: Vec<(u8, u16)> = Vec::new();
        let mut values = Vec::new();
        for high in 0..8u8 {
            let after: [u8; 16] = std::array::from_fn(|l| bonus(class(high << 4 | l as u8), LOWER));
            for (i, &value) in after.iter().enumerate() {
                if value == other || after[..i].contains(&value) {
                    continue;
                }
                let low = (0..16).filter(|&l| after[l] == value).fold(0u16, |s, l| s | 1 << l);
                let same = |i: &usize| sets[*i].1 == low && values[*i] == value;
                match (0..sets.len()).find(same) {
                    Some(i) => sets[i].0 |= 1 << high,
                    None => {
                        sets.push((1 << high, low));
                        values.push(value);
                    }
                }
            }
        }
        if sets.len() > 8 {
            return None;
        }
        let mut halves = [[0; 16]; 2];
        halves[0][0] = other;
        for (i, &v) in values.iter().enumerate() {
            if i < 4 {
                halves[0][1 << i] = v;
            } else {
                halves[1][1 << (i - 4)] = other.wrapping_sub(v);
            }
        }
        let load = |p: [[u8; 16]; 2]| [table::<L>(&p[0]), table::<L>(&p[1])];
        Some(Codes {
            find: [load(pair(first)), load(pair(second))],
            many: !second.is_empty(),
            sets: load(pair(&sets)),
            bonus: load(halves),
            fold,
            letters: p.distinct.iter().all(letter),
            white: bonus(LOWER, WHITE),
            initial: (0..128).find(|&c| class(c) == p.tables.initial)?,
            rows: std::array::from_fn(|i| p.pattern.get(i).map_or(PAST_END, |c| c | fold)),
        })
    }
}

/// Whether each `v` is one of the `count` characters from `from` on.
#[inline(always)]
unsafe fn within<L: Lanes>(v: L::V, from: u8, count: u8) -> L::M {
    L::gt(L::splat(count), L::sub(v, L::splat(from)))
}

impl<L: Bytes> Codes<L> {
    /// Bonus of a character that is no letter, given that of a letter.
    #[inline(always)]
    unsafe fn bonus_of_other(&self, cur: L::V, prev: L::V, after: L::V) -> L::V {
        let prev_letter = within::<L>(L::or_v(prev, L::splat(CASE_BIT)), b'a', 26);
        let camel = L::splat(BONUS_CAMEL123 as u8);
        let digit = L::max(after, L::keep(prev_letter, camel));
        let symbol = L::max(after, L::splat(BONUS_NON_WORD as u8));
        let white = L::or(L::eq(cur, L::splat(b' ')), within::<L>(cur, b'\t', 5));
        let other = L::select(white, L::splat(self.white), symbol);
        L::select(within::<L>(cur, b'0', 10), digit, other)
    }
}

impl<L: Bytes> Decode<L> for Codes<L> {
    const PAIRS: bool = true;
    #[inline(always)]
    fn row(&self, row: usize) -> u8 {
        self.rows[row]
    }
    #[inline(always)]
    unsafe fn code(&self, cur: L::V) -> L::V {
        L::or_v(cur, L::splat(self.fold))
    }
    #[inline(always)]
    unsafe fn bonus(&self, cur: L::V, prev: L::V) -> L::V {
        // What a lowercase letter would get.
        let low = L::lookup(self.sets[0], L::low(prev));
        let set = L::and_v(low, L::lookup(self.sets[1], L::high(prev)));
        let low = L::lookup(self.bonus[0], L::low(set));
        let after = L::sub(low, L::lookup(self.bonus[1], L::high(set)));
        let upper = L::eq(L::and_v(cur, L::splat(CASE_BIT)), L::splat(0));
        let hump = L::and(upper, within::<L>(prev, b'a', 26));
        let letter = L::max(after, L::keep(hump, L::splat(BONUS_CAMEL123 as u8)));
        if self.letters {
            return letter;
        }
        let is_letter = within::<L>(L::or_v(cur, L::splat(CASE_BIT)), b'a', 26);
        L::select(is_letter, letter, self.bonus_of_other(cur, prev, after))
    }
    #[inline(always)]
    unsafe fn bonus_at_start(&self, cur: L::V) -> L::V {
        self.bonus(cur, L::splat(self.initial))
    }
}

/// How to move the members of a set of 8 characters together.
#[repr(C, align(32))]
struct Members {
    /// Their positions, counted from 8 characters earlier, and before each the
    /// one before it.
    pairs: [u8; 16],
    /// Their positions.
    order: u64,
    count: usize,
}
static MEMBERS: [Members; 256] = {
    let mut t = [const { Members { pairs: [0; 16], order: 0, count: 0 } }; 256];
    let mut set = 0;
    while set < 256 {
        let (mut at, mut n) = (0, 0);
        while at < 8 {
            if set >> at & 1 == 1 {
                t[set].pairs[2 * n] = at + 7;
                t[set].pairs[2 * n + 1] = at + 8;
                t[set].order |= (at as u64) << (8 * n);
                n += 1;
            }
            at += 1;
        }
        t[set].count = n;
        set += 1;
    }
    t
};
/// For each group of 8 characters in 256, the position of its first one, 8
/// times.
static FIRST_OF: [[u64; 8]; 4] = {
    let mut t = [[0; 8]; 4];
    let mut i = 0;
    while i < 32 {
        t[i / 8][i % 8] = 8 * i as u64 * 0x0101_0101_0101_0101;
        i += 1;
    }
    t
};

impl<L: Bytes> Codes<L> {
    /// Puts the characters of the 64 at `text` that occur in the pattern and
    /// are selected by `mask` into `s` at `n`; returns which they are. `block`
    /// is the number of the 64 characters in the item or group. `FIRST` tells
    /// that the 8 characters before may not be read, `MANY` is `self.many`.
    #[inline(always)]
    unsafe fn append<const FIRST: bool, const MANY: bool>(
        &self,
        text: *const u8,
        block: usize,
        mask: u64,
        s: &mut Stream,
        n: &mut usize,
    ) -> u64 {
        let hits = L::find(&self.find, MANY, text) & mask;
        // The volatile access keeps the compiler from turning the reads of single
        // bytes into shifts, which take three times as many instructions.
        let mut sets = [0u64];
        sets.as_mut_ptr().write_volatile(hits.to_le());
        let sets = sets.as_ptr().cast::<u8>();
        let (to_cur, to_pos) = (s.cur.as_mut_ptr(), s.pos.as_mut_ptr());
        let mut head = [0u8; 16];
        for k in 0..8 {
            let set = &MEMBERS[sets.add(k).read_volatile() as usize];
            let mut from = text.wrapping_add(8 * k).wrapping_sub(8);
            if FIRST && k == 0 {
                head[8..].copy_from_slice(&text.cast::<[u8; 8]>().read());
                from = head.as_ptr();
            }
            L::shuffle(from, &set.pairs, to_cur.add(2 * *n));
            // Nothing carries over from one byte to the next.
            let pos = set.order + FIRST_OF[block % 4][k];
            to_pos.add(*n).cast::<u64>().write_unaligned(pos.to_le());
            *n += set.count;
        }
        hits
    }
    #[inline(always)]
    unsafe fn append_blocks<const MANY: bool>(
        &self,
        text: *const u8,
        from: usize,
        count: usize,
        s: &mut Stream,
    ) {
        let mut n = s.len;
        for b in 0..count {
            let p = text.add(from + 64 * b);
            L::prefetch(p.wrapping_add(AHEAD));
            s.ranks.as_mut_ptr().add(b).write(n as u32);
            let hits = if b == 0 && from < 8 {
                self.append::<true, MANY>(p, b, !0, s, &mut n)
            } else {
                self.append::<false, MANY>(p, b, !0, s, &mut n)
            };
            s.hits.as_mut_ptr().add(b).write(hits);
        }
        s.hits.as_mut_ptr().add(count).write(0);
        s.ranks.as_mut_ptr().add(count).write(n as u32);
        s.len = n;
    }
    #[inline(always)]
    unsafe fn append_item<const MANY: bool>(
        &self,
        text: *const u8,
        from: usize,
        len: usize,
        blocks: usize,
        s: &mut Stream,
    ) {
        let (p, mut n) = (text.add(from), s.len);
        if from < 8 {
            self.append::<true, MANY>(p, 0, mask(len), s, &mut n);
        } else {
            self.append::<false, MANY>(p, 0, mask(len), s, &mut n);
        }
        let mut b = 1;
        while 64 * b < len || b < blocks {
            let mask = mask(len.saturating_sub(64 * b));
            self.append::<false, MANY>(p.add(64 * b), b, mask, s, &mut n);
            b += 1;
        }
        s.len = n;
    }
}

impl<L: Bytes> Front for Codes<L> {
    #[inline(always)]
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
        if self.many {
            self.append_blocks::<true>(text, from, count, s)
        } else {
            self.append_blocks::<false>(text, from, count, s)
        }
    }
    #[inline(always)]
    unsafe fn item(&self, text: *const u8, from: usize, len: usize, blocks: usize, s: &mut Stream) {
        if self.many {
            self.append_item::<true>(text, from, len, blocks, s)
        } else {
            self.append_item::<false>(text, from, len, blocks, s)
        }
    }
}
