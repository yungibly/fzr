//! The parts that AVX2 and NEON share. They have neither lookups in large
//! tables nor an instruction that moves selected bytes together, so classes
//! come from pairs of 16-entry tables, one per half of a byte, and bytes are
//! compacted 8 at a time by a shuffle that a table of 256 supplies.
use crate::front::{Front, Stream};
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
    /// Stores 8 bytes at `to` that are those at `from` in the order given.
    unsafe fn shuffle(from: *const u8, order: u64, to: *mut u8);
}

/// Items carry their characters as they are, and the ones before them.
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
fn pair(sets: &[(u8, u16)]) -> [[u8; 16]; 2] {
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
unsafe fn table<L: Lanes>(t: &[u8; 16]) -> L::V {
    let wide: [u8; 64] = std::array::from_fn(|i| t[i % 16]);
    // SAFETY: vectors have at most 64 bytes.
    unsafe { L::load(wide.as_ptr()) }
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
            for value in 0..=255 {
                let has = |l: &u8| bonus(class(high << 4 | l), LOWER) == value;
                let low = (0..16).filter(has).fold(0u16, |s, l| s | 1 << l);
                if low == 0 || value == other {
                    continue;
                }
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
        // SAFETY: passed on.
        let load = |p: [[u8; 16]; 2]| unsafe { [table::<L>(&p[0]), table::<L>(&p[1])] };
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

impl<L: Bytes> Decode<L> for Codes<L> {
    const PREV: bool = true;
    #[inline(always)]
    fn row(&self, row: usize) -> u8 {
        self.rows[row]
    }
    #[inline(always)]
    unsafe fn code(&self, cur: L::V) -> L::V {
        unsafe { L::or_v(cur, L::splat(self.fold)) }
    }
    #[inline(always)]
    unsafe fn bonus(&self, cur: L::V, prev: L::V) -> L::V {
        unsafe {
            let s = |b: u8| L::splat(b);
            let within = |v, from: u8, count: u8| L::gt(s(count), L::sub(v, s(from)));
            // After white space, a delimiter or another symbol.
            let set = L::and_v(
                L::lookup(self.sets[0], L::low(prev)),
                L::lookup(self.sets[1], L::high(prev)),
            );
            let after = L::sub(
                L::lookup(self.bonus[0], L::low(set)),
                L::lookup(self.bonus[1], L::high(set)),
            );
            let camel = s(BONUS_CAMEL123 as u8);
            let upper = L::eq(L::and_v(cur, s(CASE_BIT)), s(0));
            let hump = L::keep(L::and(upper, within(prev, b'a', 26)), camel);
            let letter = L::max(after, hump);
            if self.letters {
                return letter;
            }
            let is_letter = |v| within(L::or_v(v, s(CASE_BIT)), b'a', 26);
            let digit = L::max(after, L::keep(is_letter(prev), camel));
            let symbol = L::max(after, s(BONUS_NON_WORD as u8));
            let white = L::or(L::eq(cur, s(b' ')), within(cur, b'\t', 5));
            let other = L::select(white, s(self.white), symbol);
            let other = L::select(within(cur, b'0', 10), digit, other);
            L::select(is_letter(cur), letter, other)
        }
    }
    #[inline(always)]
    unsafe fn bonus_at_start(&self, cur: L::V) -> L::V {
        unsafe { self.bonus(cur, L::splat(self.initial)) }
    }
}

/// For each set of 8 bits, their positions in order.
static ORDER: [u64; 256] = {
    let mut t = [0; 256];
    let mut set = 0;
    while set < 256 {
        let (mut bit, mut n) = (0, 0);
        while bit < 8 {
            if set >> bit & 1 == 1 {
                t[set] |= bit << (8 * n);
                n += 1;
            }
            bit += 1;
        }
        set += 1;
    }
    t
};

/// For each byte of `x`, the number of bits set in it and all lower ones.
#[inline(always)]
fn running_count(x: u64) -> u64 {
    let x = x - (x >> 1 & 0x5555_5555_5555_5555);
    let x = (x & 0x3333_3333_3333_3333) + (x >> 2 & 0x3333_3333_3333_3333);
    (x + (x >> 4) & 0x0F0F_0F0F_0F0F_0F0F).wrapping_mul(all(1))
}

/// This in every byte.
const fn all(b: u8) -> u64 {
    b as u64 * 0x0101_0101_0101_0101
}

impl<L: Bytes> Codes<L> {
    /// See `Front::block`; returns which characters were taken.
    #[inline(always)]
    unsafe fn append(
        &self,
        (text, at): (*const u8, usize),
        pos: u8,
        mask: u64,
        s: &mut Stream,
        n: usize,
    ) -> u64 {
        unsafe {
            let mut copy = [0u8; 65];
            let mut from = text.add(at);
            let hits = L::find(&self.find, self.many, from) & mask;
            if at == 0 {
                // There may be nothing before the text to read.
                std::ptr::copy_nonoverlapping(text, copy.as_mut_ptr().add(1), 64);
                from = copy.as_ptr().add(1);
            }
            // How many come before each group of 8.
            let before = running_count(hits) << 8;
            for k in 0..8 {
                let n = n + (before >> (8 * k) & 255) as usize;
                let order = ORDER[(hits >> (8 * k) & 255) as usize];
                L::shuffle(from.add(8 * k), order, s.cur.as_mut_ptr().add(n));
                L::shuffle(from.add(8 * k).sub(1), order, s.prev.as_mut_ptr().add(n));
                // Nothing carries over: `pos` is a multiple of 64.
                let pos = order + all(pos + 8 * k as u8);
                s.pos.as_mut_ptr().add(n).cast::<u64>().write_unaligned(pos.to_le());
            }
            hits
        }
    }
}

impl<L: Bytes> Front for Codes<L> {
    #[inline(always)]
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
        unsafe {
            let mut n = 0;
            for b in 0..count {
                let at = from + 64 * b;
                let hits = self.append((text, at), (b % 4 * 64) as u8, !0, s, n);
                s.hits.as_mut_ptr().add(b + 1).write(hits);
                s.rank.as_mut_ptr().add(b + 1).write(n as u32);
                n += hits.count_ones() as usize;
            }
        }
    }
    #[inline(always)]
    unsafe fn block(
        &self,
        at: (*const u8, usize),
        pos: u8,
        mask: u64,
        s: &mut Stream,
        n: usize,
    ) -> usize {
        unsafe { self.append(at, pos, mask, s, n).count_ones() as usize }
    }
}
