//! The parts that AVX2 and NEON share. They have neither lookups in large
//! tables nor an instruction that moves selected bytes together, so classes
//! come from pairs of 16-entry tables, one per half of a byte, and bytes are
//! compacted 8 at a time by a shuffle that a table of 256 supplies.
use crate::front::{AHEAD, Block, Front, Stream, mask};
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
    unsafe fn prefetch(p: *const u8);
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

/// Whether each `v` is one of the `count` characters from `from` on.
#[inline(always)]
unsafe fn within<L: Lanes>(v: L::V, from: u8, count: u8) -> L::M {
    unsafe { L::gt(L::splat(count), L::sub(v, L::splat(from))) }
}

impl<L: Bytes> Codes<L> {
    /// Bonus of a character that is no letter, given that of a letter.
    #[inline(always)]
    unsafe fn bonus_of_other(&self, cur: L::V, prev: L::V, after: L::V) -> L::V {
        unsafe {
            let prev_letter = within::<L>(L::or_v(prev, L::splat(CASE_BIT)), b'a', 26);
            let camel = L::splat(BONUS_CAMEL123 as u8);
            let digit = L::max(after, L::keep(prev_letter, camel));
            let symbol = L::max(after, L::splat(BONUS_NON_WORD as u8));
            let white = L::or(L::eq(cur, L::splat(b' ')), within::<L>(cur, b'\t', 5));
            let other = L::select(white, L::splat(self.white), symbol);
            L::select(within::<L>(cur, b'0', 10), digit, other)
        }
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
        unsafe { L::or_v(cur, L::splat(self.fold)) }
    }
    #[inline(always)]
    unsafe fn bonus(&self, cur: L::V, prev: L::V) -> L::V {
        unsafe {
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
/// The same with each position followed by the one after it.
static PAIRS: Aligned = {
    let mut t = [[0; 16]; 256];
    let mut set = 0;
    while set < 256 {
        let mut i = 0;
        while i < 8 {
            let at = (ORDER[set] >> (8 * i)) as u8;
            t[set][2 * i] = at;
            t[set][2 * i + 1] = at + 1;
            i += 1;
        }
        set += 1;
    }
    Aligned(t)
};
#[repr(align(64))]
struct Aligned([[u8; 16]; 256]);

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
    /// Puts the characters of the 64 at `text` that occur in the pattern and
    /// are selected by `mask` into `s` at `n`; returns which they are. `FIRST`
    /// tells that nothing may be read before `text`.
    #[inline(always)]
    unsafe fn append<const FIRST: bool>(
        &self,
        text: *const u8,
        pos: u8,
        mask: u64,
        s: &mut Stream,
        n: usize,
    ) -> u64 {
        unsafe {
            let hits = L::find(&self.find, self.many, text) & mask;
            // How many come before each group of 8.
            let before = running_count(hits) << 8;
            let (to_cur, to_pos) = (s.cur.as_mut_ptr().add(2 * n), s.pos.as_mut_ptr().add(n));
            let mut head = [0u8; 16];
            for k in 0..8 {
                let n = (before >> (8 * k) & 255) as usize;
                let set = (hits >> (8 * k) & 255) as usize;
                let mut from = text.wrapping_add(8 * k).wrapping_sub(1);
                if FIRST && k == 0 {
                    head[1..].copy_from_slice(&text.cast::<[u8; 15]>().read());
                    from = head.as_ptr();
                }
                L::shuffle(from, &PAIRS.0[set], to_cur.add(2 * n));
                // Nothing carries over: `pos` is a multiple of 64.
                let pos = ORDER[set] + all(pos + 8 * k as u8);
                to_pos.add(n).cast::<u64>().write_unaligned(pos.to_le());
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
                let p = text.add(from + 64 * b);
                L::prefetch(p.wrapping_add(AHEAD));
                let pos = (b % 4 * 64) as u8;
                let hits = if from + b == 0 {
                    self.append::<true>(p, pos, !0, s, n)
                } else {
                    self.append::<false>(p, pos, !0, s, n)
                };
                s.blocks.as_mut_ptr().add(b).write(Block { hits, rank: n as u64 });
                n += hits.count_ones() as usize;
            }
            s.blocks.as_mut_ptr().add(count).write(Block { hits: 0, rank: n as u64 });
        }
    }
    #[inline(always)]
    unsafe fn item(
        &self,
        text: *const u8,
        from: usize,
        len: usize,
        blocks: usize,
        s: &mut Stream,
        n: usize,
    ) -> usize {
        unsafe {
            let (p, first) = (text.add(from), mask(len));
            // What comes before the item does not matter; it is only read if
            // that is allowed.
            let hits = if from == 0 {
                self.append::<true>(p, 0, first, s, n)
            } else {
                self.append::<false>(p, 0, first, s, n)
            };
            let mut added = hits.count_ones() as usize;
            let mut done = 64;
            while done < len || done < 64 * blocks {
                let mask = mask(len.saturating_sub(done));
                let hits = self.append::<false>(p.add(done), done as u8, mask, s, n + added);
                added += hits.count_ones() as usize;
                done += 64;
            }
            added
        }
    }
}
