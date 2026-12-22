//! The operations the kernel needs from an instruction set.
use crate::lanes::{Aligned, NO_CHAR, Out, Tables};
use crate::plan::{Plan, Splat};
use fzr_core::kernel::*;

/// Items whose bit sets are looked at together.
pub const BATCH: usize = 8;

/// Where in a block of 64 bytes each bonus or more is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Levels {
    /// At least 7, 8, 9 and 10.
    pub at_least: [u64; 4],
}

/// Where in a block of 64 bytes the characters are that make up words, white
/// space and delimiters.
pub struct Classes {
    pub alnum: u64,
    pub lower: u64,
    pub digit: u64,
    pub white: u64,
    pub delim: u64,
}

impl Classes {
    /// The bonuses of the block, given the byte before it.
    #[inline(always)]
    pub fn levels(&self, plan: &Plan, before: Option<u8>) -> Levels {
        let &Classes { alnum, lower, digit, white, delim } = self;
        let other = !(alnum | white | delim);
        let class = before.map_or(plan.initial8, |b| plan.class8[b as usize]) / 8;
        let after = |set: u64, last: bool| set << 1 | last as u64;
        let after_white = after(white, class == WHITE);
        let after_delim = after(delim, class == DELIMITER);
        let after_other = after(other, class == NON_WORD);
        let after_lower = after(lower, class == LOWER);
        let after_letter = after(alnum & !digit, class == LOWER || class == UPPER);
        let after_word = after_letter | after(digit, class == NUMBER);

        let whites = white | after_white;
        let delims = after_delim & !white;
        let strong = whites | delims | after_other | after_word & (other | delim);
        let camel = after_lower & alnum & !lower & !digit | after_letter & digit;
        let least = |n: u8| {
            let bonus = |class: u8| plan.pair[(class * 8 + LOWER) as usize];
            (if bonus(WHITE) >= n { whites } else { 0 })
                | (if bonus(DELIMITER) >= n { delims } else { 0 })
        };
        Levels { at_least: [strong | camel, strong, least(9), least(10)] }
    }
}

/// An instruction set. Its operations must only be used on a CPU that has
/// it; that is part of every method's safety contract, next to pointers being
/// valid for what is read and written.
pub trait Simd: Copy + 'static {
    /// Bit `i` of `out[c * stride]` tells whether `p[i]` is character `c`,
    /// for 64 bytes.
    ///
    /// # Safety
    /// See the trait.
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize);

    /// Bonuses of the 64 characters at `p`. If `first`, `p` is where an item
    /// starts; otherwise `p[-1]` is read for the class of the byte before.
    ///
    /// # Safety
    /// See the trait.
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels;

    /// Asks for the cache line of `p`, which need not be valid.
    #[inline(always)]
    fn prefetch(_p: *const u8) {}

    /// Which of up to 64 signatures have all the bits of `want`.
    ///
    /// # Safety
    /// See the trait.
    #[inline(always)]
    unsafe fn having(sigs: &[u64], want: u64) -> u64 {
        sigs.iter().enumerate().fold(0, |a, (i, &s)| a | ((want & !s == 0) as u64) << i)
    }

    /// Which items of a batch have an occurrence of every row's character,
    /// each behind the last row's. `sets` has `W` arrays for each character,
    /// and `lens` the lengths, up to `64 * W`.
    ///
    /// # Safety
    /// `rows` must be numbers of characters in `sets`.
    #[inline(always)]
    unsafe fn follow<const W: usize>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        let mut found = 0;
        for (k, &len) in lens.iter().enumerate() {
            let set = |c: u8, w: usize| sets[c as usize * W + w][k];
            let all = |n: u64| if n >= 64 { !0 } else { !(!0 << n) };
            let mut rest = all(len);
            let mut rest2 = all(len.saturating_sub(64));
            let mut at = 0;
            for &c in rows {
                at = set(c, 0) & rest;
                rest &= !(at ^ at.wrapping_sub(1));
                if W > 1 && at == 0 {
                    at = set(c, 1) & rest2;
                    rest2 &= !(at ^ at.wrapping_sub(1));
                }
            }
            found |= ((at != 0) as u32) << k;
        }
        found
    }

    /// The bits of `set` where `mask` has any, moved together.
    ///
    /// # Safety
    /// See the trait.
    #[inline(always)]
    unsafe fn extract(set: u64, mut mask: u64) -> u64 {
        let (mut to, mut n) = (0, 0);
        while mask != 0 {
            to |= (set >> mask.trailing_zeros() & 1) << n;
            mask &= mask - 1;
            n += 1;
        }
        to
    }

    /// `out[i]` becomes the sum of the weights of the sets that have bit `i`.
    ///
    /// # Safety
    /// See the trait; `out` is for 64 elements.
    #[inline(always)]
    unsafe fn weigh(sets: &[u64; 5], weights: &[u16; 5], out: *mut u16) {
        for i in 0..64 {
            let sum = (0..5).fold(0, |a, k| a + (sets[k] >> i & 1) as u16 * weights[k]);
            // SAFETY: the caller promises room.
            unsafe { *out.add(i) = sum };
        }
    }

    /// Copies 64 bytes, and tells which are not 0.
    ///
    /// # Safety
    /// See the trait.
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
        let mut some = 0;
        for i in 0..64 {
            // SAFETY: the caller promises 64 elements.
            let b = unsafe { *from.add(i) };
            // SAFETY: the same.
            unsafe { *out.add(i) = b as u16 };
            some |= ((b != 0) as u64) << i;
        }
        some
    }

    /// Writes the hits of the items in `set`, given 64 items' scores, and
    /// returns their number. There must be room for 64, however many it is.
    ///
    /// # Safety
    /// See the trait.
    #[inline(always)]
    unsafe fn emit(first: u32, mut set: u64, scores: *const u16, out: *mut Hit) -> usize {
        let mut n = 0;
        while set != 0 {
            let i = set.trailing_zeros();
            set &= set - 1;
            // SAFETY: the caller promises room.
            unsafe { out.add(n).write(Hit { item: first + i, score: *scores.add(i as usize) }) };
            n += 1;
        }
        n
    }

    // What follows is for `lanes`: a vector of `N` bytes, one for each lane,
    // and sets of lanes.

    const N: usize;
    type V: Copy;
    type M: Copy;
    /// # Safety
    /// See the trait, for this and the ones below.
    unsafe fn splat(b: u8) -> Self::V;
    unsafe fn load(p: *const u8) -> Self::V;
    unsafe fn store(p: *mut u8, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    /// Stops at 0.
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn high_nibble(a: Self::V) -> Self::V;
    unsafe fn none() -> Self::M;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    /// Where `bit`, a single one, is set.
    unsafe fn has(a: Self::V, bit: Self::V) -> Self::M;
    unsafe fn both(a: Self::M, b: Self::M) -> Self::M;
    /// `m && a >= b`
    unsafe fn ge(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    /// `m ? 0 : v`
    unsafe fn unless(m: Self::M, v: Self::V) -> Self::V;
    /// `m ? a : b`
    unsafe fn pick(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// `m ? max(a, b) : c`
    unsafe fn pick_max(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `table[i]` for `i` below 16; the table repeats every 16 bytes.
    unsafe fn look_up(table: &Aligned<64>, i: Self::V) -> Self::V;
    /// `out[c * N + l] = p[from[l] + c]` for `c` and `l` below `N`.
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>);

    /// Which of 64 bytes are pattern characters.
    unsafe fn members(t: &Tables, p: *const u8) -> u64;

    /// Writes the bytes in `set` of the block `p` to `out` as events number
    /// `n` and up, with `p` being position `at`. Where `starts` has a bit, an
    /// item starts. Up to 64 events more than there are may be written, and
    /// up to 128 in total.
    #[inline(always)]
    unsafe fn gather(t: &Tables, p: *const u8, mut set: u64, starts: u64, at: u8, out: Out, mut n: usize) {
        let end = n + set.count_ones() as usize;
        while n < end {
            // Doing a few too many is cheaper than a mispredicted branch.
            for k in 0..4 {
                let j = set.trailing_zeros() as usize & 63;
                set &= set.wrapping_sub(1);
                let first = starts >> j & 1 == 1;
                // SAFETY: only an item's first byte may have none before it.
                unsafe {
                    let before = *p.wrapping_add(j).wrapping_sub(!first as usize);
                    let row = if first { t.initial_row } else { t.row[before as usize] as usize };
                    *out.code.add(n + k) = *t.grid.get_unchecked(row + *p.add(j) as usize);
                    *out.place.add(n + k) = at.wrapping_add(j as u8);
                }
            }
            n += 4;
        }
    }

    /// Fills in the codes of the first `n` events, if `gather` left that.
    #[inline(always)]
    unsafe fn encode(_t: &Tables, _n: usize, _out: Out) {}
}

/// Plain Rust, and on x86-64 what every such CPU has.
#[derive(Clone, Copy)]
pub struct Baseline;

/// One vector operation, spelled out as a loop.
macro_rules! each {
    (|$i:ident| $e:expr) => {{
        let mut v = [0; 16];
        for $i in 0..16 {
            v[$i] = $e;
        }
        v
    }};
}
type V16 = [u8; 16];
const fn all_if(b: bool) -> u8 {
    if b { 255 } else { 0 }
}

// SAFETY (all of them): the caller promises valid pointers.
impl Simd for Baseline {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        for (c, s) in chars.iter().enumerate() {
            let case = if c < letters { 0x20 } else { 0 };
            let mut set = 0;
            #[cfg(target_arch = "x86_64")]
            for k in 0..4 {
                use std::arch::x86_64::*;
                // SAFETY: SSE2 is there; the caller promises 64 bytes.
                unsafe {
                    let t = _mm_or_si128(_mm_loadu_si128(p.add(k * 16).cast()), _mm_set1_epi8(case));
                    let is = _mm_cmpeq_epi8(t, _mm_load_si128(s.0.as_ptr().cast()));
                    set |= (_mm_movemask_epi8(is) as u64) << (k * 16);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for i in 0..64 {
                // SAFETY: the caller promises 64 bytes.
                set |= ((unsafe { *p.add(i) } | case as u8 == s.0[0]) as u64) << i;
            }
            // SAFETY: the caller promises room for all characters.
            unsafe { *out.add(c * stride) = set };
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        let mut l = Levels::default();
        // SAFETY: readable unless `first`, by contract.
        let mut prev = if first { plan.initial8 } else { plan.class8[unsafe { *p.sub(1) } as usize] };
        for i in 0..64 {
            // SAFETY: the caller promises 64 bytes.
            let class8 = plan.class8[unsafe { *p.add(i) } as usize];
            let b = plan.pair[(prev + class8 / 8) as usize & 63];
            for (k, m) in l.at_least.iter_mut().enumerate() {
                *m |= ((b as usize >= 7 + k) as u64) << i;
            }
            prev = class8;
        }
        l
    }

    const N: usize = 16;
    type V = V16;
    /// All bits of a byte are set, or none.
    type M = V16;
    #[inline(always)]
    unsafe fn splat(b: u8) -> V16 {
        [b; 16]
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> V16 {
        unsafe { p.cast::<V16>().read() }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: V16) {
        unsafe { p.cast::<V16>().write(v) }
    }
    #[inline(always)]
    unsafe fn add(a: V16, b: V16) -> V16 {
        each!(|i| a[i].wrapping_add(b[i]))
    }
    #[inline(always)]
    unsafe fn sub(a: V16, b: V16) -> V16 {
        each!(|i| a[i].saturating_sub(b[i]))
    }
    #[inline(always)]
    unsafe fn or(a: V16, b: V16) -> V16 {
        each!(|i| a[i] | b[i])
    }
    #[inline(always)]
    unsafe fn and(a: V16, b: V16) -> V16 {
        each!(|i| a[i] & b[i])
    }
    #[inline(always)]
    unsafe fn max(a: V16, b: V16) -> V16 {
        each!(|i| a[i].max(b[i]))
    }
    #[inline(always)]
    unsafe fn high_nibble(a: V16) -> V16 {
        each!(|i| a[i] >> 4)
    }
    #[inline(always)]
    unsafe fn none() -> V16 {
        [0; 16]
    }
    #[inline(always)]
    unsafe fn eq(a: V16, b: V16) -> V16 {
        each!(|i| all_if(a[i] == b[i]))
    }
    #[inline(always)]
    unsafe fn has(a: V16, bit: V16) -> V16 {
        each!(|i| all_if(a[i] & bit[i] != 0))
    }
    #[inline(always)]
    unsafe fn both(a: V16, b: V16) -> V16 {
        each!(|i| a[i] & b[i])
    }
    #[inline(always)]
    unsafe fn ge(m: V16, a: V16, b: V16) -> V16 {
        each!(|i| m[i] & all_if(a[i] >= b[i]))
    }
    #[inline(always)]
    unsafe fn unless(m: V16, v: V16) -> V16 {
        each!(|i| !m[i] & v[i])
    }
    #[inline(always)]
    unsafe fn pick(m: V16, a: V16, b: V16) -> V16 {
        each!(|i| m[i] & a[i] | !m[i] & b[i])
    }
    #[inline(always)]
    unsafe fn pick_max(m: V16, a: V16, b: V16, c: V16) -> V16 {
        each!(|i| m[i] & a[i].max(b[i]) | !m[i] & c[i])
    }
    #[inline(always)]
    unsafe fn look_up(table: &Aligned<64>, v: V16) -> V16 {
        each!(|i| table.0[v[i] as usize & 15])
    }
    #[inline(always)]
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>) {
        for l in 0..16 {
            // SAFETY: the caller promises 16 bytes for each lane.
            let row = unsafe { Self::load(p.add(from[l])) };
            for c in 0..16 {
                out.0[c * 16 + l] = row[c];
            }
        }
    }
    #[inline(always)]
    unsafe fn members(t: &Tables, p: *const u8) -> u64 {
        // SAFETY: the caller promises 64 bytes.
        (0..64).fold(0, |a, i| a | ((t.number[unsafe { *p.add(i) } as usize] != NO_CHAR) as u64) << i)
    }
}
