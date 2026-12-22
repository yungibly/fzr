//! The operations the kernel needs from an instruction set, and a version of
//! them in plain Rust.
use crate::bits::Bits;
use crate::plan::{Plan, Splat};
use crate::sparse::{BATCH, follow};
use fzr_core::kernel::*;

/// Where in a block of 64 bytes each bonus or more is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Levels {
    /// At least 7, 8, 9 and 10.
    pub at_least: [u64; 4],
}

impl Levels {
    /// From where the block has which characters, and the byte before it.
    #[inline(always)]
    pub fn new(plan: &Plan, words: Words, white: u64, delim: u64, before: Option<u8>) -> Levels {
        let Words { alnum, lower, digit } = words;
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
            (if bonus(WHITE) >= n { whites } else { 0 }) | (if bonus(DELIMITER) >= n { delims } else { 0 })
        };
        Levels { at_least: [strong | camel, strong, least(9), least(10)] }
    }
}

/// Where in a block of 64 bytes the characters are that make up words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Words {
    pub alnum: u64,
    pub lower: u64,
    pub digit: u64,
}

/// Implementations must only be used on a CPU that has their instructions;
/// that is part of every method's safety contract.
pub trait Simd: Copy + 'static {
    /// Bit `i` of `out[c * stride]` tells whether `p[i]` is character `c`.
    ///
    /// # Safety
    /// 64 bytes at `p` must be readable and `out` writable.
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize);

    /// Bonuses of the 64 characters at `p`. If `first`, `p` is where an item
    /// starts; otherwise `p[-1]` is read for the class of the byte before.
    ///
    /// # Safety
    /// 64 bytes at `p` must be readable, and `p[-1]` unless `first`.
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels;

    /// # Safety
    /// 64 bytes at `p` must be readable.
    unsafe fn words(p: *const u8) -> Words;

    /// Asks for the cache line of `p`.
    #[inline(always)]
    fn prefetch(_p: *const u8) {}

    /// Which items of a batch have an occurrence of every row's character,
    /// each behind the last row's. `sets` has `B::WORDS` arrays for each
    /// character, and `lens` the lengths, up to `64 * B::WORDS`.
    ///
    /// # Safety
    /// `rows` must be numbers of characters in `sets`.
    #[inline(always)]
    unsafe fn follow<B: Bits>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        follow::<B>(rows, sets, lens)
    }
}

#[derive(Clone, Copy)]
pub struct Portable;

impl Simd for Portable {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises 64 readable bytes.
        let t = unsafe { &*p.cast::<[u8; 64]>() };
        for (c, s) in chars.iter().enumerate() {
            let or = if c < letters { 0x20 } else { 0 };
            let mut m = 0;
            for (i, &b) in t.iter().enumerate() {
                m |= ((b | or == s.0[0]) as u64) << i;
            }
            // SAFETY: the caller promises room for all characters.
            unsafe { *out.add(c * stride) = m };
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        let mut l = Levels::default();
        // SAFETY: readable unless `first`, by contract.
        let mut prev = if first { plan.initial8 } else { plan.class8[unsafe { *p.sub(1) } as usize] };
        for i in 0..64 {
            // SAFETY: the caller promises 64 readable bytes.
            let class8 = plan.class8[unsafe { *p.add(i) } as usize];
            let b = plan.pair[(prev + class8 / 8) as usize & 63];
            for (k, m) in l.at_least.iter_mut().enumerate() {
                *m |= ((b as usize >= 7 + k) as u64) << i;
            }
            prev = class8;
        }
        l
    }
    #[inline(always)]
    unsafe fn words(p: *const u8) -> Words {
        let mut w = Words::default();
        for i in 0..64 {
            // SAFETY: the caller promises 64 readable bytes.
            let b = unsafe { *p.add(i) };
            w.alnum |= (b.is_ascii_alphanumeric() as u64) << i;
            w.lower |= (b.is_ascii_lowercase() as u64) << i;
            w.digit |= (b.is_ascii_digit() as u64) << i;
        }
        w
    }
}
