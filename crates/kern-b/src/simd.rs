//! The operations the kernel needs from an instruction set, and a version of
//! them in plain Rust.
use crate::bits::Bits;
use crate::plan::{Plan, Splat};
use crate::sparse::{BATCH, follow};

/// Where in a block of 64 bytes each bonus or more is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Levels {
    /// At least 7, 8, 9 and 10.
    pub at_least: [u64; 4],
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
}
