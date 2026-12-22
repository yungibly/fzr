//! Sets of positions in an item, as wide as the item needs.
use std::ops::{BitAnd, BitOr, BitXor, Not, Shl, Shr};

pub trait Bits:
    Copy
    + PartialEq
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + Shl<u32, Output = Self>
    + Shr<u32, Output = Self>
{
    const WORDS: usize;
    const NONE: Self;
    fn from_words(w: [u64; 2]) -> Self;
    /// The set made of element `k` of the first `WORDS` arrays.
    fn pick<const N: usize>(sets: &[[u64; N]], k: usize) -> Self;
    /// Positions below `n`, which is 1 to `64 * WORDS`.
    fn first(n: u32) -> Self;
    fn lowest(self) -> u32;
    /// Of a set that is not empty.
    fn highest(self) -> u32;
    fn without_lowest(self) -> Self;
    /// Every position up to the lowest one in the set; all if it is empty.
    fn through_lowest(self) -> Self;
    /// Every position up to the highest one in the set, which is not empty.
    fn through_highest(self) -> Self;
    fn low_word(self) -> u64;
}

macro_rules! bits {
    ($t:ty, $words:literal, |$w:ident| $make:expr) => {
        impl Bits for $t {
            const WORDS: usize = $words;
            const NONE: Self = 0;
            #[inline(always)]
            fn from_words($w: [u64; 2]) -> Self {
                $make
            }
            #[inline(always)]
            fn pick<const N: usize>(sets: &[[u64; N]], k: usize) -> Self {
                Self::from_words([sets[0][k], if $words > 1 { sets[$words - 1][k] } else { 0 }])
            }
            #[inline(always)]
            fn first(n: u32) -> Self {
                debug_assert!(n >= 1 && n <= Self::BITS);
                !0 >> (Self::BITS - n)
            }
            #[inline(always)]
            fn lowest(self) -> u32 {
                self.trailing_zeros()
            }
            #[inline(always)]
            fn highest(self) -> u32 {
                Self::BITS - 1 - self.leading_zeros()
            }
            #[inline(always)]
            fn without_lowest(self) -> Self {
                self & self.wrapping_sub(1)
            }
            #[inline(always)]
            fn through_lowest(self) -> Self {
                self ^ self.wrapping_sub(1)
            }
            #[inline(always)]
            fn through_highest(self) -> Self {
                !0 >> self.leading_zeros()
            }
            #[inline(always)]
            fn low_word(self) -> u64 {
                self as u64
            }
        }
    };
}
bits!(u64, 1, |w| w[0]);
bits!(u128, 2, |w| w[0] as u128 | (w[1] as u128) << 64);
