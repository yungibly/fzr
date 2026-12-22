//! The byte-vector operations the engine is written in. One lane is one item.
//!
//! Every method is `unsafe` for one shared reason: the CPU must support the
//! instruction set of the implementing type. `Isa::available` establishes that
//! before any engine function is entered.

/// Lanes in the widest vector.
pub const MAX_LANES: usize = 64;
/// Columns that are transposed at a time.
pub const BLOCK: usize = 16;

pub trait Simd: Copy + 'static {
    const LANES: usize;
    /// One byte per lane.
    type V: Copy;
    /// One truth value per lane.
    type M: Copy;

    unsafe fn splat(b: u8) -> Self::V;
    /// `p` is aligned to 64 bytes.
    unsafe fn load(p: *const u8) -> Self::V;
    /// `p` is aligned to 64 bytes.
    unsafe fn store(p: *mut u8, v: Self::V);
    /// A 16-entry table for [`Simd::lut`].
    unsafe fn table(t: &[u8; 16]) -> Self::V;
    /// `table[i]` for `i < 16`, 0 for `i >= 128`; other indices are not used.
    unsafe fn lut(table: Self::V, i: Self::V) -> Self::V;
    /// As `lut`, but looks at the low four bits only. Bytes from 128 give
    /// an unspecified result.
    unsafe fn lut_low(table: Self::V, i: Self::V) -> Self::V;
    /// The upper four bits, moved down.
    unsafe fn high_nibble(v: Self::V) -> Self::V;

    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn adds(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn subs(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn xor(a: Self::V, b: Self::V) -> Self::V;

    unsafe fn no_lanes() -> Self::M;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    /// `a == b` in the lanes of `m`.
    unsafe fn eq_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    /// `a > b` in the lanes of `m`. Both sides are below 128.
    unsafe fn gt_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    unsafe fn mask_or(a: Self::M, b: Self::M) -> Self::M;
    /// Lane-wise `m ? a : b`.
    unsafe fn select(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// Lane-wise `m ? a : 0`.
    unsafe fn keep(m: Self::M, a: Self::V) -> Self::V;
    /// Adds one in the lanes of `m`.
    unsafe fn inc(m: Self::M, a: Self::V) -> Self::V;
    /// Bit i is lane i.
    unsafe fn bits(m: Self::M) -> u64;
    unsafe fn largest(v: Self::V) -> u8;

    /// One step of the gap recurrence. `matched` scores where `eq` holds,
    /// `gap` is the score of leaving the character unmatched. Gives the cell's
    /// score, whether the match won, and the next column's `gap`.
    #[inline(always)]
    unsafe fn cell(
        eq: Self::M,
        matched: Self::V,
        gap: Self::V,
        k: &Consts<Self>,
    ) -> (Self::V, Self::M, Self::V) {
        unsafe {
            let m = Self::ge_and(eq, matched, gap);
            let h = Self::select(m, matched, gap);
            let next = Self::select(m, Self::subs(matched, k.three), Self::subs(gap, k.one));
            (h, m, next)
        }
    }
    /// `a >= b` in the lanes of `m`.
    unsafe fn ge_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;

    /// Transposes 16 bytes from each of `LANES` rows: `out[c]` holds byte
    /// `at + c` of every row. All of those bytes must be readable.
    unsafe fn transpose(rows: &[*const u8; MAX_LANES], at: usize, out: &mut [Self::V; BLOCK]);

    /// Bit i is set if `sigs[i]` has all bits of `want`, for i < 64.
    #[inline(always)]
    unsafe fn supersets(sigs: *const u64, want: u64) -> u64 {
        let mut r = 0;
        for i in 0..64 {
            // SAFETY: the caller passes 64 readable words.
            r |= u64::from(want & !unsafe { *sigs.add(i) } == 0) << i;
        }
        r
    }
}

pub struct Consts<S: Simd> {
    pub one: S::V,
    pub three: S::V,
}
