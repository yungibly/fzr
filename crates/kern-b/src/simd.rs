//! The operations the kernel needs from an instruction set.
use crate::lanes::{Out, Tables};
use fzr_core::kernel::Hit;

/// Bytes to load as vectors.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Aligned<const N: usize>(pub [u8; N]);

/// Tables of 16 bytes, for instructions that look up in each 16 byte part of
/// a vector on its own.
pub fn repeat(f: impl Fn(usize) -> u8) -> Aligned<64> {
    Aligned(std::array::from_fn(|i| f(i % 16)))
}

/// The positions of the bits in a byte, one per byte, and their number.
pub static PLACES: ([u64; 256], [u8; 256]) = {
    let (mut places, mut counts) = ([0; 256], [0; 256]);
    let mut i = 0;
    while i < 256 {
        let mut bit = 0;
        while bit < 8 {
            if i >> bit & 1 == 1 {
                places[i] |= bit << (counts[i] * 8);
                counts[i] += 1;
            }
            bit += 1;
        }
        i += 1;
    }
    (places, counts)
};

/// A few sets of ASCII characters, to look bytes up in all of them at once.
/// Bytes from 128 on may count as any other.
// `flags` is for AVX-512 alone.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[derive(Clone, Copy)]
pub struct Sets<const K: usize> {
    /// `low[k][b & 15] & HIGH[b >> 4]` is not 0 if `b` is in set `k`.
    pub low: [Aligned<64>; K],
    /// Bit `7 - k` of `flags[b]` is set if `b` is in set `k`.
    pub flags: Aligned<128>,
}

pub static HIGH: Aligned<64> = {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = if i % 16 < 8 { 1 << (i % 16) } else { 0 };
        i += 1;
    }
    Aligned(t)
};

impl<const K: usize> Sets<K> {
    pub fn new(has: impl Fn(usize, u8) -> bool) -> Sets<K> {
        let bits =
            |n: usize, f: &dyn Fn(usize) -> bool| (0..n).fold(0, |a, i| a | (f(i) as u8) << i);
        Sets {
            low: std::array::from_fn(|k| repeat(|l| bits(8, &|h| has(k, (h * 16 + l) as u8)))),
            flags: Aligned(std::array::from_fn(|b| bits(K, &|i| has(i, b as u8)).reverse_bits())),
        }
    }
}

/// An instruction set. Its operations must only be used on a CPU that has
/// it; that is part of every method's safety contract, next to pointers being
/// valid for what is read and written.
#[allow(clippy::missing_safety_doc)]
pub trait Simd: Copy + 'static {
    /// Bit `i` of `find(p, c, ..)` tells whether `p[i]` is `c`, for 64 bytes,
    /// or its upper case form if `letter`.
    unsafe fn find(p: *const u8, c: u8, letter: bool) -> u64;

    /// Which of 64 bytes are in each set.
    unsafe fn within<const K: usize>(p: *const u8, sets: &Sets<K>) -> [u64; K];

    /// Asks for the cache line of `p`, which need not be valid.
    #[inline(always)]
    fn prefetch(_p: *const u8) {}

    /// Which of up to 64 signatures have all the bits of `want`.
    #[inline(always)]
    unsafe fn having(sigs: &[u64], want: u64) -> u64 {
        sigs.iter().enumerate().fold(0, |a, (i, &s)| a | ((want & !s == 0) as u64) << i)
    }

    /// The lowest `n` bits, or all if `n` is 64 or more, up to 255.
    #[inline(always)]
    unsafe fn below(n: usize) -> u64 {
        if n < 64 { !(!0 << n) } else { !0 }
    }

    /// Copies 64 bytes, and tells which are not 0.
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64;

    /// Which of 64 numbers are not 0. They must be below 256.
    unsafe fn positive(p: *const u16) -> u64;

    /// Writes the hits of the items in `set`, given 64 items' scores, and
    /// returns their number. There must be room for 64, however many it is.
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

    // What follows is for `filter` and `lanes`: a vector of `N` bytes, one for
    // each lane, and sets of lanes.

    const N: usize;
    type V: Copy;
    type M: Copy;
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
    /// `m ? v + 1 : v`
    unsafe fn count(m: Self::M, v: Self::V) -> Self::V;
    /// `m ? a : b`
    unsafe fn pick(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// `m ? max(a, b) : c`
    unsafe fn pick_max(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `table[i]` for `i` below 16; the table repeats every 16 bytes.
    unsafe fn look_up(table: &Aligned<64>, i: Self::V) -> Self::V;
    /// The same for a table that does not repeat, and `i` up to `NTH`.
    unsafe fn nth(table: &Aligned<64>, i: Self::V) -> Self::V;
    const NTH: usize;
    /// Makes ASCII letters lower case.
    unsafe fn lower(v: Self::V) -> Self::V;
    /// Element `l` of vector `c` is `p[from[l] + c]`. Reads `N` of `from`.
    unsafe fn columns(p: *const u8, from: *const u32) -> [Self::V; 16];
    /// The same for `N` columns, one after the other in `out`.
    #[inline(always)]
    unsafe fn transpose(p: *const u8, from: &[u32; 64], out: &mut Aligned<4096>) {
        for part in 0..Self::N / 16 {
            // SAFETY: passed on; `out` has room for `N` vectors.
            unsafe {
                let v = Self::columns(p.add(part * 16), from.as_ptr());
                for c in 0..16 {
                    Self::store(out.0.as_mut_ptr().add((part * 16 + c) * Self::N), v[c]);
                }
            }
        }
    }
    /// How many vectors `filter` should work on in turns, to not wait for one.
    const WAYS: usize;
    /// The set of lanes as bits.
    unsafe fn lanes(m: Self::M) -> u64;

    /// Appends the bytes in `set` of the block `p` to the `n` events in `out`,
    /// and returns the new number, leaving `code` to `encode`. The block starts
    /// at position `at`, and the byte before it must be readable. Up to 64
    /// events more than there are may be written.
    #[inline(always)]
    unsafe fn gather(p: *const u8, mut set: u64, at: u8, out: Out, mut n: usize) -> usize {
        let end = n + set.count_ones() as usize;
        while n < end {
            // Doing a few too many is cheaper than a mispredicted branch.
            for k in n..n + 4 {
                let j = set.trailing_zeros() as usize & 63;
                set &= set.wrapping_sub(1);
                // SAFETY: the caller promises the block, the byte before and
                // the room.
                unsafe {
                    *out.byte.add(k) = *p.add(j);
                    *out.before.add(k) = *p.add(j).sub(1);
                    *out.place.add(k) = at.wrapping_add(j as u8);
                }
            }
            n += 4;
        }
        end
    }

    /// Fills in the codes of the first `n` events, and up to 63 more.
    #[inline(always)]
    unsafe fn encode(t: &Tables, n: usize, out: Out) {
        for e in 0..n {
            // SAFETY: there are `n` events.
            unsafe {
                let now = t.now.0[*out.byte.add(e) as usize & 127];
                let before = t.before.0[*out.before.add(e) as usize & 127];
                *out.code.add(e) = now & 0xf0 | t.rank.0[(before | now & 7) as usize & 63];
            }
        }
    }
}
