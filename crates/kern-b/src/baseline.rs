//! Plain Rust, and on x86-64 what every such CPU has.
use crate::simd::{Aligned, Sets, Simd};

#[derive(Clone, Copy)]
pub struct Baseline;

type V = [u8; 16];

/// One vector operation, spelled out for the compiler to recognize.
macro_rules! each {
    (|$i:ident| $e:expr) => {{
        let mut v = [0; 16];
        for $i in 0..16 {
            v[$i] = $e;
        }
        v
    }};
}

#[inline(always)]
fn all_if(b: bool) -> u8 {
    if b { 255 } else { 0 }
}

/// Bit `i` for byte `i`, of which all bits must be set, or none.
#[inline(always)]
fn bits(v: V) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: every x86-64 CPU has SSE2, and `v` is 16 bytes.
        unsafe { _mm_movemask_epi8(_mm_loadu_si128(v.as_ptr().cast())) as u64 }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let v = u128::from_le_bytes(v) & 0x01010101_01010101_01010101_01010101;
        // Adds each bit, shifted to its place, into the top byte of a half.
        let half = |v: u64| v.wrapping_mul(0x01020408_10204080) >> 56;
        half(v as u64) | half((v >> 64) as u64) << 8
    }
}

/// `f` of each 16 bytes of 64, as one bit set.
macro_rules! block {
    ($p:expr, |$v:ident| $e:expr) => {{
        let mut set = 0;
        for k in 0..4 {
            let $v = Self::load($p.add(k * 16));
            set |= bits($e) << (k * 16);
        }
        set
    }};
}

// SAFETY (all blocks): the caller promises valid pointers for what is read
// and written.
impl Simd for Baseline {
    #[inline(always)]
    unsafe fn find(p: *const u8, c: u8, letter: bool) -> u64 {
        let case = if letter { 0x20 } else { 0 };
        unsafe { block!(p, |v| each!(|i| all_if(v[i] | case == c))) }
    }
    #[inline(always)]
    unsafe fn within<const K: usize>(p: *const u8, sets: &Sets<K>) -> [u64; K] {
        let mut flags = [0; 64];
        for i in 0..64 {
            flags[i] = sets.flags.0[unsafe { *p.add(i) } as usize & 127];
        }
        let mut out = [0; K];
        for k in 0..K {
            // SAFETY: `flags` is a block of its own.
            out[k] = unsafe { block!(flags.as_ptr(), |v| each!(|i| all_if(v[i] << k & 128 != 0))) };
        }
        out
    }
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
        for i in 0..64 {
            unsafe { *out.add(i) = *from.add(i) as u16 };
        }
        unsafe { !block!(from, |v| each!(|i| all_if(v[i] == 0))) }
    }
    #[inline(always)]
    unsafe fn positive(p: *const u16) -> u64 {
        let mut set = 0;
        for k in 0..4 {
            let v = unsafe { p.add(k * 16).cast::<[u16; 16]>().read_unaligned() };
            set |= bits(each!(|i| all_if(v[i] != 0))) << (k * 16);
        }
        set
    }

    const N: usize = 16;
    type V = V;
    /// All bits of a byte are set, or none.
    type M = V;
    #[inline(always)]
    unsafe fn splat(b: u8) -> V {
        [b; 16]
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> V {
        unsafe { p.cast::<V>().read() }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: V) {
        unsafe { p.cast::<V>().write(v) }
    }
    #[inline(always)]
    unsafe fn add(a: V, b: V) -> V {
        each!(|i| a[i].wrapping_add(b[i]))
    }
    #[inline(always)]
    unsafe fn sub(a: V, b: V) -> V {
        each!(|i| a[i].saturating_sub(b[i]))
    }
    #[inline(always)]
    unsafe fn or(a: V, b: V) -> V {
        each!(|i| a[i] | b[i])
    }
    #[inline(always)]
    unsafe fn and(a: V, b: V) -> V {
        each!(|i| a[i] & b[i])
    }
    #[inline(always)]
    unsafe fn max(a: V, b: V) -> V {
        each!(|i| a[i].max(b[i]))
    }
    #[inline(always)]
    unsafe fn high_nibble(a: V) -> V {
        each!(|i| a[i] >> 4)
    }
    #[inline(always)]
    unsafe fn none() -> V {
        [0; 16]
    }
    #[inline(always)]
    unsafe fn eq(a: V, b: V) -> V {
        each!(|i| all_if(a[i] == b[i]))
    }
    #[inline(always)]
    unsafe fn has(a: V, bit: V) -> V {
        each!(|i| all_if(a[i] & bit[i] != 0))
    }
    #[inline(always)]
    unsafe fn both(a: V, b: V) -> V {
        each!(|i| a[i] & b[i])
    }
    #[inline(always)]
    unsafe fn ge(m: V, a: V, b: V) -> V {
        each!(|i| m[i] & all_if(a[i] >= b[i]))
    }
    #[inline(always)]
    unsafe fn unless(m: V, v: V) -> V {
        each!(|i| !m[i] & v[i])
    }
    #[inline(always)]
    unsafe fn count(m: V, v: V) -> V {
        each!(|i| v[i].wrapping_sub(m[i]))
    }
    #[inline(always)]
    unsafe fn pick(m: V, a: V, b: V) -> V {
        each!(|i| m[i] & a[i] | !m[i] & b[i])
    }
    #[inline(always)]
    unsafe fn pick_max(m: V, a: V, b: V, c: V) -> V {
        each!(|i| m[i] & a[i].max(b[i]) | !m[i] & c[i])
    }
    #[inline(always)]
    unsafe fn look_up(table: &Aligned<64>, v: V) -> V {
        each!(|i| table.0[v[i] as usize & 15])
    }
    #[inline(always)]
    unsafe fn nth(table: &Aligned<64>, v: V) -> V {
        each!(|i| table.0[v[i] as usize & 63])
    }
    const NTH: usize = 63;
    #[inline(always)]
    unsafe fn lower(v: V) -> V {
        each!(|i| v[i] | if v[i].wrapping_sub(b'A') < 26 { 0x20 } else { 0 })
    }
    #[inline(always)]
    unsafe fn columns(p: *const u8, from: *const u32) -> [V; 16] {
        let mut out = [[0; 16]; 16];
        for l in 0..16 {
            let row = unsafe { Self::load(p.add(*from.add(l) as usize)) };
            for c in 0..16 {
                out[c][l] = row[c];
            }
        }
        out
    }
    const WAYS: usize = 2;
    #[inline(always)]
    unsafe fn lanes(m: V) -> u64 {
        bits(m)
    }
}
