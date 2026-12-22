//! 32 lanes. Truth values are bytes of all ones or all zeros.
// See `lanes`: a caller vouches for the CPU and the pointers, and there is
// nothing to add in each function.
#![allow(unsafe_op_in_unsafe_fn)]
pub use crate::front::{hits, hits_of};
use crate::lanes::Lanes;
use crate::nibble::Bytes;
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
pub struct L32;

impl Lanes for L32 {
    type V = __m256i;
    type M = __m256i;
    const N: usize = 32;
    #[inline(always)]
    unsafe fn splat(b: u8) -> __m256i {
        _mm256_set1_epi8(b as i8)
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> __m256i {
        _mm256_loadu_si256(p.cast())
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: __m256i) {
        _mm256_storeu_si256(p.cast(), v)
    }
    #[inline(always)]
    unsafe fn load_parts<const SCALE: usize>(base: *const u8, at: *const u32) -> __m256i {
        let low = base.add(SCALE * *at as usize).cast();
        let high = base.add(SCALE * *at.add(16) as usize).cast();
        let low = _mm256_castsi128_si256(_mm_loadu_si128(low));
        _mm256_inserti128_si256::<1>(low, _mm_loadu_si128(high))
    }
    #[inline(always)]
    unsafe fn prefetch(p: *const u8) {
        _mm_prefetch::<_MM_HINT_T0>(p.cast())
    }
    #[inline(always)]
    unsafe fn add(a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi8(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: __m256i, b: __m256i) -> __m256i {
        _mm256_sub_epi8(a, b)
    }
    #[inline(always)]
    unsafe fn subs(a: __m256i, b: __m256i) -> __m256i {
        _mm256_subs_epu8(a, b)
    }
    #[inline(always)]
    unsafe fn max(a: __m256i, b: __m256i) -> __m256i {
        _mm256_max_epu8(a, b)
    }
    #[inline(always)]
    unsafe fn and_v(a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(a, b)
    }
    #[inline(always)]
    unsafe fn or_v(a: __m256i, b: __m256i) -> __m256i {
        _mm256_or_si256(a, b)
    }
    #[inline(always)]
    unsafe fn lookup(table: __m256i, i: __m256i) -> __m256i {
        _mm256_shuffle_epi8(table, i)
    }
    #[inline(always)]
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: __m256i) -> __m256i {
        // The bits that select the parts, at the top of each byte.
        let (bit4, bit5) = (_mm256_slli_epi16::<3>(i), _mm256_slli_epi16::<2>(i));
        let mut found = lookup_part(table, 0, i);
        if n > 16 {
            found = _mm256_blendv_epi8(found, lookup_part(table, 1, i), bit4);
        }
        if n > 32 {
            let (a, b) = (lookup_part(table, 2, i), lookup_part(table, 3, i));
            found = _mm256_blendv_epi8(found, _mm256_blendv_epi8(a, b, bit4), bit5);
        }
        found
    }
    #[inline(always)]
    unsafe fn sets<const K: usize>(
        pair: &[__m256i; 2],
        sets: &[u8; K],
        text: *const u8,
    ) -> [u64; K] {
        let mut found = [0; K];
        for half in 0..2 {
            let v = Self::load(text.add(32 * half));
            // Lookups by whole bytes use the lower half, and give zero for
            // what is not ASCII.
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(v), _mm256_set1_epi8(15));
            let bits = _mm256_and_si256(
                _mm256_shuffle_epi8(pair[0], v),
                _mm256_shuffle_epi8(pair[1], high),
            );
            for k in 0..K {
                let none = Self::eq(Self::and_v(bits, Self::splat(sets[k])), Self::splat(0));
                found[k] |= (!Self::bits(none) & 0xFFFF_FFFF) << (32 * half);
            }
        }
        found
    }
    #[inline(always)]
    unsafe fn none() -> __m256i {
        _mm256_setzero_si256()
    }
    #[inline(always)]
    unsafe fn eq(a: __m256i, b: __m256i) -> __m256i {
        _mm256_cmpeq_epi8(a, b)
    }
    #[inline(always)]
    unsafe fn ge(a: __m256i, b: __m256i) -> __m256i {
        _mm256_cmpeq_epi8(_mm256_max_epu8(a, b), a)
    }
    #[inline(always)]
    unsafe fn gt(a: __m256i, b: __m256i) -> __m256i {
        _mm256_andnot_si256(Self::ge(b, a), _mm256_set1_epi8(-1))
    }
    #[inline(always)]
    unsafe fn and(a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: __m256i, b: __m256i) -> __m256i {
        _mm256_or_si256(a, b)
    }
    #[inline(always)]
    unsafe fn eq_and(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(m, Self::eq(a, b))
    }
    #[inline(always)]
    unsafe fn ge_and(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_and_si256(m, Self::ge(a, b))
    }
    #[inline(always)]
    unsafe fn gt_and(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_andnot_si256(Self::ge(b, a), m)
    }
    #[inline(always)]
    unsafe fn keep(m: __m256i, a: __m256i) -> __m256i {
        _mm256_and_si256(m, a)
    }
    #[inline(always)]
    unsafe fn select(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_blendv_epi8(b, a, m)
    }
    #[inline(always)]
    unsafe fn sub_or(m: __m256i, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        Self::select(m, Self::sub(a, b), c)
    }
    #[inline(always)]
    unsafe fn max_or(m: __m256i, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        Self::select(m, Self::max(a, b), c)
    }
    #[inline(always)]
    unsafe fn count(a: __m256i, x: __m256i, y: __m256i) -> __m256i {
        _mm256_sub_epi8(a, _mm256_cmpeq_epi8(x, y))
    }
    #[inline(always)]
    unsafe fn any(m: __m256i) -> bool {
        _mm256_testz_si256(m, m) == 0
    }
    #[inline(always)]
    unsafe fn bits(m: __m256i) -> u64 {
        _mm256_movemask_epi8(m) as u32 as u64
    }
    #[inline(always)]
    unsafe fn zip(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        (_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b))
    }
}

impl Bytes for L32 {
    #[inline(always)]
    unsafe fn high(v: __m256i) -> __m256i {
        Self::low(_mm256_srli_epi16::<4>(v))
    }
    #[inline(always)]
    unsafe fn low(v: __m256i) -> __m256i {
        _mm256_and_si256(v, _mm256_set1_epi8(15))
    }
    #[inline(always)]
    unsafe fn find(pairs: &[[__m256i; 2]; 2], both: bool, text: *const u8) -> u64 {
        find_32(pairs, both, text) | find_32(pairs, both, text.add(32)) << 32
    }
    #[inline(always)]
    unsafe fn shuffle(from: *const u8, order: &[u8; 16], to: *mut u8) {
        let v = _mm_loadu_si128(from.cast());
        let v = _mm_shuffle_epi8(v, _mm_loadu_si128(order.as_ptr().cast()));
        _mm_storeu_si128(to.cast(), v);
    }
}

/// `Lanes::lookup` in one quarter of a table.
#[inline(always)]
unsafe fn lookup_part(table: &[u8; 64], part: usize, i: __m256i) -> __m256i {
    let t = _mm_loadu_si128(table.as_ptr().add(16 * part).cast());
    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(t), i)
}

/// Half of `Bytes::find`.
#[inline(always)]
unsafe fn find_32(pairs: &[[__m256i; 2]; 2], both: bool, text: *const u8) -> u64 {
    let v = L32::load(text);
    let high = L32::high(v);
    // Lookups by whole bytes use the lower half, and give zero for what is
    // not ASCII.
    let [l, h] = pairs[0];
    let mut found = _mm256_and_si256(_mm256_shuffle_epi8(l, v), _mm256_shuffle_epi8(h, high));
    if both {
        let [l, h] = pairs[1];
        let more = _mm256_and_si256(_mm256_shuffle_epi8(l, v), _mm256_shuffle_epi8(h, high));
        found = _mm256_or_si256(found, more);
    }
    !L32::bits(_mm256_cmpeq_epi8(found, _mm256_setzero_si256())) as u32 as u64
}

/// The items of a group of 64 whose signature has all of `sig`.
#[target_feature(enable = "avx2")]
#[inline]
pub fn with_signature(sigs: &[u64], sig: u64) -> u64 {
    // For a constant length the compiler writes out all of the loop.
    match sigs.first_chunk::<64>() {
        Some(all) => with_signature_among(all, sig),
        None => with_signature_among(sigs, sig),
    }
}
#[target_feature(enable = "avx2")]
#[inline]
fn with_signature_among(sigs: &[u64], sig: u64) -> u64 {
    let want = _mm256_set1_epi64x(sig as i64);
    let (fours, rest) = sigs.as_chunks::<4>();
    let mut all = 0;
    for (i, s) in fours.iter().enumerate() {
        // SAFETY: 32 bytes are readable.
        let s = unsafe { _mm256_loadu_si256(s.as_ptr().cast()) };
        let has = _mm256_cmpeq_epi64(_mm256_and_si256(s, want), want);
        all |= (_mm256_movemask_pd(_mm256_castsi256_pd(has)) as u64) << (4 * i);
    }
    for (i, s) in rest.iter().enumerate() {
        all |= ((s & sig == sig) as u64) << (4 * fours.len() + i);
    }
    all
}
