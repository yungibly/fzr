//! 32 lanes. Truth values are bytes of all ones or all zeros.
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
        unsafe { _mm256_set1_epi8(b as i8) }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> __m256i {
        unsafe { _mm256_loadu_si256(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: __m256i) {
        unsafe { _mm256_storeu_si256(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn add(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_add_epi8(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_sub_epi8(a, b) }
    }
    #[inline(always)]
    unsafe fn subs(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_subs_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_max_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn and_v(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn or_v(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_or_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn lookup(table: __m256i, i: __m256i) -> __m256i {
        unsafe { _mm256_shuffle_epi8(table, i) }
    }
    #[inline(always)]
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: __m256i) -> __m256i {
        unsafe {
            let part = |k: usize| {
                let t = _mm_loadu_si128(table.as_ptr().add(16 * k).cast());
                _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(t), i)
            };
            if n <= 16 {
                return part(0);
            }
            // The selecting bit goes to the top of each byte.
            let bit4 = _mm256_slli_epi16::<3>(i);
            let low = _mm256_blendv_epi8(part(0), part(1), bit4);
            if n <= 32 {
                return low;
            }
            let high = _mm256_blendv_epi8(part(2), part(3), bit4);
            _mm256_blendv_epi8(low, high, _mm256_slli_epi16::<2>(i))
        }
    }
    #[inline(always)]
    unsafe fn none() -> __m256i {
        unsafe { _mm256_setzero_si256() }
    }
    #[inline(always)]
    unsafe fn eq(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_cmpeq_epi8(a, b) }
    }
    #[inline(always)]
    unsafe fn ge(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_cmpeq_epi8(_mm256_max_epu8(a, b), a) }
    }
    #[inline(always)]
    unsafe fn gt(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_andnot_si256(Self::ge(b, a), _mm256_set1_epi8(-1)) }
    }
    #[inline(always)]
    unsafe fn and(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_or_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn and_not(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_andnot_si256(b, a) }
    }
    #[inline(always)]
    unsafe fn eq_and(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(m, Self::eq(a, b)) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(m, Self::ge(a, b)) }
    }
    #[inline(always)]
    unsafe fn gt_and(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_andnot_si256(Self::ge(b, a), m) }
    }
    #[inline(always)]
    unsafe fn keep(m: __m256i, a: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(m, a) }
    }
    #[inline(always)]
    unsafe fn select(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_blendv_epi8(b, a, m) }
    }
    #[inline(always)]
    unsafe fn sub_or(m: __m256i, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        unsafe { Self::select(m, Self::sub(a, b), c) }
    }
    #[inline(always)]
    unsafe fn max_or(m: __m256i, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        unsafe { Self::select(m, Self::max(a, b), c) }
    }
    #[inline(always)]
    unsafe fn count(a: __m256i, m: __m256i) -> __m256i {
        unsafe { _mm256_sub_epi8(a, m) }
    }
    #[inline(always)]
    unsafe fn any(m: __m256i) -> bool {
        unsafe { _mm256_testz_si256(m, m) == 0 }
    }
    #[inline(always)]
    unsafe fn bits(m: __m256i) -> u64 {
        unsafe { _mm256_movemask_epi8(m) as u32 as u64 }
    }
    #[inline(always)]
    unsafe fn zip(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
        unsafe { (_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b)) }
    }
}

impl Bytes for L32 {
    #[inline(always)]
    unsafe fn high(v: __m256i) -> __m256i {
        unsafe { Self::low(_mm256_srli_epi16::<4>(v)) }
    }
    #[inline(always)]
    unsafe fn low(v: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(v, _mm256_set1_epi8(15)) }
    }
    #[inline(always)]
    unsafe fn find(pairs: &[[__m256i; 2]; 2], both: bool, text: *const u8) -> u64 {
        unsafe {
            let half = |at: usize| {
                let v = Self::load(text.add(at));
                let high = Self::high(v);
                let look = |[l, h]: [__m256i; 2]| {
                    // Lookups by whole bytes use the lower half, and give zero
                    // for what is not ASCII.
                    _mm256_and_si256(_mm256_shuffle_epi8(l, v), _mm256_shuffle_epi8(h, high))
                };
                let mut found = look(pairs[0]);
                if both {
                    found = _mm256_or_si256(found, look(pairs[1]));
                }
                !Self::bits(_mm256_cmpeq_epi8(found, _mm256_setzero_si256())) as u32 as u64
            };
            half(0) | half(32) << 32
        }
    }
    #[inline(always)]
    unsafe fn shuffle(from: *const u8, order: u64, to: *mut u8) {
        unsafe {
            let v = _mm_loadl_epi64(from.cast());
            let v = _mm_shuffle_epi8(v, _mm_cvtsi64_si128(order as i64));
            _mm_storel_epi64(to.cast(), v);
        }
    }
}

/// The items of a group of 64 whose signature has all of `sig`.
#[target_feature(enable = "avx2")]
#[inline]
pub fn with_signature(sigs: &[u64], sig: u64) -> u64 {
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
