//! AVX-512, AVX2 and SSE4.1.
use crate::simd::*;
use core::arch::x86_64::*;

#[derive(Clone, Copy)]
pub struct Avx512;

// SAFETY (all blocks): the trait's contract; the CPU has AVX-512 F, BW, VL and
// DQ, and pointers are valid as each method's documentation demands.
impl Simd for Avx512 {
    const LANES: usize = 64;
    type V = __m512i;
    type M = __mmask64;

    #[inline(always)]
    unsafe fn splat(b: u8) -> __m512i {
        unsafe { _mm512_set1_epi8(b as i8) }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> __m512i {
        unsafe { _mm512_load_si512(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: __m512i) {
        unsafe { _mm512_store_si512(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn table(t: &[u8; 16]) -> __m512i {
        unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(t.as_ptr().cast())) }
    }
    #[inline(always)]
    unsafe fn lut(t: __m512i, i: __m512i) -> __m512i {
        unsafe { _mm512_shuffle_epi8(t, i) }
    }
    #[inline(always)]
    unsafe fn lut_low(t: __m512i, i: __m512i) -> __m512i {
        unsafe { _mm512_shuffle_epi8(t, i) }
    }
    #[inline(always)]
    unsafe fn high_nibble(v: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(_mm512_srli_epi16(v, 4), _mm512_set1_epi8(15)) }
    }
    #[inline(always)]
    unsafe fn add(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_add_epi8(a, b) }
    }
    #[inline(always)]
    unsafe fn adds(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_adds_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_sub_epi8(a, b) }
    }
    #[inline(always)]
    unsafe fn subs(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_subs_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_max_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_or_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn xor(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_xor_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn no_lanes() -> __mmask64 {
        0
    }
    #[inline(always)]
    unsafe fn eq(a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_cmpeq_epi8_mask(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpeq_epi8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn gt_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpgt_epu8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpge_epu8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn mask_or(a: __mmask64, b: __mmask64) -> __mmask64 {
        a | b
    }
    #[inline(always)]
    unsafe fn select(m: __mmask64, a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_mask_mov_epi8(b, m, a) }
    }
    #[inline(always)]
    unsafe fn keep(m: __mmask64, a: __m512i) -> __m512i {
        unsafe { _mm512_maskz_mov_epi8(m, a) }
    }
    #[inline(always)]
    unsafe fn inc(m: __mmask64, a: __m512i) -> __m512i {
        unsafe { _mm512_mask_add_epi8(a, m, a, _mm512_set1_epi8(1)) }
    }
    #[inline(always)]
    unsafe fn bits(m: __mmask64) -> u64 {
        m
    }
    #[inline(always)]
    unsafe fn largest(v: __m512i) -> u8 {
        unsafe {
            let a = _mm256_max_epu8(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
            largest_128(_mm_max_epu8(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)))
        }
    }
    #[inline(always)]
    unsafe fn transpose(rows: &[*const u8; MAX_LANES], at: usize, out: &mut [__m512i; BLOCK]) {
        unsafe {
            let row = |i: usize| _mm_loadu_si128(rows[i].add(at).cast());
            let mut a = [_mm512_setzero_si512(); 16];
            for i in 0..16 {
                let z = _mm512_castsi128_si512(row(i));
                let z = _mm512_inserti32x4(z, row(i + 16), 1);
                let z = _mm512_inserti32x4(z, row(i + 32), 2);
                a[i] = _mm512_inserti32x4(z, row(i + 48), 3);
            }
            for _ in 0..4 {
                let mut b = [_mm512_setzero_si512(); 16];
                for i in 0..8 {
                    b[2 * i] = _mm512_unpacklo_epi8(a[i], a[i + 8]);
                    b[2 * i + 1] = _mm512_unpackhi_epi8(a[i], a[i + 8]);
                }
                a = b;
            }
            *out = a;
        }
    }
    #[inline(always)]
    unsafe fn supersets(sigs: *const u64, want: u64) -> u64 {
        unsafe {
            let w = _mm512_set1_epi64(want as i64);
            let mut r = 0;
            for i in 0..8 {
                let s = _mm512_loadu_si512(sigs.add(8 * i).cast());
                let missing = _mm512_andnot_si512(s, w);
                r |= u64::from(_mm512_testn_epi64_mask(missing, missing)) << (8 * i);
            }
            r
        }
    }
}

#[inline(always)]
unsafe fn largest_128(v: __m128i) -> u8 {
    // SAFETY: only called from implementations whose CPU has SSE4.1.
    unsafe {
        // `minpos` finds the least of eight 16-bit values.
        let inv = _mm_xor_si128(v, _mm_set1_epi8(-1));
        let inv = _mm_min_epu8(inv, _mm_srli_epi16(inv, 8));
        !(_mm_cvtsi128_si32(_mm_minpos_epu16(inv)) as u8)
    }
}

macro_rules! no_mask_registers {
    ($name:ident, $lanes:expr, $v:ty, $set1:ident, $load:ident, $store:ident, $table:expr,
     $shuffle:ident, $srli:ident, $and:ident, $or:ident, $xor:ident, $zero:ident,
     $add:ident, $adds:ident, $sub:ident, $subs:ident, $max:ident, $cmpeq:ident, $cmpgt:ident,
     $blendv:ident, $movemask:ident, $lo:ident, $hi:ident, $largest:expr, $row:expr) => {
        #[derive(Clone, Copy)]
        pub struct $name;

        // SAFETY (all blocks): the trait's contract, as for `Avx512`.
        impl Simd for $name {
            const LANES: usize = $lanes;
            type V = $v;
            type M = $v;

            #[inline(always)]
            unsafe fn splat(b: u8) -> $v {
                unsafe { $set1(b as i8) }
            }
            #[inline(always)]
            unsafe fn load(p: *const u8) -> $v {
                unsafe { $load(p.cast()) }
            }
            #[inline(always)]
            unsafe fn store(p: *mut u8, v: $v) {
                unsafe { $store(p.cast(), v) }
            }
            #[inline(always)]
            unsafe fn table(t: &[u8; 16]) -> $v {
                unsafe { $table(_mm_loadu_si128(t.as_ptr().cast())) }
            }
            #[inline(always)]
            unsafe fn lut(t: $v, i: $v) -> $v {
                unsafe { $shuffle(t, i) }
            }
            #[inline(always)]
            unsafe fn lut_low(t: $v, i: $v) -> $v {
                unsafe { $shuffle(t, i) }
            }
            #[inline(always)]
            unsafe fn high_nibble(v: $v) -> $v {
                unsafe { $and($srli(v, 4), $set1(15)) }
            }
            #[inline(always)]
            unsafe fn add(a: $v, b: $v) -> $v {
                unsafe { $add(a, b) }
            }
            #[inline(always)]
            unsafe fn adds(a: $v, b: $v) -> $v {
                unsafe { $adds(a, b) }
            }
            #[inline(always)]
            unsafe fn sub(a: $v, b: $v) -> $v {
                unsafe { $sub(a, b) }
            }
            #[inline(always)]
            unsafe fn subs(a: $v, b: $v) -> $v {
                unsafe { $subs(a, b) }
            }
            #[inline(always)]
            unsafe fn max(a: $v, b: $v) -> $v {
                unsafe { $max(a, b) }
            }
            #[inline(always)]
            unsafe fn or(a: $v, b: $v) -> $v {
                unsafe { $or(a, b) }
            }
            #[inline(always)]
            unsafe fn xor(a: $v, b: $v) -> $v {
                unsafe { $xor(a, b) }
            }
            #[inline(always)]
            unsafe fn no_lanes() -> $v {
                unsafe { $zero() }
            }
            #[inline(always)]
            unsafe fn eq(a: $v, b: $v) -> $v {
                unsafe { $cmpeq(a, b) }
            }
            #[inline(always)]
            unsafe fn eq_and(m: $v, a: $v, b: $v) -> $v {
                unsafe { $and(m, $cmpeq(a, b)) }
            }
            #[inline(always)]
            unsafe fn gt_and(m: $v, a: $v, b: $v) -> $v {
                unsafe { $and(m, $cmpgt(a, b)) }
            }
            #[inline(always)]
            unsafe fn ge_and(m: $v, a: $v, b: $v) -> $v {
                unsafe { $and(m, $cmpeq($max(a, b), a)) }
            }
            #[inline(always)]
            unsafe fn mask_or(a: $v, b: $v) -> $v {
                unsafe { $or(a, b) }
            }
            #[inline(always)]
            unsafe fn select(m: $v, a: $v, b: $v) -> $v {
                unsafe { $blendv(b, a, m) }
            }
            #[inline(always)]
            unsafe fn keep(m: $v, a: $v) -> $v {
                unsafe { $and(m, a) }
            }
            #[inline(always)]
            unsafe fn inc(m: $v, a: $v) -> $v {
                unsafe { $sub(a, m) }
            }
            #[inline(always)]
            unsafe fn bits(m: $v) -> u64 {
                unsafe { u64::from($movemask(m) as u32) }
            }
            #[inline(always)]
            unsafe fn largest(v: $v) -> u8 {
                unsafe { largest_128($largest(v)) }
            }
            // Blends take two micro-operations here; `max` does the same job.
            #[inline(always)]
            unsafe fn cell(eq: $v, matched: $v, gap: $v, k: &Consts<Self>) -> ($v, $v, $v) {
                unsafe {
                    let s = $and(matched, eq);
                    let h = $max(s, gap);
                    let m = $and($cmpeq(h, s), eq);
                    let penalty = $max($and(m, k.three), k.one);
                    (h, m, $subs(h, penalty))
                }
            }
            #[inline(always)]
            unsafe fn transpose(rows: &[*const u8; MAX_LANES], at: usize, out: &mut [$v; BLOCK]) {
                unsafe {
                    let mut a = [$zero(); 16];
                    for i in 0..16 {
                        a[i] = $row(rows, i, at);
                    }
                    for _ in 0..4 {
                        let mut b = [$zero(); 16];
                        for i in 0..8 {
                            b[2 * i] = $lo(a[i], a[i + 8]);
                            b[2 * i + 1] = $hi(a[i], a[i + 8]);
                        }
                        a = b;
                    }
                    *out = a;
                }
            }
        }
    };
}

#[inline(always)]
unsafe fn row_128(rows: &[*const u8; MAX_LANES], i: usize, at: usize) -> __m128i {
    // SAFETY: `Simd::transpose` demands 16 readable bytes here.
    unsafe { _mm_loadu_si128(rows[i].add(at).cast()) }
}
#[inline(always)]
unsafe fn row_256(rows: &[*const u8; MAX_LANES], i: usize, at: usize) -> __m256i {
    // SAFETY: as for `row_128`; the CPU has AVX2.
    unsafe {
        let low = _mm256_castsi128_si256(row_128(rows, i, at));
        _mm256_inserti128_si256(low, row_128(rows, i + 16, at), 1)
    }
}
#[inline(always)]
unsafe fn fold_256(v: __m256i) -> __m128i {
    // SAFETY: only called from the AVX2 implementation.
    unsafe { _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)) }
}
#[inline(always)]
unsafe fn same(v: __m128i) -> __m128i {
    v
}

no_mask_registers!(
    Avx2, 32, __m256i, _mm256_set1_epi8, _mm256_load_si256, _mm256_store_si256,
    _mm256_broadcastsi128_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_and_si256,
    _mm256_or_si256, _mm256_xor_si256, _mm256_setzero_si256, _mm256_add_epi8, _mm256_adds_epu8,
    _mm256_sub_epi8, _mm256_subs_epu8, _mm256_max_epu8, _mm256_cmpeq_epi8, _mm256_cmpgt_epi8,
    _mm256_blendv_epi8, _mm256_movemask_epi8, _mm256_unpacklo_epi8, _mm256_unpackhi_epi8,
    fold_256, row_256
);
no_mask_registers!(
    Sse41, 16, __m128i, _mm_set1_epi8, _mm_load_si128, _mm_store_si128, same, _mm_shuffle_epi8,
    _mm_srli_epi16, _mm_and_si128, _mm_or_si128, _mm_xor_si128, _mm_setzero_si128, _mm_add_epi8,
    _mm_adds_epu8, _mm_sub_epi8, _mm_subs_epu8, _mm_max_epu8, _mm_cmpeq_epi8, _mm_cmpgt_epi8,
    _mm_blendv_epi8, _mm_movemask_epi8, _mm_unpacklo_epi8, _mm_unpackhi_epi8, same, row_128
);
