//! AVX-512, AVX2 and SSE4.1.
use super::simd::*;
use core::arch::x86_64::*;

/// Needs AVX-512 F, BW, DQ and VL.
#[derive(Clone, Copy)]
pub struct Avx512;

// SAFETY (all blocks): the trait's contract. The CPU has the instructions, and
// pointers are valid as each method's documentation demands.
impl Simd for Avx512 {
    const LANES: usize = 64;
    const WAYS: usize = 1;
    const ROWS: usize = 4;
    type V = __m512i;
    type M = __mmask64;
    /// The bonus, valid only in the lanes of the mask.
    type Run = (__m512i, __mmask64);
    const INDEX_BIAS: u8 = 0x70;

    #[inline(always)]
    fn run_columns(t: &RunTables) -> [&[u8; 16]; 2] {
        t.by_choice()
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn enter<T: Task>(t: T) -> T::Out {
        unsafe { t.run() }
    }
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
    unsafe fn lut_high(t: __m512i, i: __m512i) -> __m512i {
        unsafe {
            let i = _mm512_and_si512(_mm512_srli_epi16(i, 3), _mm512_set1_epi8(15));
            _mm512_shuffle_epi8(t, i)
        }
    }
    #[inline(always)]
    unsafe fn lowercase(v: __m512i) -> __m512i {
        unsafe {
            let from_a = _mm512_sub_epi8(v, _mm512_set1_epi8(b'A' as i8));
            let upper = _mm512_cmplt_epu8_mask(from_a, _mm512_set1_epi8(26));
            _mm512_mask_add_epi8(v, upper, v, _mm512_set1_epi8(32))
        }
    }
    #[inline(always)]
    unsafe fn add(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_add_epi8(a, b) }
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
    unsafe fn and(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_or_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn eq(a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_cmpeq_epi8_mask(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_in(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpeq_epi8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn either(a: __mmask64, b: __mmask64) -> __mmask64 {
        a | b
    }
    #[inline(always)]
    unsafe fn eq_and_gt(a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpeq_epi8_mask(_mm512_cmpgt_epu8_mask(c, d), a, b) }
    }
    #[inline(always)]
    unsafe fn gt(a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_cmpgt_epu8_mask(a, b) }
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
    unsafe fn inc_equal(a: __m512i, b: __m512i, c: __m512i, one: __m512i) -> __m512i {
        // Two cycles less than with a mask.
        unsafe { _mm512_add_epi8(a, _mm512_subs_epu8(one, _mm512_xor_si512(b, c))) }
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
    unsafe fn settle(eq: __mmask64, s: __m512i, gap: __m512i) -> (__m512i, __mmask64, __m512i) {
        unsafe {
            let won = _mm512_mask_cmpge_epu8_mask(eq, s, gap);
            let h = _mm512_mask_mov_epi8(gap, won, s);
            let next = _mm512_subs_epu8(h, _mm512_set1_epi8(1));
            (h, won, _mm512_mask_subs_epu8(next, won, next, _mm512_set1_epi8(2)))
        }
    }
    #[inline(always)]
    unsafe fn settle_wide(
        eq: __mmask64,
        s: [__m512i; 2],
        gap: [__m512i; 2],
    ) -> ([__m512i; 2], __mmask64, [__m512i; 2]) {
        unsafe {
            let one = |eq: __mmask32, s: __m512i, gap: __m512i| {
                let won = _mm512_mask_cmpge_epu16_mask(eq, s, gap);
                let h = _mm512_mask_mov_epi16(gap, won, s);
                let next = _mm512_subs_epu16(h, _mm512_set1_epi16(1));
                (h, won, _mm512_mask_subs_epu16(next, won, next, _mm512_set1_epi16(2)))
            };
            let a = one(eq as __mmask32, s[0], gap[0]);
            let b = one((eq >> 32) as __mmask32, s[1], gap[1]);
            ([a.0, b.0], u64::from(a.1) | u64::from(b.1) << 32, [a.2, b.2])
        }
    }
    #[inline(always)]
    unsafe fn add_wide(h: [__m512i; 2], b: __m512i) -> [__m512i; 2] {
        unsafe {
            let (lo, hi) = (_mm512_castsi512_si256(b), _mm512_extracti64x4_epi64(b, 1));
            [
                _mm512_add_epi16(h[0], _mm512_cvtepu8_epi16(lo)),
                _mm512_add_epi16(h[1], _mm512_cvtepu8_epi16(hi)),
            ]
        }
    }
    #[inline(always)]
    unsafe fn max_wide(a: [__m512i; 2], b: [__m512i; 2]) -> [__m512i; 2] {
        unsafe { [_mm512_max_epu16(a[0], b[0]), _mm512_max_epu16(a[1], b[1])] }
    }
    #[inline(always)]
    unsafe fn read_wide(h: [__m512i; 2], out: &mut [u16; MAX_LANES]) {
        unsafe {
            _mm512_storeu_si512(out.as_mut_ptr().cast(), h[0]);
            _mm512_storeu_si512(out.as_mut_ptr().add(32).cast(), h[1]);
        }
    }
    #[inline(always)]
    unsafe fn run_start(m: __mmask64, b: Bonus<__m512i>) -> Self::Run {
        (b.x, m)
    }
    #[inline(always)]
    unsafe fn run_bonus(run: Self::Run, b: Bonus<__m512i>) -> __m512i {
        unsafe { _mm512_mask_max_epu8(b.own, run.1, run.0, b.own) }
    }
    #[inline(always)]
    unsafe fn run_extend(run: Self::Run, won: __mmask64, b: Bonus<__m512i>) -> Self::Run {
        unsafe { (_mm512_mask_max_epu8(b.x, run.1, run.0, b.y), won) }
    }
    #[inline(always)]
    unsafe fn run_load(p: *const u8, m: *const u64) -> Self::Run {
        unsafe { (Self::load(p), *m) }
    }
    #[inline(always)]
    unsafe fn run_store(p: *mut u8, m: *mut u64, r: Self::Run) {
        unsafe {
            Self::store(p, r.0);
            *m = r.1;
        }
    }
    #[inline(always)]
    unsafe fn row(text: *const u8, rows: &[u32], i: usize) -> __m512i {
        unsafe {
            let z = _mm512_castsi128_si512(row_128(text, rows, i));
            let z = _mm512_inserti32x4::<1>(z, row_128(text, rows, i + 16));
            let z = _mm512_inserti32x4::<2>(z, row_128(text, rows, i + 32));
            _mm512_inserti32x4::<3>(z, row_128(text, rows, i + 48))
        }
    }
    #[inline(always)]
    unsafe fn interleave(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
        unsafe { (_mm512_unpacklo_epi8(a, b), _mm512_unpackhi_epi8(a, b)) }
    }
    #[inline(always)]
    unsafe fn prefetch(p: *const u8) {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[inline(always)]
    unsafe fn nonzero(v: &[u16; 64]) -> u64 {
        unsafe {
            let a = _mm512_loadu_si512(v.as_ptr().cast());
            let b = _mm512_loadu_si512(v.as_ptr().add(32).cast());
            let (a, b) = (_mm512_test_epi16_mask(a, a), _mm512_test_epi16_mask(b, b));
            u64::from(a) | u64::from(b) << 32
        }
    }
    #[inline(always)]
    unsafe fn supersets(sigs: &[u64; 64], want: u64) -> u64 {
        unsafe {
            let w = _mm512_set1_epi64(want as i64);
            let mut r = 0;
            for i in 0..8 {
                let s = _mm512_loadu_si512(sigs.as_ptr().add(8 * i).cast());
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
    ($name:ident, $features:literal, $lanes:expr, $ways:expr, $v:ty, $set1:ident, $set1w:ident, $load:ident, $store:ident,
     $table:expr, $shuffle:ident, $srli:ident, $and:ident, $or:ident, $zero:ident, $add:ident,
     $sub:ident, $subs:ident, $max:ident, $cmpeq:ident, $cmpgt:ident, $blendv:ident,
     $movemask:ident, $lo:ident, $hi:ident, $addw:ident, $subsw:ident, $maxw:ident,
     $cmpeqw:ident, $packs:ident, $packus:ident, $largest:expr, $row:expr, $nonzero:expr, $supersets:expr, $transpose:expr) => {
        #[derive(Clone, Copy)]
        pub struct $name;

        // SAFETY (all blocks): the trait's contract, as for `Avx512`.
        impl Simd for $name {
            const LANES: usize = $lanes;
            const WAYS: usize = $ways;
            const ROWS: usize = 2;
            const COMPACT_SMALL: bool = true;
            type V = $v;
            type M = $v;
            /// The bonus, 0 for none.
            type Run = $v;
            const INDEX_BIAS: u8 = 0x70;

            #[inline(always)]
            fn run_columns(t: &RunTables) -> [&[u8; 16]; 2] {
                t.by_lookup()
            }

            #[target_feature(enable = $features)]
            unsafe fn enter<T: Task>(t: T) -> T::Out {
                unsafe { t.run() }
            }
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
            unsafe fn lut_high(t: $v, i: $v) -> $v {
                unsafe { $shuffle(t, $and($srli(i, 3), $set1(15))) }
            }
            #[inline(always)]
            unsafe fn lowercase(v: $v) -> $v {
                unsafe {
                    // Moves 'Z' to 127, so that greater bytes turn negative.
                    let up = $add(v, $set1(127 - b'Z' as i8));
                    // Bytes from 128 wrap round to at most 0x24.
                    let upper = $cmpgt(up, $set1(127 - 26));
                    $or(v, $and(upper, $set1(32)))
                }
            }
            #[inline(always)]
            unsafe fn add(a: $v, b: $v) -> $v {
                unsafe { $add(a, b) }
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
            unsafe fn and(a: $v, b: $v) -> $v {
                unsafe { $and(a, b) }
            }
            #[inline(always)]
            unsafe fn or(a: $v, b: $v) -> $v {
                unsafe { $or(a, b) }
            }
            #[inline(always)]
            unsafe fn eq(a: $v, b: $v) -> $v {
                unsafe { $cmpeq(a, b) }
            }
            #[inline(always)]
            unsafe fn eq_in(m: $v, a: $v, b: $v) -> $v {
                unsafe { $and(m, $cmpeq(a, b)) }
            }
            #[inline(always)]
            unsafe fn either(a: $v, b: $v) -> $v {
                unsafe { $or(a, b) }
            }
            #[inline(always)]
            unsafe fn eq_and_gt(a: $v, b: $v, c: $v, d: $v) -> $v {
                unsafe { $and($cmpeq(a, b), $cmpgt(c, d)) }
            }
            #[inline(always)]
            unsafe fn gt(a: $v, b: $v) -> $v {
                unsafe { $cmpgt(a, b) }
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
            unsafe fn inc_equal(a: $v, b: $v, c: $v, _: $v) -> $v {
                unsafe { $sub(a, Self::eq(b, c)) }
            }
            #[inline(always)]
            unsafe fn bits(m: $v) -> u64 {
                unsafe { u64::from($movemask(m) as u32) }
            }
            #[inline(always)]
            unsafe fn largest(v: $v) -> u8 {
                unsafe { largest_128($largest(v)) }
            }
            // `max` instead of blends, which take two micro-operations.
            #[inline(always)]
            unsafe fn settle(eq: $v, s: $v, gap: $v) -> ($v, $v, $v) {
                unsafe {
                    let s = $and(s, eq);
                    let h = $max(s, gap);
                    let ge = $cmpeq(h, s);
                    let won = $and(ge, eq);
                    // When `eq == 0`, either `gap > 0` (`ge == 0`) or `gap == 0`
                    // (`subs(h, 1) == 0`), so `ge` suffices without waiting for `won`.
                    let next = $subs($subs(h, $set1(1)), $and(ge, $set1(2)));
                    (h, won, next)
                }
            }
            #[inline(always)]
            unsafe fn settle_wide(eq: $v, s: [$v; 2], gap: [$v; 2]) -> ([$v; 2], $v, [$v; 2]) {
                unsafe {
                    let eq = [$lo(eq, eq), $hi(eq, eq)];
                    let s = [$and(s[0], eq[0]), $and(s[1], eq[1])];
                    let h = Self::max_wide(s, gap);
                    let ge0 = $cmpeqw(h[0], s[0]);
                    let ge1 = $cmpeqw(h[1], s[1]);
                    let won = [$and(ge0, eq[0]), $and(ge1, eq[1])];
                    let next = [
                        $subsw($subsw(h[0], $set1w(1)), $and(ge0, $set1w(2))),
                        $subsw($subsw(h[1], $set1w(1)), $and(ge1, $set1w(2))),
                    ];
                    (h, $packs(won[0], won[1]), next)
                }
            }
            #[inline(always)]
            unsafe fn add_wide(h: [$v; 2], b: $v) -> [$v; 2] {
                unsafe { [$addw(h[0], $lo(b, $zero())), $addw(h[1], $hi(b, $zero()))] }
            }
            #[inline(always)]
            unsafe fn max_wide(a: [$v; 2], b: [$v; 2]) -> [$v; 2] {
                unsafe { [$maxw(a[0], b[0]), $maxw(a[1], b[1])] }
            }
            #[inline(always)]
            unsafe fn read_wide(h: [$v; 2], out: &mut [u16; MAX_LANES]) {
                unsafe {
                    let low = $set1w(255);
                    let l = $packus($and(h[0], low), $and(h[1], low));
                    let u = $packus($srli(h[0], 8), $srli(h[1], 8));
                    let (mut lb, mut ub) = ([0u8; $lanes], [0u8; $lanes]);
                    (&raw mut lb).cast::<$v>().write_unaligned(l);
                    (&raw mut ub).cast::<$v>().write_unaligned(u);
                    for i in 0..$lanes {
                        out[i] = u16::from_le_bytes([lb[i], ub[i]]);
                    }
                }
            }
            #[inline(always)]
            unsafe fn run_start(m: $v, b: Bonus<$v>) -> $v {
                unsafe { $and(m, $shuffle(Self::table(&EXTEND), b.x)) }
            }
            #[inline(always)]
            unsafe fn run_bonus(run: $v, b: Bonus<$v>) -> $v {
                unsafe { $max(run, b.own) }
            }
            #[inline(always)]
            unsafe fn run_extend(run: $v, won: $v, b: Bonus<$v>) -> $v {
                unsafe { $and(won, $shuffle(Self::table(&EXTEND), $max(run, b.x))) }
            }
            #[inline(always)]
            unsafe fn run_load(p: *const u8, _: *const u64) -> $v {
                unsafe { Self::load(p) }
            }
            #[inline(always)]
            unsafe fn run_store(p: *mut u8, _: *mut u64, r: $v) {
                unsafe { Self::store(p, r) }
            }
            #[inline(always)]
            unsafe fn prefetch(p: *const u8) {
                unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
            }
            #[inline(always)]
            unsafe fn nonzero(v: &[u16; 64]) -> u64 {
                unsafe { $nonzero(v) }
            }
            #[inline(always)]
            unsafe fn supersets(sigs: &[u64; 64], want: u64) -> u64 {
                unsafe { $supersets(sigs, want) }
            }
            #[inline(always)]
            unsafe fn transpose(text: *const u8, rows: &[u32]) -> [$v; BLOCK] {
                unsafe { $transpose(text, rows) }
            }
            #[inline(always)]
            unsafe fn row(text: *const u8, rows: &[u32], i: usize) -> $v {
                unsafe { $row(text, rows, i) }
            }
            #[inline(always)]
            unsafe fn interleave(a: $v, b: $v) -> ($v, $v) {
                unsafe { ($lo(a, b), $hi(a, b)) }
            }
        }
    };
}

#[inline(always)]
unsafe fn row_128(text: *const u8, rows: &[u32], i: usize) -> __m128i {
    // SAFETY: `Simd::row` demands 16 readable bytes here.
    unsafe { _mm_loadu_si128(text.add(rows[i] as usize).cast()) }
}
#[inline(always)]
unsafe fn row_256(text: *const u8, rows: &[u32], i: usize) -> __m256i {
    // SAFETY: as for `row_128`; the CPU has AVX2.
    unsafe {
        let low = _mm256_castsi128_si256(row_128(text, rows, i));
        _mm256_inserti128_si256(low, row_128(text, rows, i + 16), 1)
    }
}
#[inline(always)]
unsafe fn fold_256(v: __m256i) -> __m128i {
    // SAFETY: only called from the AVX2 implementation.
    unsafe { _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)) }
}
#[inline(always)]
fn same(v: __m128i) -> __m128i {
    v
}

#[inline(always)]
unsafe fn nonzero_256(v: &[u16; 64]) -> u64 {
    // SAFETY: called from AVX2 code; `v` has 64 elements.
    unsafe {
        let zero = _mm256_setzero_si256();
        let mut r = 0u64;
        for i in 0..2 {
            let a = _mm256_loadu_si256(v.as_ptr().add(32 * i).cast());
            let b = _mm256_loadu_si256(v.as_ptr().add(32 * i + 16).cast());
            let p = _mm256_packs_epi16(_mm256_cmpeq_epi16(a, zero), _mm256_cmpeq_epi16(b, zero));
            let ordered = _mm256_permute4x64_epi64::<0xD8>(p);
            r |= u64::from(!_mm256_movemask_epi8(ordered) as u32) << (32 * i);
        }
        r
    }
}
#[inline(always)]
unsafe fn nonzero_128(v: &[u16; 64]) -> u64 {
    // SAFETY: called from SSE4.1 code; `v` has 64 elements.
    unsafe {
        let zero = _mm_setzero_si128();
        let mut r = 0u64;
        for (i, v) in v.chunks_exact(16).enumerate() {
            let a = _mm_loadu_si128(v.as_ptr().cast());
            let b = _mm_loadu_si128(v.as_ptr().add(8).cast());
            let z = _mm_packs_epi16(_mm_cmpeq_epi16(a, zero), _mm_cmpeq_epi16(b, zero));
            r |= u64::from(!_mm_movemask_epi8(z) as u16) << (16 * i);
        }
        r
    }
}
#[inline(always)]
unsafe fn supersets_256(sigs: &[u64; 64], want: u64) -> u64 {
    // SAFETY: called from AVX2 code; `sigs` has 64 elements.
    unsafe {
        let w = _mm256_set1_epi64x(want as i64);
        let z = _mm256_setzero_si256();
        let mut r = 0u64;
        for i in 0..16 {
            let s = _mm256_loadu_si256(sigs.as_ptr().add(4 * i).cast());
            let eq = _mm256_cmpeq_epi64(_mm256_andnot_si256(s, w), z);
            let m = _mm256_movemask_pd(_mm256_castsi256_pd(eq)) as u32 as u64;
            r |= m << (4 * i);
        }
        r
    }
}
#[inline(always)]
unsafe fn supersets_128(sigs: &[u64; 64], want: u64) -> u64 {
    // SAFETY: called from SSE4.1 code; `sigs` has 64 elements.
    unsafe {
        let w = _mm_set1_epi64x(want as i64);
        let z = _mm_setzero_si128();
        let mut r = 0u64;
        for i in 0..32 {
            let s = _mm_loadu_si128(sigs.as_ptr().add(2 * i).cast());
            let eq = _mm_cmpeq_epi64(_mm_andnot_si128(s, w), z);
            let m = _mm_movemask_pd(_mm_castsi128_pd(eq)) as u32 as u64;
            r |= m << (2 * i);
        }
        r
    }
}
#[inline(always)]
unsafe fn transpose_256(text: *const u8, rows: &[u32]) -> [__m256i; BLOCK] {
    // SAFETY: called from AVX2 code; `rows` has 32 elements and 16 bytes are
    // readable at `text + rows[l]`.
    unsafe {
        macro_rules! quad {
            ($base:expr) => {{
                let r0 = row_256(text, rows, $base);
                let r1 = row_256(text, rows, $base + 1);
                let r2 = row_256(text, rows, $base + 2);
                let r3 = row_256(text, rows, $base + 3);
                let a0 = _mm256_unpacklo_epi8(r0, r1);
                let a1 = _mm256_unpackhi_epi8(r0, r1);
                let a2 = _mm256_unpacklo_epi8(r2, r3);
                let a3 = _mm256_unpackhi_epi8(r2, r3);
                [
                    _mm256_unpacklo_epi16(a0, a2),
                    _mm256_unpackhi_epi16(a0, a2),
                    _mm256_unpacklo_epi16(a1, a3),
                    _mm256_unpackhi_epi16(a1, a3),
                ]
            }};
        }
        let q0 = quad!(0);
        let q1 = quad!(4);
        let q2 = quad!(8);
        let q3 = quad!(12);
        macro_rules! finish {
            ($g:expr) => {{
                let p0 = _mm256_unpacklo_epi32(q0[$g], q1[$g]);
                let p1 = _mm256_unpackhi_epi32(q0[$g], q1[$g]);
                let p2 = _mm256_unpacklo_epi32(q2[$g], q3[$g]);
                let p3 = _mm256_unpackhi_epi32(q2[$g], q3[$g]);
                (
                    _mm256_unpacklo_epi64(p0, p2),
                    _mm256_unpackhi_epi64(p0, p2),
                    _mm256_unpacklo_epi64(p1, p3),
                    _mm256_unpackhi_epi64(p1, p3),
                )
            }};
        }
        let (c0, c1, c2, c3) = finish!(0);
        let (c4, c5, c6, c7) = finish!(1);
        let (c8, c9, c10, c11) = finish!(2);
        let (c12, c13, c14, c15) = finish!(3);
        [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]
    }
}
#[inline(always)]
unsafe fn transpose_128(text: *const u8, rows: &[u32]) -> [__m128i; BLOCK] {
    // SAFETY: called from SSE4.1 code; `rows` has 16 elements and 16 bytes are
    // readable at `text + rows[l]`.
    unsafe {
        macro_rules! quad {
            ($base:expr) => {{
                let r0 = row_128(text, rows, $base);
                let r1 = row_128(text, rows, $base + 1);
                let r2 = row_128(text, rows, $base + 2);
                let r3 = row_128(text, rows, $base + 3);
                let a0 = _mm_unpacklo_epi8(r0, r1);
                let a1 = _mm_unpackhi_epi8(r0, r1);
                let a2 = _mm_unpacklo_epi8(r2, r3);
                let a3 = _mm_unpackhi_epi8(r2, r3);
                [
                    _mm_unpacklo_epi16(a0, a2),
                    _mm_unpackhi_epi16(a0, a2),
                    _mm_unpacklo_epi16(a1, a3),
                    _mm_unpackhi_epi16(a1, a3),
                ]
            }};
        }
        let q0 = quad!(0);
        let q1 = quad!(4);
        let q2 = quad!(8);
        let q3 = quad!(12);
        macro_rules! finish {
            ($g:expr) => {{
                let p0 = _mm_unpacklo_epi32(q0[$g], q1[$g]);
                let p1 = _mm_unpackhi_epi32(q0[$g], q1[$g]);
                let p2 = _mm_unpacklo_epi32(q2[$g], q3[$g]);
                let p3 = _mm_unpackhi_epi32(q2[$g], q3[$g]);
                (
                    _mm_unpacklo_epi64(p0, p2),
                    _mm_unpackhi_epi64(p0, p2),
                    _mm_unpacklo_epi64(p1, p3),
                    _mm_unpackhi_epi64(p1, p3),
                )
            }};
        }
        let (c0, c1, c2, c3) = finish!(0);
        let (c4, c5, c6, c7) = finish!(1);
        let (c8, c9, c10, c11) = finish!(2);
        let (c12, c13, c14, c15) = finish!(3);
        [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15]
    }
}

no_mask_registers!(
    Avx2,
    "avx2,bmi1,bmi2,lzcnt,popcnt",
    32,
    2,
    __m256i,
    _mm256_set1_epi8,
    _mm256_set1_epi16,
    _mm256_load_si256,
    _mm256_store_si256,
    _mm256_broadcastsi128_si256,
    _mm256_shuffle_epi8,
    _mm256_srli_epi16,
    _mm256_and_si256,
    _mm256_or_si256,
    _mm256_setzero_si256,
    _mm256_add_epi8,
    _mm256_sub_epi8,
    _mm256_subs_epu8,
    _mm256_max_epu8,
    _mm256_cmpeq_epi8,
    _mm256_cmpgt_epi8,
    _mm256_blendv_epi8,
    _mm256_movemask_epi8,
    _mm256_unpacklo_epi8,
    _mm256_unpackhi_epi8,
    _mm256_add_epi16,
    _mm256_subs_epu16,
    _mm256_max_epu16,
    _mm256_cmpeq_epi16,
    _mm256_packs_epi16,
    _mm256_packus_epi16,
    fold_256,
    row_256,
    nonzero_256,
    supersets_256,
    transpose_256
);
no_mask_registers!(
    Sse41,
    "sse4.1",
    16,
    1,
    __m128i,
    _mm_set1_epi8,
    _mm_set1_epi16,
    _mm_load_si128,
    _mm_store_si128,
    same,
    _mm_shuffle_epi8,
    _mm_srli_epi16,
    _mm_and_si128,
    _mm_or_si128,
    _mm_setzero_si128,
    _mm_add_epi8,
    _mm_sub_epi8,
    _mm_subs_epu8,
    _mm_max_epu8,
    _mm_cmpeq_epi8,
    _mm_cmpgt_epi8,
    _mm_blendv_epi8,
    _mm_movemask_epi8,
    _mm_unpacklo_epi8,
    _mm_unpackhi_epi8,
    _mm_add_epi16,
    _mm_subs_epu16,
    _mm_max_epu16,
    _mm_cmpeq_epi16,
    _mm_packs_epi16,
    _mm_packus_epi16,
    same,
    row_128,
    nonzero_128,
    supersets_128,
    transpose_128
);
