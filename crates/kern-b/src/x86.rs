use crate::lanes::{Aligned, Out, Tables};
use crate::plan::{Plan, Splat};
use crate::simd::{BATCH, Classes, Levels, Simd};
use fzr_core::kernel::Hit;
use std::arch::x86_64::*;
use std::mem::offset_of;

/// AVX-512 as of Ice Lake and Zen 4.
#[derive(Clone, Copy)]
pub struct Avx512;

// SAFETY (all blocks): the caller promises the CPU features, and valid
// pointers for what is read and written. A `Splat` and tables are aligned.
impl Simd for Avx512 {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises the CPU features, 64 readable bytes at
        // `p` and room at `out`; a `Splat` is an aligned vector.
        unsafe {
            let t = _mm512_loadu_si512(p.cast());
            let folded = _mm512_or_si512(t, _mm512_set1_epi8(0x20));
            for (c, char) in chars.iter().enumerate() {
                let t = if c < letters { folded } else { t };
                *out.add(c * stride) = _mm512_cmpeq_epi8_mask(t, _mm512_load_si512(char.0.as_ptr().cast()));
            }
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        // SAFETY: the caller promises the CPU features and readable bytes; the
        // byte before an item is masked out of the load, so it is not read.
        unsafe {
            let class = |v| {
                _mm512_permutex2var_epi8(
                    _mm512_loadu_si512(plan.class8.as_ptr().cast()),
                    v,
                    _mm512_loadu_si512(plan.class8.as_ptr().add(64).cast()),
                )
            };
            let cur = class(_mm512_loadu_si512(p.cast()));
            let before = _mm512_maskz_loadu_epi8(!(first as u64), p.wrapping_sub(1).cast());
            let initial = _mm512_set1_epi8(plan.initial8 as i8);
            let prev = _mm512_mask_mov_epi8(class(before), first as u64, initial);
            // prev | cur >> 3 & 7
            let pair = _mm512_ternarylogic_epi32::<0xF8>(prev, _mm512_srli_epi16::<3>(cur), _mm512_set1_epi8(7));
            let bonus = _mm512_permutexvar_epi8(pair, _mm512_loadu_si512(plan.pair.as_ptr().cast()));
            let level = |n| _mm512_cmpge_epu8_mask(bonus, _mm512_set1_epi8(n));
            Levels { at_least: [level(7), level(8), level(9), level(10)] }
        }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[inline(always)]
    unsafe fn having(sigs: &[u64], want: u64) -> u64 {
        let mut set = 0;
        for (i, sigs) in sigs.chunks(8).enumerate() {
            // SAFETY: the mask covers no more than the elements there are.
            unsafe {
                let there = 0xff >> (8 - sigs.len());
                let v = _mm512_maskz_loadu_epi64(there, sigs.as_ptr().cast());
                let want = _mm512_set1_epi64(want as i64);
                set |= (_mm512_mask_testn_epi64_mask(there, _mm512_andnot_si512(v, want), want) as u64) << (i * 8);
            }
        }
        set
    }
    #[inline(always)]
    unsafe fn follow<const W: usize>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        // SAFETY: the caller promises the CPU features and valid rows.
        unsafe {
            let ones = _mm512_set1_epi64(-1);
            let len = _mm512_loadu_si512(lens.as_ptr().cast());
            let first = |len| _mm512_andnot_si512(_mm512_sllv_epi64(ones, len), ones);
            // rest & !(at ^ (at - 1))
            let cut = |rest, at| _mm512_ternarylogic_epi64::<0x82>(at, _mm512_add_epi64(at, ones), rest);
            let mut rest = first(len);
            let mut rest2 = first(_mm512_subs_epu16(len, _mm512_set1_epi64(64)));
            let mut found = 0;
            for &c in rows {
                let set = sets.as_ptr().add(c as usize * W);
                let at = _mm512_and_si512(_mm512_loadu_si512(set.cast()), rest);
                rest = cut(rest, at);
                found = _mm512_test_epi64_mask(at, at);
                if W > 1 {
                    let at2 = _mm512_and_si512(_mm512_loadu_si512(set.add(1).cast()), rest2);
                    rest2 = _mm512_mask_mov_epi64(cut(rest2, at2), found, rest2);
                    found |= _mm512_test_epi64_mask(at2, at2);
                }
            }
            found as u32
        }
    }
    #[inline(always)]
    unsafe fn extract(set: u64, mask: u64) -> u64 {
        // SAFETY: the caller promises the CPU features.
        unsafe { _pext_u64(set, mask) }
    }
    #[inline(always)]
    unsafe fn weigh(sets: &[u64; 5], weights: &[u16; 5], out: *mut u16) {
        // SAFETY: the caller promises the CPU features and room.
        unsafe {
            for half in 0..2 {
                let mut sum = _mm512_setzero_si512();
                for k in 0..5 {
                    let set = (sets[k] >> (half * 32)) as u32;
                    sum = _mm512_mask_add_epi16(sum, set, sum, _mm512_set1_epi16(weights[k] as i16));
                }
                _mm512_storeu_si512(out.add(half * 32).cast(), sum);
            }
        }
    }
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
        // SAFETY: the caller promises the CPU features and both pointers.
        unsafe {
            let v = _mm512_loadu_si512(from.cast());
            _mm512_storeu_si512(out.cast(), _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)));
            _mm512_storeu_si512(out.add(32).cast(), _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(v)));
            _mm512_test_epi8_mask(v, v)
        }
    }
    #[inline(always)]
    unsafe fn emit(first: u32, set: u64, scores: *const u16, out: *mut Hit) -> usize {
        const { assert!(size_of::<Hit>() == 8 && offset_of!(Hit, item) == 0 && offset_of!(Hit, score) == 4) };
        let mut n = 0;
        // SAFETY: the caller promises the CPU features and both pointers; a
        // hit is laid out as asserted.
        unsafe {
            let mut item = _mm512_add_epi64(_mm512_set1_epi64(first as i64), _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7));
            for k in 0..8 {
                let set = (set >> (k * 8)) as u8;
                let score = _mm512_cvtepu16_epi64(_mm_loadu_si128(scores.add(k * 8).cast()));
                let hits = _mm512_or_si512(item, _mm512_slli_epi64::<32>(score));
                // The form that stores right away is slow on some CPUs.
                _mm512_storeu_si512(out.add(n).cast(), _mm512_maskz_compress_epi64(set, hits));
                n += set.count_ones() as usize;
                item = _mm512_add_epi64(item, _mm512_set1_epi64(8));
            }
        }
        n
    }

    const N: usize = 64;
    type V = __m512i;
    type M = u64;
    #[inline(always)]
    unsafe fn splat(b: u8) -> __m512i {
        unsafe { _mm512_set1_epi8(b as i8) }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> __m512i {
        unsafe { _mm512_loadu_si512(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: __m512i) {
        unsafe { _mm512_storeu_si512(p.cast(), v) }
    }
    #[inline(always)]
    unsafe fn add(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_add_epi8(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_subs_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_or_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn and(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_max_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn high_nibble(a: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(_mm512_srli_epi16::<4>(a), _mm512_set1_epi8(15)) }
    }
    #[inline(always)]
    unsafe fn none() -> u64 {
        0
    }
    #[inline(always)]
    unsafe fn eq(a: __m512i, b: __m512i) -> u64 {
        unsafe { _mm512_cmpeq_epi8_mask(a, b) }
    }
    #[inline(always)]
    unsafe fn has(a: __m512i, bit: __m512i) -> u64 {
        unsafe { _mm512_test_epi8_mask(a, bit) }
    }
    #[inline(always)]
    unsafe fn both(a: u64, b: u64) -> u64 {
        a & b
    }
    #[inline(always)]
    unsafe fn ge(m: u64, a: __m512i, b: __m512i) -> u64 {
        unsafe { _mm512_mask_cmpge_epu8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn unless(m: u64, v: __m512i) -> __m512i {
        unsafe { _mm512_maskz_mov_epi8(!m, v) }
    }
    #[inline(always)]
    unsafe fn pick(m: u64, a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_mask_mov_epi8(b, m, a) }
    }
    #[inline(always)]
    unsafe fn pick_max(m: u64, a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        unsafe { _mm512_mask_max_epu8(c, m, a, b) }
    }
    #[inline(always)]
    unsafe fn look_up(table: &Aligned<64>, i: __m512i) -> __m512i {
        unsafe { _mm512_shuffle_epi8(_mm512_load_si512(table.0.as_ptr().cast()), i) }
    }
    #[inline(always)]
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>) {
        for part in 0..4 {
            unsafe {
                let row = |l: usize| _mm_loadu_si128(p.add(part * 16 + from[l]).cast());
                let mut a = [_mm512_setzero_si512(); 16];
                for l in 0..16 {
                    let v = _mm512_castsi128_si512(row(l));
                    let v = _mm512_inserti32x4::<1>(v, row(l + 16));
                    let v = _mm512_inserti32x4::<2>(v, row(l + 32));
                    a[l] = _mm512_inserti32x4::<3>(v, row(l + 48));
                }
                // Interleaving the halves four times transposes 16 by 16.
                for _ in 0..4 {
                    let last = a;
                    for k in 0..8 {
                        a[2 * k] = _mm512_unpacklo_epi8(last[k], last[k + 8]);
                        a[2 * k + 1] = _mm512_unpackhi_epi8(last[k], last[k + 8]);
                    }
                }
                for (c, v) in a.into_iter().enumerate() {
                    _mm512_store_si512(out.0.as_mut_ptr().add((part * 16 + c) * 64).cast(), v);
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn members(t: &Tables, p: *const u8) -> u64 {
        unsafe {
            let v = _mm512_loadu_si512(p.cast());
            let low = _mm512_shuffle_epi8(_mm512_load_si512(t.low.0.as_ptr().cast()), v);
            let high = _mm512_shuffle_epi8(_mm512_load_si512(t.high.0.as_ptr().cast()), Self::high_nibble(v));
            _mm512_test_epi8_mask(low, high)
        }
    }
    #[inline(always)]
    unsafe fn gather(t: &Tables, p: *const u8, set: u64, starts: u64, at: u8, out: Out, n: usize) {
        static IOTA: Splat = {
            let mut t = [0; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = i as u8;
                i += 1;
            }
            Splat(t)
        };
        unsafe {
            let byte = _mm512_loadu_si512(p.cast());
            let before = _mm512_mask_loadu_epi8(Self::splat(t.initial), !starts, p.wrapping_sub(1).cast());
            let place = _mm512_add_epi8(_mm512_load_si512(IOTA.0.as_ptr().cast()), Self::splat(at));
            _mm512_storeu_si512(out.byte.add(n).cast(), _mm512_maskz_compress_epi8(set, byte));
            _mm512_storeu_si512(out.before.add(n).cast(), _mm512_maskz_compress_epi8(set, before));
            _mm512_storeu_si512(out.place.add(n).cast(), _mm512_maskz_compress_epi8(set, place));
        }
    }
    #[inline(always)]
    unsafe fn encode(t: &Tables, n: usize, out: Out) {
        unsafe {
            let table = |t: &[u8], i: usize| _mm512_load_si512(t.as_ptr().add(i * 64).cast());
            for e in (0..n).step_by(64) {
                let byte = Self::load(out.byte.add(e));
                let before = Self::load(out.before.add(e));
                let now = _mm512_permutex2var_epi8(table(&t.now.0, 0), byte, table(&t.now.0, 1));
                let before = _mm512_permutex2var_epi8(table(&t.before.0, 0), before, table(&t.before.0, 1));
                // before | now & 7
                let pair = _mm512_ternarylogic_epi32::<0xF8>(before, now, _mm512_set1_epi8(7));
                let rank = _mm512_permutexvar_epi8(pair, table(&t.rank.0, 0));
                // rank | now & 0xf0
                let code = _mm512_ternarylogic_epi32::<0xF8>(rank, now, _mm512_set1_epi8(0xf0u8 as i8));
                Self::store(out.code.add(e), code);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Avx2;

/// A block of 64 bytes. The compiler does not inline library functions that
/// take closures into code for a particular CPU, hence no `map` on these.
type Halves = (__m256i, __m256i);

/// Bit `i` for byte `i`, of which all bits must be set, or none.
#[inline(always)]
unsafe fn bits((a, b): Halves) -> u64 {
    unsafe { _mm256_movemask_epi8(a) as u32 as u64 | (_mm256_movemask_epi8(b) as u32 as u64) << 32 }
}

#[inline(always)]
unsafe fn halves(p: *const u8) -> Halves {
    unsafe { (_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(32).cast())) }
}

#[inline(always)]
unsafe fn fold((a, b): Halves) -> Halves {
    unsafe {
        let case = _mm256_set1_epi8(0x20);
        (_mm256_or_si256(a, case), _mm256_or_si256(b, case))
    }
}

/// Which bytes are at least `from` and less than `from + n`.
#[inline(always)]
unsafe fn within((a, b): Halves, from: u8, n: u8) -> u64 {
    // Moves the range to the bottom of the signed ones.
    unsafe {
        let by = _mm256_set1_epi8(128u8.wrapping_sub(from) as i8);
        let end = _mm256_set1_epi8(128u8.wrapping_add(n) as i8);
        bits((_mm256_cmpgt_epi8(end, _mm256_add_epi8(a, by)), _mm256_cmpgt_epi8(end, _mm256_add_epi8(b, by))))
    }
}

/// Which bytes have a bit in common in what the tables say for their low and
/// high nibbles. Bytes from 128 on never do.
#[inline(always)]
unsafe fn members((a, b): Halves, low: &[u8; 64], high: &[u8; 64], mask: u8) -> u64 {
    unsafe {
        let low = _mm256_loadu_si256(low.as_ptr().cast());
        let high = _mm256_and_si256(_mm256_loadu_si256(high.as_ptr().cast()), _mm256_set1_epi8(mask as i8));
        let none = |v| {
            let nibble = _mm256_and_si256(_mm256_srli_epi16::<4>(v), _mm256_set1_epi8(15));
            let both = _mm256_and_si256(_mm256_shuffle_epi8(low, v), _mm256_shuffle_epi8(high, nibble));
            _mm256_cmpeq_epi8(both, _mm256_setzero_si256())
        };
        !bits((none(a), none(b)))
    }
}

// SAFETY (all blocks): as above.
impl Simd for Avx2 {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises the CPU features, 64 readable bytes at
        // `p` and room at `out`; a `Splat` is an aligned vector.
        unsafe {
            let t = halves(p);
            let folded = fold(t);
            for (c, char) in chars.iter().enumerate() {
                let t = if c < letters { folded } else { t };
                let char = _mm256_load_si256(char.0.as_ptr().cast());
                *out.add(c * stride) = bits((_mm256_cmpeq_epi8(t.0, char), _mm256_cmpeq_epi8(t.1, char)));
            }
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        // SAFETY: the caller promises the CPU features and readable bytes.
        unsafe {
            let t = halves(p);
            let white = members(t, &plan.kind_low.0, &plan.kind_high.0, Plan::WHITE);
            let delim = members(t, &plan.kind_low.0, &plan.kind_high.0, !Plan::WHITE);
            let digit = within(t, b'0', 10);
            let alnum = within(fold(t), b'a', 26) | digit;
            let classes = Classes { alnum, lower: within(t, b'a', 26), digit, white, delim };
            classes.levels(plan, if first { None } else { Some(*p.sub(1)) })
        }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[inline(always)]
    unsafe fn having(sigs: &[u64], want: u64) -> u64 {
        let mut set = 0;
        let (fours, rest) = sigs.as_chunks::<4>();
        // SAFETY: the caller promises the CPU features.
        unsafe {
            let want = _mm256_set1_epi64x(want as i64);
            for (i, sigs) in fours.iter().enumerate() {
                let has = _mm256_and_si256(_mm256_loadu_si256(sigs.as_ptr().cast()), want);
                let all = _mm256_castsi256_pd(_mm256_cmpeq_epi64(has, want));
                set |= (_mm256_movemask_pd(all) as u64) << (i * 4);
            }
        }
        for (i, sig) in rest.iter().enumerate() {
            set |= ((want & !sig == 0) as u64) << (fours.len() * 4 + i);
        }
        set
    }
    #[inline(always)]
    unsafe fn follow<const W: usize>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        // SAFETY: the caller promises the CPU features and valid rows.
        unsafe {
            let ones = _mm256_set1_epi64x(-1);
            let zero = _mm256_setzero_si256();
            let first = |len| _mm256_andnot_si256(_mm256_sllv_epi64(ones, len), ones);
            let cut = |rest, at| _mm256_andnot_si256(_mm256_xor_si256(at, _mm256_add_epi64(at, ones)), rest);
            let mut found = 0;
            for half in [0, 4] {
                let len = _mm256_loadu_si256(lens.as_ptr().add(half).cast());
                let mut rest = first(len);
                let mut rest2 = first(_mm256_subs_epu16(len, _mm256_set1_epi64x(64)));
                let mut none = zero;
                for &c in rows {
                    let set = sets.as_ptr().add(c as usize * W);
                    let at = _mm256_and_si256(_mm256_loadu_si256(set.cast::<u64>().add(half).cast()), rest);
                    rest = cut(rest, at);
                    none = _mm256_cmpeq_epi64(at, zero);
                    if W > 1 {
                        let set2 = _mm256_loadu_si256(set.add(1).cast::<u64>().add(half).cast());
                        let at2 = _mm256_and_si256(_mm256_and_si256(set2, rest2), none);
                        rest2 = _mm256_blendv_epi8(rest2, cut(rest2, at2), none);
                        none = _mm256_and_si256(none, _mm256_cmpeq_epi64(at2, zero));
                    }
                }
                found |= (!_mm256_movemask_pd(_mm256_castsi256_pd(none)) as u32 & 15) << half;
            }
            found
        }
    }
    #[inline(always)]
    unsafe fn extract(set: u64, mask: u64) -> u64 {
        // SAFETY: the caller promises the CPU features.
        unsafe { _pext_u64(set, mask) }
    }
    #[inline(always)]
    unsafe fn weigh(sets: &[u64; 5], weights: &[u16; 5], out: *mut u16) {
        // SAFETY: the caller promises the CPU features and room.
        unsafe {
            let bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
            for part in 0..4 {
                let mut sum = _mm256_setzero_si256();
                for k in 0..5 {
                    let set = _mm256_set1_epi16((sets[k] >> (part * 16)) as i16);
                    let is = _mm256_cmpeq_epi16(_mm256_and_si256(set, bit), bit);
                    sum = _mm256_add_epi16(sum, _mm256_and_si256(is, _mm256_set1_epi16(weights[k] as i16)));
                }
                _mm256_storeu_si256(out.add(part * 16).cast(), sum);
            }
        }
    }
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
        // SAFETY: the caller promises the CPU features and both pointers.
        unsafe {
            for part in 0..4 {
                let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(from.add(part * 16).cast()));
                _mm256_storeu_si256(out.add(part * 16).cast(), v);
            }
            let (a, b) = halves(from);
            let zero = _mm256_setzero_si256();
            !bits((_mm256_cmpeq_epi8(a, zero), _mm256_cmpeq_epi8(b, zero)))
        }
    }

    const N: usize = 32;
    type V = __m256i;
    /// All bits of a byte are set, or none.
    type M = __m256i;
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
        unsafe { _mm256_subs_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_or_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn and(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_max_epu8(a, b) }
    }
    #[inline(always)]
    unsafe fn high_nibble(a: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(_mm256_srli_epi16::<4>(a), _mm256_set1_epi8(15)) }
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
    unsafe fn has(a: __m256i, bit: __m256i) -> __m256i {
        unsafe { _mm256_cmpeq_epi8(_mm256_and_si256(a, bit), bit) }
    }
    #[inline(always)]
    unsafe fn both(a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(a, b) }
    }
    #[inline(always)]
    unsafe fn ge(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_and_si256(m, _mm256_cmpeq_epi8(_mm256_max_epu8(a, b), a)) }
    }
    #[inline(always)]
    unsafe fn unless(m: __m256i, v: __m256i) -> __m256i {
        unsafe { _mm256_andnot_si256(m, v) }
    }
    #[inline(always)]
    unsafe fn pick(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
        unsafe { _mm256_blendv_epi8(b, a, m) }
    }
    #[inline(always)]
    unsafe fn pick_max(m: __m256i, a: __m256i, b: __m256i, c: __m256i) -> __m256i {
        unsafe { _mm256_blendv_epi8(c, _mm256_max_epu8(a, b), m) }
    }
    #[inline(always)]
    unsafe fn look_up(table: &Aligned<64>, i: __m256i) -> __m256i {
        unsafe { _mm256_shuffle_epi8(_mm256_load_si256(table.0.as_ptr().cast()), i) }
    }
    #[inline(always)]
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>) {
        for part in 0..2 {
            unsafe {
                let row = |l: usize| _mm_loadu_si128(p.add(part * 16 + from[l]).cast());
                let mut a = [_mm256_setzero_si256(); 16];
                for l in 0..16 {
                    a[l] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(l)), row(l + 16));
                }
                // Interleaving the halves four times transposes 16 by 16.
                for _ in 0..4 {
                    let last = a;
                    for k in 0..8 {
                        a[2 * k] = _mm256_unpacklo_epi8(last[k], last[k + 8]);
                        a[2 * k + 1] = _mm256_unpackhi_epi8(last[k], last[k + 8]);
                    }
                }
                for (c, v) in a.into_iter().enumerate() {
                    _mm256_store_si256(out.0.as_mut_ptr().add((part * 16 + c) * 32).cast(), v);
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn members(t: &Tables, p: *const u8) -> u64 {
        unsafe { members(halves(p), &t.low.0, &t.high.0, !0) }
    }
}
