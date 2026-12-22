//! What x86-64 CPUs may have on top of the baseline.
use crate::lanes::{Out, Tables};
use crate::simd::{Aligned, HIGH, PLACES, Sets, Simd};
use fzr_core::kernel::Hit;
use std::arch::x86_64::*;
use std::mem::offset_of;

/// AVX-512 as of Ice Lake and Zen 4.
#[derive(Clone, Copy)]
pub struct Avx512;

// SAFETY (all blocks): the caller promises the CPU features, and valid
// pointers for what is read and written. `Aligned` tables are aligned.
impl Simd for Avx512 {
    #[inline(always)]
    unsafe fn find(p: *const u8, c: u8, letter: bool) -> u64 {
        unsafe {
            let v = Self::load(p);
            let v = if letter { Self::or(v, Self::splat(0x20)) } else { v };
            _mm512_cmpeq_epi8_mask(v, Self::splat(c))
        }
    }
    #[inline(always)]
    unsafe fn within<const K: usize>(p: *const u8, sets: &Sets<K>) -> [u64; K] {
        let mut out = [0; K];
        unsafe {
            let flags = Self::look_up128(&sets.flags, Self::load(p));
            out[0] = _mm512_movepi8_mask(flags);
            if K > 1 {
                out[1] = _mm512_movepi8_mask(_mm512_add_epi8(flags, flags));
            }
            if K > 2 {
                out[2] = _mm512_movepi8_mask(_mm512_slli_epi16::<2>(flags));
            }
            if K > 3 {
                const { assert!(K <= 4) };
                out[3] = _mm512_movepi8_mask(_mm512_slli_epi16::<3>(flags));
            }
        }
        out
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[inline(always)]
    unsafe fn having(sigs: &[u64], want: u64) -> u64 {
        let mut set = 0;
        let (eights, rest) = sigs.as_chunks::<8>();
        // SAFETY: the masked load reads no more than the elements there are.
        unsafe {
            let want = _mm512_set1_epi64(want as i64);
            let has = |sigs| _mm512_cmpeq_epi64_mask(_mm512_and_si512(sigs, want), want) as u64;
            for (i, sigs) in eights.iter().enumerate() {
                set |= has(_mm512_loadu_si512(sigs.as_ptr().cast())) << (i * 8);
            }
            if !rest.is_empty() {
                let there = 0xff >> (8 - rest.len());
                let sigs = _mm512_maskz_loadu_epi64(there, rest.as_ptr().cast());
                set |= (has(sigs) & there as u64) << (eights.len() * 8);
            }
        }
        set
    }
    #[inline(always)]
    unsafe fn below(n: usize) -> u64 {
        unsafe { _bzhi_u64(!0, n as u32) }
    }
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
        unsafe {
            let v = _mm512_loadu_si512(from.cast());
            _mm512_storeu_si512(out.cast(), _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)));
            _mm512_storeu_si512(
                out.add(32).cast(),
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(v)),
            );
            _mm512_test_epi8_mask(v, v)
        }
    }
    #[inline(always)]
    unsafe fn positive(p: *const u16) -> u64 {
        unsafe {
            let (a, b) = (_mm512_loadu_si512(p.cast()), _mm512_loadu_si512(p.add(32).cast()));
            _mm512_test_epi16_mask(a, a) as u64 | (_mm512_test_epi16_mask(b, b) as u64) << 32
        }
    }
    #[inline(always)]
    unsafe fn emit(first: u32, set: u64, scores: *const u16, out: *mut Hit) -> usize {
        const {
            assert!(
                size_of::<Hit>() == 8 && offset_of!(Hit, item) == 0 && offset_of!(Hit, score) == 4
            )
        };
        let mut n = 0;
        // SAFETY: as above, and a hit is laid out as asserted.
        unsafe {
            let mut item = _mm512_add_epi64(
                _mm512_set1_epi64(first as i64),
                _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7),
            );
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
        unsafe { _mm512_mask_mov_epi8(v, m, _mm512_setzero_si512()) }
    }
    #[inline(always)]
    unsafe fn count(m: u64, v: __m512i) -> __m512i {
        unsafe { _mm512_mask_add_epi8(v, m, v, Self::splat(1)) }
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
    unsafe fn nth(table: &Aligned<64>, i: __m512i) -> __m512i {
        unsafe { _mm512_permutexvar_epi8(i, _mm512_load_si512(table.0.as_ptr().cast())) }
    }
    const NTH: usize = 63;
    #[inline(always)]
    unsafe fn lower(v: __m512i) -> __m512i {
        unsafe {
            let upper =
                _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, Self::splat(b'A')), Self::splat(26));
            _mm512_mask_add_epi8(v, upper, v, Self::splat(0x20))
        }
    }
    #[inline(always)]
    unsafe fn columns(p: *const u8, from: *const u32) -> [__m512i; 16] {
        unsafe {
            let row = |l: usize| _mm_loadu_si128(p.add(*from.add(l) as usize).cast());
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
            a
        }
    }
    const WAYS: usize = 2;
    #[inline(always)]
    unsafe fn lanes(m: u64) -> u64 {
        m
    }
    #[inline(always)]
    unsafe fn gather(p: *const u8, set: u64, at: u8, out: Out, n: usize) -> usize {
        static IOTA: Aligned<64> = {
            let mut t = [0; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = i as u8;
                i += 1;
            }
            Aligned(t)
        };
        unsafe {
            let byte = _mm512_loadu_si512(p.cast());
            let before = _mm512_loadu_si512(p.sub(1).cast());
            let place = _mm512_add_epi8(_mm512_load_si512(IOTA.0.as_ptr().cast()), Self::splat(at));
            _mm512_storeu_si512(out.byte.add(n).cast(), _mm512_maskz_compress_epi8(set, byte));
            _mm512_storeu_si512(out.before.add(n).cast(), _mm512_maskz_compress_epi8(set, before));
            _mm512_storeu_si512(out.place.add(n).cast(), _mm512_maskz_compress_epi8(set, place));
        }
        n + set.count_ones() as usize
    }
    #[inline(always)]
    unsafe fn encode(t: &Tables, n: usize, out: Out) {
        unsafe {
            for e in (0..n).step_by(64) {
                let byte = Self::load(out.byte.add(e));
                let before = Self::load(out.before.add(e));
                let now = Self::look_up128(&t.now, byte);
                let before = Self::look_up128(&t.before, before);
                // before | now & 7
                let pair = _mm512_ternarylogic_epi32::<0xF8>(before, now, _mm512_set1_epi8(7));
                let rank = Self::nth(&t.rank, pair);
                // rank | now & 0xf0
                let code =
                    _mm512_ternarylogic_epi32::<0xF8>(rank, now, _mm512_set1_epi8(0xf0u8 as i8));
                Self::store(out.code.add(e), code);
            }
        }
    }
}

impl Avx512 {
    /// `table[i]` for `i` below 128.
    #[inline(always)]
    unsafe fn look_up128(table: &Aligned<128>, i: __m512i) -> __m512i {
        // SAFETY: the caller promises the CPU features.
        unsafe {
            let t = table.0.as_ptr();
            let (a, b) = (_mm512_load_si512(t.cast()), _mm512_load_si512(t.add(64).cast()));
            _mm512_permutex2var_epi8(a, i, b)
        }
    }
}

#[derive(Clone, Copy)]
pub struct Avx2;

/// A block of 64 bytes. The compiler does not inline library functions that
/// take closures into code for a particular CPU, hence no `map` on these.
type Halves = (__m256i, __m256i);

/// Bit `i` for byte `i`, of which all bits must be set, or none.
// SAFETY (both): the caller promises AVX2 and a valid pointer.
#[inline(always)]
unsafe fn bits((a, b): Halves) -> u64 {
    unsafe { _mm256_movemask_epi8(a) as u32 as u64 | (_mm256_movemask_epi8(b) as u32 as u64) << 32 }
}

#[inline(always)]
unsafe fn halves(p: *const u8) -> Halves {
    unsafe { (_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(32).cast())) }
}

// SAFETY (all blocks): as above.
impl Simd for Avx2 {
    #[inline(always)]
    unsafe fn find(p: *const u8, c: u8, letter: bool) -> u64 {
        unsafe {
            let (a, b) = halves(p);
            let (case, c) = (Self::splat(if letter { 0x20 } else { 0 }), Self::splat(c));
            bits((Self::eq(Self::or(a, case), c), Self::eq(Self::or(b, case), c)))
        }
    }
    #[inline(always)]
    unsafe fn within<const K: usize>(p: *const u8, sets: &Sets<K>) -> [u64; K] {
        let mut out = [0; K];
        unsafe {
            let (a, b) = halves(p);
            let high = (
                Self::look_up(&HIGH, Self::high_nibble(a)),
                Self::look_up(&HIGH, Self::high_nibble(b)),
            );
            for (out, low) in out.iter_mut().zip(&sets.low) {
                let not = |v, high| {
                    Self::eq(Self::and(Self::look_up(low, v), high), _mm256_setzero_si256())
                };
                *out = !bits((not(a, high.0), not(b, high.1)));
            }
        }
        out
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
    unsafe fn below(n: usize) -> u64 {
        unsafe { _bzhi_u64(!0, n as u32) }
    }
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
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
    #[inline(always)]
    unsafe fn positive(p: *const u16) -> u64 {
        let mut set = 0;
        for half in 0..2 {
            unsafe {
                let (a, b) = halves(p.add(half * 32).cast());
                // Each half of the result has eight of `a` and eight of `b`.
                let v = _mm256_permute4x64_epi64::<0b11011000>(_mm256_packus_epi16(a, b));
                let none = _mm256_cmpeq_epi8(v, _mm256_setzero_si256());
                set |= (!_mm256_movemask_epi8(none) as u32 as u64) << (half * 32);
            }
        }
        set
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
    unsafe fn count(m: __m256i, v: __m256i) -> __m256i {
        unsafe { _mm256_sub_epi8(v, m) }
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
    unsafe fn nth(table: &Aligned<64>, i: __m256i) -> __m256i {
        unsafe {
            let t = table.0.as_ptr();
            let low = _mm256_broadcastsi128_si256(_mm_load_si128(t.cast()));
            let high = _mm256_broadcastsi128_si256(_mm_load_si128(t.add(16).cast()));
            let (low, high) = (_mm256_shuffle_epi8(low, i), _mm256_shuffle_epi8(high, i));
            // Bit 4 of the index, moved to where it makes the choice.
            _mm256_blendv_epi8(low, high, _mm256_slli_epi16::<3>(i))
        }
    }
    const NTH: usize = 31;
    #[inline(always)]
    unsafe fn lower(v: __m256i) -> __m256i {
        unsafe {
            // Moves the letters to the bottom of the signed numbers.
            let moved = _mm256_add_epi8(v, Self::splat(128 - b'A'));
            let upper = _mm256_cmpgt_epi8(Self::splat(128 + 26), moved);
            Self::or(v, Self::and(upper, Self::splat(0x20)))
        }
    }
    #[inline(always)]
    unsafe fn columns(p: *const u8, from: *const u32) -> [__m256i; 16] {
        unsafe {
            let row = |l: usize| _mm_loadu_si128(p.add(*from.add(l) as usize).cast());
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
            a
        }
    }
    const WAYS: usize = 2;
    #[inline(always)]
    unsafe fn lanes(m: __m256i) -> u64 {
        unsafe { _mm256_movemask_epi8(m) as u32 as u64 }
    }
    #[inline(always)]
    unsafe fn gather(p: *const u8, set: u64, at: u8, out: Out, mut n: usize) -> usize {
        unsafe {
            for k in 0..4 {
                // Two halves of eight bytes, each with its own destination.
                let low = (set >> (k * 16)) as u8 as usize;
                let high = (set >> (k * 16 + 8)) as u8 as usize;
                let place = _mm_set_epi64x(PLACES.0[high] as i64, PLACES.0[low] as i64);
                let place = _mm_or_si128(place, _mm_set_epi64x(0x08080808_08080808, 0));
                let middle = n + PLACES.1[low] as usize;
                let p = p.add(k * 16);
                let byte = _mm_shuffle_epi8(_mm_loadu_si128(p.cast()), place);
                let before = _mm_shuffle_epi8(_mm_loadu_si128(p.sub(1).cast()), place);
                let place = _mm_add_epi8(place, _mm_set1_epi8(at.wrapping_add(k as u8 * 16) as i8));
                for (out, v) in [(out.byte, byte), (out.before, before), (out.place, place)] {
                    _mm_storel_epi64(out.add(n).cast(), v);
                    out.add(middle).cast::<i64>().write_unaligned(_mm_extract_epi64::<1>(v));
                }
                n = middle + PLACES.1[high] as usize;
            }
        }
        n
    }
    #[inline(always)]
    unsafe fn encode(t: &Tables, n: usize, out: Out) {
        unsafe {
            for e in (0..n).step_by(32) {
                let now = Self::look_up_in::<8>(&t.now.0, Self::load(out.byte.add(e)));
                let before = Self::look_up_in::<8>(&t.before.0, Self::load(out.before.add(e)));
                let pair = Self::or(before, Self::and(now, Self::splat(7)));
                let rank = Self::look_up_in::<4>(&t.rank.0, pair);
                let code = Self::or(rank, Self::and(now, Self::splat(0xf0)));
                Self::store(out.code.add(e), code);
            }
        }
    }
}

impl Avx2 {
    /// `table[i]` for `i` below 128, or in fact the length of the table, which
    /// is `K * 16`; `K` is 4 or 8.
    #[inline(always)]
    unsafe fn look_up_in<const K: usize>(table: &[u8], i: __m256i) -> __m256i {
        debug_assert!(table.len() == K * 16);
        // SAFETY: the caller promises the CPU features.
        unsafe {
            let mut v = [_mm256_setzero_si256(); 8];
            for k in 0..K {
                let part = _mm_loadu_si128(table.as_ptr().add(k * 16).cast());
                v[k] = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(part), i);
            }
            // Bits 4 to 6 of the index, each moved to where it makes a choice.
            let by = [_mm256_slli_epi16::<3>(i), _mm256_slli_epi16::<2>(i), _mm256_add_epi8(i, i)];
            let mut left = K;
            for by in by {
                if left > 1 {
                    left /= 2;
                    for k in 0..left {
                        v[k] = _mm256_blendv_epi8(v[2 * k], v[2 * k + 1], by);
                    }
                }
            }
            v[0]
        }
    }
}
