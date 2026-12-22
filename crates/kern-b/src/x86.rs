use crate::bits::Bits;
use crate::plan::{Plan, Splat};
use crate::simd::{Levels, Simd};
use crate::sparse::BATCH;
use std::arch::x86_64::*;

/// AVX-512 as of Ice Lake and Zen 4.
#[derive(Clone, Copy)]
pub struct Avx512;

impl Simd for Avx512 {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises the CPU features, 64 readable bytes at
        // `p` and room at `out`; a `Splat` is an aligned vector.
        unsafe {
            let t = _mm512_loadu_si512(p.cast());
            let folded = _mm512_or_si512(t, _mm512_set1_epi8(0x20));
            let mut c = 0;
            while c < letters {
                let m = _mm512_cmpeq_epi8_mask(folded, _mm512_load_si512(chars.as_ptr().add(c).cast()));
                *out.add(c * stride) = m;
                c += 1;
            }
            while c < chars.len() {
                let m = _mm512_cmpeq_epi8_mask(t, _mm512_load_si512(chars.as_ptr().add(c).cast()));
                *out.add(c * stride) = m;
                c += 1;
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
            // Bits 3 to 5 have the class before, bits 0 to 2 the class.
            let index = _mm512_ternarylogic_epi32::<0xF8>(prev, _mm512_srli_epi16::<3>(cur), _mm512_set1_epi8(7));
            let bonus = _mm512_permutexvar_epi8(index, _mm512_loadu_si512(plan.pair.as_ptr().cast()));
            let level = |n| _mm512_cmpge_epu8_mask(bonus, _mm512_set1_epi8(n));
            Levels { at_least: [level(7), level(8), level(9), level(10)] }
        }
    }
    #[inline(always)]
    unsafe fn follow<B: Bits>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        // SAFETY: the caller promises the CPU features and valid rows.
        unsafe {
            let ones = _mm512_set1_epi64(-1);
            // The highest bits of all ones, as many as `64 - len`, inverted.
            let len = _mm512_loadu_si512(lens.as_ptr().cast());
            let first = |len| _mm512_andnot_si512(_mm512_sllv_epi64(ones, len), ones);
            // rest & !(at ^ (at - 1))
            let cut = |rest, at| _mm512_ternarylogic_epi64::<0x82>(at, _mm512_add_epi64(at, ones), rest);
            let mut rest = first(len);
            let mut found = 0;
            if B::WORDS == 1 {
                for &c in rows {
                    let set = _mm512_loadu_si512(sets.as_ptr().add(c as usize).cast());
                    let at = _mm512_and_si512(set, rest);
                    rest = cut(rest, at);
                    found = _mm512_test_epi64_mask(at, at);
                }
            } else {
                let mut rest2 = first(_mm512_subs_epu16(len, _mm512_set1_epi64(64)));
                for &c in rows {
                    let set = sets.as_ptr().add(c as usize * 2);
                    let at = _mm512_and_si512(_mm512_loadu_si512(set.cast()), rest);
                    let at2 = _mm512_and_si512(_mm512_loadu_si512(set.add(1).cast()), rest2);
                    let none = _mm512_testn_epi64_mask(at, at);
                    rest = cut(rest, at);
                    rest2 = _mm512_mask_mov_epi64(rest2, none, cut(rest2, at2));
                    found = !none | _mm512_test_epi64_mask(at2, at2);
                }
            }
            found as u32
        }
    }
}
