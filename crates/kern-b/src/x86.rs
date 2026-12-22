use crate::plan::{Plan, Splat};
use crate::simd::{Levels, Simd};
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
            let initial = _mm512_set1_epi8((plan.pattern.tables.initial * 8) as i8);
            let prev = _mm512_mask_mov_epi8(class(before), first as u64, initial);
            // Bits 3 to 5 have the class before, bits 0 to 2 the class.
            let index = _mm512_ternarylogic_epi32::<0xEA>(prev, _mm512_srli_epi16::<3>(cur), _mm512_set1_epi8(7));
            let bonus = _mm512_permutexvar_epi8(index, _mm512_loadu_si512(plan.pair.as_ptr().cast()));
            let level = |n| _mm512_cmpge_epu8_mask(bonus, _mm512_set1_epi8(n));
            Levels { at_least: [level(7), level(8), level(9), level(10)] }
        }
    }
}
