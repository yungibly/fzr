use crate::bits::Bits;
use crate::lanes::{Aligned, Buffers, Lanes, Tables, events_by_bit};
use crate::plan::{Plan, Splat};
use crate::simd::{Levels, Simd, Words};
use crate::sparse::{BATCH, follow};
use fzr_core::PAD;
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
    unsafe fn words(p: *const u8) -> Words {
        // SAFETY: the caller promises the CPU features and 64 readable bytes.
        unsafe {
            let t = _mm512_loadu_si512(p.cast());
            let within = |v, from: u8, n: u8| {
                let v = _mm512_sub_epi8(v, _mm512_set1_epi8(from as i8));
                _mm512_cmplt_epu8_mask(v, _mm512_set1_epi8(n as i8))
            };
            let folded = _mm512_or_si512(t, _mm512_set1_epi8(0x20));
            let digit = within(t, b'0', 10);
            Words { alnum: within(folded, b'a', 26) | digit, lower: within(t, b'a', 26), digit }
        }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[inline(always)]
    unsafe fn follow<B: Bits>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        // SAFETY: the caller promises the CPU features and valid rows.
        unsafe {
            let ones = _mm512_set1_epi64(-1);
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

// SAFETY (all of them): the caller promises the CPU features, and valid
// pointers where there are any.
impl Lanes for Avx512 {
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
            // SAFETY: as above.
            unsafe {
                let row = |l: usize| _mm_loadu_si128(p.add(part * 16 + from[l]).cast());
                let mut a: [__m512i; 16] = std::array::from_fn(|l| {
                    let v = _mm512_castsi128_si512(row(l));
                    let v = _mm512_inserti32x4::<1>(v, row(l + 16));
                    let v = _mm512_inserti32x4::<2>(v, row(l + 32));
                    _mm512_inserti32x4::<3>(v, row(l + 48))
                });
                // Interleaving the halves four times transposes 16 by 16.
                for _ in 0..4 {
                    a = std::array::from_fn(|k| match k % 2 {
                        0 => _mm512_unpacklo_epi8(a[k / 2], a[k / 2 + 8]),
                        _ => _mm512_unpackhi_epi8(a[k / 2], a[k / 2 + 8]),
                    });
                }
                for (c, v) in a.into_iter().enumerate() {
                    _mm512_store_si512(out.0.as_mut_ptr().add((part * 16 + c) * 64).cast(), v);
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn events(t: &Tables, text: &[u8], buf: &mut Buffers) -> usize {
        static IOTA: Splat = {
            let mut t = [0; 64];
            let mut i = 0;
            while i < 64 {
                t[i] = i as u8;
                i += 1;
            }
            Splat(t)
        };
        let blocks = (text.len() - PAD).div_ceil(64);
        // SAFETY: `scan` made room for all events, plus a vector.
        unsafe {
            let table = |t: &[u8], i: usize| _mm512_load_si512(t.as_ptr().add(i * 64).cast());
            let (low, high) = (table(&t.low.0, 0), table(&t.high.0, 0));
            let iota = table(&IOTA.0, 0);
            let [bytes, befores] = &mut buf.bytes;
            let (bytes, befores) = (bytes.as_mut_ptr(), befores.as_mut_ptr());
            let place = buf.place.as_mut_ptr().add(1);
            let starts = buf.starts.as_ptr();
            let sets = buf.blocks.as_mut_ptr();
            let mut n = 0;
            for b in 0..blocks {
                let p = text.as_ptr().add(b * 64);
                Self::prefetch(p.wrapping_add(1024));
                let v = _mm512_loadu_si512(p.cast());
                let hit = _mm512_test_epi8_mask(
                    _mm512_shuffle_epi8(low, v),
                    _mm512_shuffle_epi8(high, Self::high_nibble(v)),
                );
                let mut set = hit;
                if let Some(skip) = buf.skip.get(b) {
                    set &= !skip;
                }
                set |= *starts.add(b);
                sets.add(b).write((set, n as u32));
                let before = _mm512_maskz_loadu_epi8(!((b == 0) as u64), p.wrapping_sub(1).cast());
                let position = _mm512_add_epi8(iota, _mm512_set1_epi8((b * 64) as i8));
                _mm512_storeu_si512(bytes.add(n).cast(), _mm512_maskz_compress_epi8(set, v));
                _mm512_storeu_si512(befores.add(n).cast(), _mm512_maskz_compress_epi8(set, before));
                _mm512_storeu_si512(place.add(n).cast(), _mm512_maskz_compress_epi8(set, position));
                n += set.count_ones() as usize;
            }
            for e in (0..n).step_by(64) {
                let byte = _mm512_loadu_si512(bytes.add(e).cast());
                let before = _mm512_loadu_si512(befores.add(e).cast());
                let now = _mm512_permutex2var_epi8(table(&t.now.0, 0), byte, table(&t.now.0, 1));
                let before = _mm512_permutex2var_epi8(table(&t.before.0, 0), before, table(&t.before.0, 1));
                // before | now & 7
                let pair = _mm512_ternarylogic_epi32::<0xF8>(before, now, _mm512_set1_epi8(7));
                let rank = _mm512_permutexvar_epi8(pair, table(&t.rank.0, 0));
                // rank | now & 0xf0
                let code = _mm512_ternarylogic_epi32::<0xF8>(rank, now, _mm512_set1_epi8(0xf0u8 as i8));
                _mm512_storeu_si512(buf.code.as_mut_ptr().add(e).cast(), code);
            }
            n
        }
    }
}

#[derive(Clone, Copy)]
pub struct Avx2;

/// Bit `i` for byte `i` of the two halves of a block.
#[inline(always)]
unsafe fn bits(v: [__m256i; 2]) -> u64 {
    unsafe { _mm256_movemask_epi8(v[0]) as u32 as u64 | (_mm256_movemask_epi8(v[1]) as u32 as u64) << 32 }
}

/// Whether bytes are at least `from` and less than `from + n`, up to 128.
#[inline(always)]
unsafe fn within(v: __m256i, from: u8, n: u8) -> __m256i {
    // Moves the range to the bottom of the signed ones.
    unsafe {
        let v = _mm256_add_epi8(v, _mm256_set1_epi8(128u8.wrapping_sub(from) as i8));
        _mm256_cmpgt_epi8(_mm256_set1_epi8(128u8.wrapping_add(n) as i8), v)
    }
}

impl Simd for Avx2 {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises the CPU features, 64 readable bytes at
        // `p` and room at `out`; a `Splat` is an aligned vector.
        unsafe {
            let t = [0, 32].map(|o| _mm256_loadu_si256(p.add(o).cast()));
            let folded = t.map(|t| _mm256_or_si256(t, _mm256_set1_epi8(0x20)));
            for (c, char) in chars.iter().enumerate() {
                let t = if c < letters { folded } else { t };
                let char = _mm256_load_si256(char.0.as_ptr().cast());
                *out.add(c * stride) = bits(t.map(|t| _mm256_cmpeq_epi8(t, char)));
            }
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        // SAFETY: the caller promises the CPU features and readable bytes.
        unsafe {
            let words = Self::words(p);
            let t = [0, 32].map(|o| _mm256_loadu_si256(p.add(o).cast()));
            let table = |t: &[u8; 64]| _mm256_load_si256(t.as_ptr().cast());
            let kinds = t.map(|t| {
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(t), _mm256_set1_epi8(15));
                _mm256_and_si256(
                    _mm256_shuffle_epi8(table(&plan.kind_low.0), t),
                    _mm256_shuffle_epi8(table(&plan.kind_high.0), high),
                )
            });
            let white = bits(kinds.map(|k| _mm256_cmpgt_epi8(_mm256_and_si256(k, _mm256_set1_epi8(Plan::WHITE as i8)), _mm256_setzero_si256())));
            let delim = bits(kinds.map(|k| _mm256_cmpgt_epi8(_mm256_and_si256(k, _mm256_set1_epi8(!Plan::WHITE as i8)), _mm256_setzero_si256())));
            Levels::new(plan, words, white, delim, if first { None } else { Some(*p.sub(1)) })
        }
    }
    #[inline(always)]
    unsafe fn words(p: *const u8) -> Words {
        // SAFETY: the caller promises the CPU features and 64 readable bytes.
        unsafe {
            let t = [0, 32].map(|o| _mm256_loadu_si256(p.add(o).cast()));
            let letter = t.map(|t| within(_mm256_or_si256(t, _mm256_set1_epi8(0x20)), b'a', 26));
            let digit = bits(t.map(|t| within(t, b'0', 10)));
            // Shifted left by two, the sign bit tells the case.
            let lower = bits(t.map(|t| _mm256_slli_epi16::<2>(t)));
            let letter = bits(letter);
            Words { alnum: letter | digit, lower: letter & lower, digit }
        }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
    #[inline(always)]
    unsafe fn follow<B: Bits>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
        if B::WORDS > 1 {
            return follow::<B>(rows, sets, lens);
        }
        // SAFETY: the caller promises the CPU features and valid rows.
        unsafe {
            let ones = _mm256_set1_epi64x(-1);
            let mut found = 0;
            for half in [0, 4] {
                let len = _mm256_loadu_si256(lens.as_ptr().add(half).cast());
                let mut rest = _mm256_andnot_si256(_mm256_sllv_epi64(ones, len), ones);
                let mut at = rest;
                for &c in rows {
                    let set = _mm256_loadu_si256(sets.as_ptr().add(c as usize).cast::<u64>().add(half).cast());
                    at = _mm256_and_si256(set, rest);
                    rest = _mm256_andnot_si256(_mm256_xor_si256(at, _mm256_add_epi64(at, ones)), rest);
                }
                let none = _mm256_cmpeq_epi64(at, _mm256_setzero_si256());
                found |= (!_mm256_movemask_pd(_mm256_castsi256_pd(none)) as u32 & 15) << half;
            }
            found
        }
    }
}

// SAFETY (all of them): the caller promises the CPU features, and valid
// pointers where there are any.
impl Lanes for Avx2 {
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
            // SAFETY: as above.
            unsafe {
                let row = |l: usize| _mm_loadu_si128(p.add(part * 16 + from[l]).cast());
                let mut a: [__m256i; 16] =
                    std::array::from_fn(|l| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(l)), row(l + 16)));
                // Interleaving the halves four times transposes 16 by 16.
                for _ in 0..4 {
                    a = std::array::from_fn(|k| match k % 2 {
                        0 => _mm256_unpacklo_epi8(a[k / 2], a[k / 2 + 8]),
                        _ => _mm256_unpackhi_epi8(a[k / 2], a[k / 2 + 8]),
                    });
                }
                for (c, v) in a.into_iter().enumerate() {
                    _mm256_store_si256(out.0.as_mut_ptr().add((part * 16 + c) * 32).cast(), v);
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn events(t: &Tables, text: &[u8], buf: &mut Buffers) -> usize {
        // SAFETY: as above.
        unsafe {
            let low = _mm256_load_si256(t.low.0.as_ptr().cast());
            let high = _mm256_load_si256(t.high.0.as_ptr().cast());
            events_by_bit::<Self>(t, text, buf, |p| {
                !bits([0, 32].map(|o| {
                    let v = _mm256_loadu_si256(p.add(o).cast());
                    let both = _mm256_and_si256(
                        _mm256_shuffle_epi8(low, v),
                        _mm256_shuffle_epi8(high, Self::high_nibble(v)),
                    );
                    _mm256_cmpeq_epi8(both, _mm256_setzero_si256())
                }))
            })
        }
    }
}

/// What every x86-64 CPU has.
#[derive(Clone, Copy)]
pub struct Sse2;

impl Simd for Sse2 {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises 64 readable bytes at `p` and room at
        // `out`; a `Splat` is an aligned vector.
        unsafe {
            let t = [0, 16, 32, 48].map(|o| _mm_loadu_si128(p.add(o).cast()));
            let folded = t.map(|t| _mm_or_si128(t, _mm_set1_epi8(0x20)));
            for (c, char) in chars.iter().enumerate() {
                let t = if c < letters { folded } else { t };
                let char = _mm_load_si128(char.0.as_ptr().cast());
                let mut set = 0;
                for (k, t) in t.into_iter().enumerate() {
                    set |= (_mm_movemask_epi8(_mm_cmpeq_epi8(t, char)) as u64) << (k * 16);
                }
                *out.add(c * stride) = set;
            }
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        // SAFETY: the same contract.
        unsafe { crate::simd::Portable::levels(p, plan, first) }
    }
    #[inline(always)]
    unsafe fn words(p: *const u8) -> Words {
        // SAFETY: the same contract.
        unsafe { crate::simd::Portable::words(p) }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(p.cast()) }
    }
}
