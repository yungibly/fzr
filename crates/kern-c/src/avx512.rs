//! AVX-512 with the byte permutations of VBMI and VBMI2 (Ice Lake, Zen 4).
use crate::front::{Front, Stream};
use crate::lanes::{Decode, Lanes};
use crate::plan::Plan;
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
pub struct L64;

impl Lanes for L64 {
    type V = __m512i;
    type M = __mmask64;
    const N: usize = 64;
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
    unsafe fn lookup(table: __m512i, i: __m512i) -> __m512i {
        unsafe { _mm512_shuffle_epi8(table, i) }
    }
    #[inline(always)]
    unsafe fn none() -> __mmask64 {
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
    unsafe fn ge(a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_cmpge_epu8_mask(a, b) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpge_epu8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn and(a: __mmask64, b: __mmask64) -> __mmask64 {
        unsafe { _kand_mask64(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: __mmask64, b: __mmask64) -> __mmask64 {
        unsafe { _kor_mask64(a, b) }
    }
    #[inline(always)]
    unsafe fn and_not(a: __mmask64, b: __mmask64) -> __mmask64 {
        unsafe { _kandn_mask64(b, a) }
    }
    #[inline(always)]
    unsafe fn keep(m: __mmask64, a: __m512i) -> __m512i {
        unsafe { _mm512_maskz_mov_epi8(m, a) }
    }
    #[inline(always)]
    unsafe fn select(m: __mmask64, a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_mask_blend_epi8(m, b, a) }
    }
    #[inline(always)]
    unsafe fn sub_or(m: __mmask64, a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        unsafe { _mm512_mask_sub_epi8(c, m, a, b) }
    }
    #[inline(always)]
    unsafe fn max_or(m: __mmask64, a: __m512i, b: __m512i, c: __m512i) -> __m512i {
        unsafe { _mm512_mask_max_epu8(c, m, a, b) }
    }
    #[inline(always)]
    unsafe fn bits(m: __mmask64) -> u64 {
        m
    }
    #[inline(always)]
    unsafe fn zip(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
        unsafe { (_mm512_unpacklo_epi8(a, b), _mm512_unpackhi_epi8(a, b)) }
    }
}

/// One byte per character: its code in the upper half, whether it is an
/// uppercase letter in bit 3, and the class of the character before it.
#[derive(Clone, Copy)]
pub struct Codes {
    code: [__m512i; 2],
    class: [__m512i; 2],
    bonus: [__m512i; 4],
    initial: u8,
    rows: [u8; crate::lanes::MAX_ROWS],
}

const UPPER_BIT: u8 = 8;

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
pub fn tables(p: &Plan) -> Codes {
    use fzr_core::kernel::*;
    let code: [u8; 128] = std::array::from_fn(|b| {
        let upper = p.tables.class[b] == UPPER;
        if p.code[b] == 0 { 0 } else { p.code[b] << 4 | if upper { UPPER_BIT } else { 0 } }
    });
    let class: [u8; 128] = std::array::from_fn(|b| p.tables.class[b]);
    let bonus: [u8; 256] = std::array::from_fn(|i| {
        let (code, prev) = (i >> 4, i & 7);
        if code == 0 || code > p.distinct.len() || prev == 7 {
            return 0;
        }
        let upper = i as u8 & UPPER_BIT != 0;
        let class = if upper { UPPER } else { p.tables.class[p.distinct[code - 1] as usize] };
        p.tables.bonus[prev][class as usize] as u8
    });
    let half = |t: &[u8], i: usize| {
        let t: &[u8; 64] = t[64 * i..][..64].try_into().unwrap();
        // SAFETY: 64 bytes are readable.
        unsafe { _mm512_loadu_si512(t.as_ptr().cast()) }
    };
    Codes {
        code: [half(&code, 0), half(&code, 1)],
        class: [half(&class, 0), half(&class, 1)],
        bonus: std::array::from_fn(|i| half(&bonus, i)),
        initial: p.tables.initial,
        rows: std::array::from_fn(|i| p.pattern.get(i).map_or(0, |&c| p.code[c as usize] << 4)),
    }
}

impl Decode<L64> for Codes {
    const PREV: bool = false;
    #[inline(always)]
    fn code(&self, row: usize) -> u8 {
        self.rows[row]
    }
    #[inline(always)]
    unsafe fn decode(&self, cur: __m512i, _: __m512i) -> (__m512i, __m512i) {
        unsafe {
            let [b0, b1, b2, b3] = self.bonus;
            let low = _mm512_permutex2var_epi8(b0, cur, b1);
            let high = _mm512_permutex2var_epi8(b2, cur, b3);
            let bonus = _mm512_mask_blend_epi8(_mm512_movepi8_mask(cur), low, high);
            (_mm512_and_si512(cur, _mm512_set1_epi8(-16)), bonus)
        }
    }
    #[inline(always)]
    unsafe fn at_start(&self, m: u64, cur: __m512i, prev: __m512i) -> (__m512i, __m512i) {
        unsafe {
            let first = _mm512_or_si512(
                _mm512_and_si512(cur, _mm512_set1_epi8(-8)),
                _mm512_set1_epi8(self.initial as i8),
            );
            (_mm512_mask_blend_epi8(m, cur, first), prev)
        }
    }
}

static COUNT: [u8; 64] = {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = i as u8;
        i += 1;
    }
    t
};

impl Front for Codes {
    #[inline(always)]
    unsafe fn block(
        &self,
        text: *const u8,
        at: usize,
        mask: u64,
        s: &mut Stream,
        n: usize,
    ) -> u64 {
        unsafe {
            let v = _mm512_loadu_si512(text.add(at).cast());
            // Bytes before the text are masked out, so they are not read.
            let p = _mm512_maskz_loadu_epi8(
                if at == 0 { !1 } else { !0 },
                text.wrapping_add(at).wrapping_sub(1).cast(),
            );
            let c = _mm512_permutex2var_epi8(self.code[0], v, self.code[1]);
            let class = _mm512_permutex2var_epi8(self.class[0], p, self.class[1]);
            let hits = _mm512_mask_test_epi8_mask(mask, c, _mm512_set1_epi8(-16));
            let pos = _mm512_add_epi8(
                _mm512_loadu_si512(COUNT.as_ptr().cast()),
                _mm512_set1_epi8(at as i8),
            );
            let c = _mm512_or_si512(c, class);
            let (cur, at) = (s.cur.as_mut_ptr().add(n), s.pos.as_mut_ptr().add(n));
            _mm512_storeu_si512(cur.cast(), _mm512_maskz_compress_epi8(hits, c));
            _mm512_storeu_si512(at.cast(), _mm512_maskz_compress_epi8(hits, pos));
            hits
        }
    }
}

/// The items of a group of 64 whose signature has all of `sig`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
pub fn with_signature(sigs: &[u64], sig: u64) -> u64 {
    let want = _mm512_set1_epi64(sig as i64);
    let mut all = 0;
    for (i, s) in sigs.chunks(8).enumerate() {
        let k = (0xFFu32 >> (8 - s.len())) as u8;
        // SAFETY: reads only the `s.len()` elements whose mask bit is set.
        let s = unsafe { _mm512_maskz_loadu_epi64(k, s.as_ptr().cast()) };
        let missing = _mm512_andnot_si512(s, want);
        all |= (_mm512_testn_epi64_mask(missing, missing) as u64) << (8 * i);
    }
    all
}
