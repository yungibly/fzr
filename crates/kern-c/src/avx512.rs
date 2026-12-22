//! AVX-512 with the byte permutations of VBMI and VBMI2 (Ice Lake, Zen 4).
use crate::front::{AHEAD, Block, Front, Stream, mask};
use crate::lanes::{Decode, Lanes, MAX_ROWS};
use crate::plan::Plan;
use fzr_core::kernel::{LOWER, UPPER};
use std::arch::x86_64::*;

/// 64 lanes, with truth values in mask registers.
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
    unsafe fn load_parts(p: *const u8, stride: usize) -> __m512i {
        unsafe {
            let part = |i: usize| p.add(16 * i * stride).cast::<__m128i>();
            let v = _mm512_castsi128_si512(part(0).read_unaligned());
            let v = _mm512_inserti32x4::<1>(v, part(1).read_unaligned());
            let v = _mm512_inserti32x4::<2>(v, part(2).read_unaligned());
            _mm512_inserti32x4::<3>(v, part(3).read_unaligned())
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
    unsafe fn and_v(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn or_v(a: __m512i, b: __m512i) -> __m512i {
        unsafe { _mm512_or_si512(a, b) }
    }
    #[inline(always)]
    unsafe fn lookup(table: __m512i, i: __m512i) -> __m512i {
        unsafe { _mm512_shuffle_epi8(table, i) }
    }
    #[inline(always)]
    unsafe fn lookup64(table: &[u8; 64], _: usize, i: __m512i) -> __m512i {
        unsafe { _mm512_permutexvar_epi8(i, Self::load(table.as_ptr())) }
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
    unsafe fn ge(a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_cmpge_epu8_mask(a, b) }
    }
    #[inline(always)]
    unsafe fn gt(a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_cmpgt_epu8_mask(a, b) }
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
    unsafe fn eq_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpeq_epi8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpge_epu8_mask(m, a, b) }
    }
    #[inline(always)]
    unsafe fn gt_and(m: __mmask64, a: __m512i, b: __m512i) -> __mmask64 {
        unsafe { _mm512_mask_cmpgt_epu8_mask(m, a, b) }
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
    unsafe fn count(a: __m512i, m: __mmask64) -> __m512i {
        unsafe { _mm512_mask_sub_epi8(a, m, a, _mm512_set1_epi8(-1)) }
    }
    #[inline(always)]
    unsafe fn any(m: __mmask64) -> bool {
        unsafe { _kortestz_mask64_u8(m, m) == 0 }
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

/// Reduces each character to one byte: a code for each of the pattern's
/// characters in the upper half, whether it is an uppercase letter in bit 3,
/// and the class of the character before it.
#[derive(Clone, Copy)]
pub struct Codes {
    /// By character: its code, the upper bit, and its own class.
    table: [__m512i; 2],
    /// By the byte that a character is reduced to. If the pattern has only
    /// letters, the lower half of that suffices.
    bonus: [__m512i; 4],
    letters: bool,
    /// `bonus` with the class that is assumed before an item.
    bonus_at_start: __m512i,
    rows: [u8; MAX_ROWS + 1],
}

const UPPER_BIT: u8 = 8;
/// In no code.
const PAST_END: u8 = 1;

impl Decode<L64> for Codes {
    const PREV: bool = false;
    #[inline(always)]
    fn row(&self, row: usize) -> u8 {
        self.rows[row]
    }
    #[inline(always)]
    unsafe fn code(&self, cur: __m512i) -> __m512i {
        unsafe { _mm512_and_si512(cur, _mm512_set1_epi8(-16)) }
    }
    #[inline(always)]
    unsafe fn bonus(&self, cur: __m512i, _: __m512i) -> __m512i {
        unsafe {
            let [b0, b1, b2, b3] = self.bonus;
            if self.letters {
                // Those for code 1 are at 16.
                let t = _mm512_shuffle_i32x4::<0x55>(b0, b0);
                return _mm512_shuffle_epi8(t, _mm512_and_si512(cur, _mm512_set1_epi8(15)));
            }
            let low = _mm512_permutex2var_epi8(b0, cur, b1);
            let high = _mm512_permutex2var_epi8(b2, cur, b3);
            _mm512_mask_blend_epi8(_mm512_movepi8_mask(cur), low, high)
        }
    }
    #[inline(always)]
    unsafe fn bonus_at_start(&self, cur: __m512i) -> __m512i {
        unsafe {
            let i = _mm512_and_si512(_mm512_srli_epi16::<3>(cur), _mm512_set1_epi8(31));
            _mm512_permutexvar_epi8(i, self.bonus_at_start)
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

impl Codes {
    /// None if the pattern has too many different characters.
    ///
    /// # Safety
    /// The CPU must have AVX-512 F and BW.
    #[inline(always)]
    pub unsafe fn new(p: &Plan) -> Option<Codes> {
        if p.distinct.len() > 15 {
            return None;
        }
        let table: [u8; 128] = std::array::from_fn(|b| {
            let class = p.tables.class[b];
            let code = if class == UPPER { p.code[b] << 4 | UPPER_BIT } else { p.code[b] << 4 };
            if p.code[b] == 0 { class } else { code | class }
        });
        let bonus_of = |i: usize, prev: usize| {
            let code = i >> 4;
            if code == 0 || code > p.distinct.len() || prev >= p.tables.bonus.len() {
                return 0;
            }
            let class = match p.tables.class[p.distinct[code - 1] as usize] {
                LOWER | UPPER if i as u8 & UPPER_BIT == 0 => LOWER,
                LOWER | UPPER => UPPER,
                other => other,
            };
            p.tables.bonus[prev][class as usize] as u8
        };
        let bonus: [u8; 256] = std::array::from_fn(|i| bonus_of(i, i & 7));
        // By code and upper bit alone.
        let at_start: [u8; 64] = std::array::from_fn(|i| bonus_of(i << 3, p.tables.initial as usize));
        let part = |t: &[u8], i: usize| {
            let t: &[u8; 64] = t[64 * i..][..64].try_into().unwrap();
            // SAFETY: 64 bytes are readable.
            unsafe { _mm512_loadu_si512(t.as_ptr().cast()) }
        };
        Some(Codes {
            table: [part(&table, 0), part(&table, 1)],
            bonus: std::array::from_fn(|i| part(&bonus, i)),
            letters: p.distinct.iter().all(|c| c.is_ascii_alphabetic()),
            bonus_at_start: part(&at_start, 0),
            rows: std::array::from_fn(|i| {
                p.pattern.get(i).map_or(PAST_END, |&c| p.code[c as usize] << 4)
            }),
        })
    }
    /// Puts the characters of `v` that occur in the pattern and are selected by
    /// `mask` into `s` at `n`; returns which they are. `last` holds the last
    /// character of the block before, and then of this one, as `reduce` left
    /// it. `pos` is the position of the first.
    #[inline(always)]
    unsafe fn append(
        &self,
        v: __m512i,
        last: &mut __m512i,
        pos: __m512i,
        mask: Option<u64>,
        s: &mut Stream,
        n: usize,
    ) -> u64 {
        unsafe {
            let c = _mm512_permutex2var_epi8(self.table[0], v, self.table[1]);
            let high = _mm512_set1_epi8(-16);
            let hits = match mask {
                Some(m) => _mm512_mask_test_epi8_mask(m, c, high),
                None => _mm512_test_epi8_mask(c, high),
            };
            // Which characters go where; what follows them is junk.
            let from = _mm512_maskz_compress_epi8(hits, _mm512_loadu_si512(COUNT.as_ptr().cast()));
            // Each needs its own code and the class of the one before. That is
            // number 63 for the first, taken from the block before; nothing
            // else is one before that place.
            let shifted = _mm512_mask_blend_epi8(1 << 63, c, *last);
            let before = _mm512_add_epi8(from, _mm512_set1_epi8(-1));
            let before = _mm512_permutexvar_epi8(before, shifted);
            let own = _mm512_permutexvar_epi8(from, c);
            // (own & !7) | (before & 7)
            let cur = _mm512_ternarylogic_epi64::<0xCA>(_mm512_set1_epi8(7), before, own);
            _mm512_storeu_si512(s.cur.as_mut_ptr().add(n).cast(), cur);
            _mm512_storeu_si512(s.pos.as_mut_ptr().add(n).cast(), _mm512_add_epi8(from, pos));
            *last = c;
            hits
        }
    }
}

impl Front for Codes {
    #[inline(always)]
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
        unsafe {
            let mut n = 0;
            let mut pos = _mm512_setzero_si512();
            let mut last = pos;
            for b in 0..count {
                let p = text.add(from + 64 * b);
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD).cast());
                let v = _mm512_loadu_si512(p.cast());
                let hits = self.append(v, &mut last, pos, None, s, n);
                s.blocks.as_mut_ptr().add(b + 1).write(Block { hits, rank: n as u64 });
                n += hits.count_ones() as usize;
                pos = _mm512_add_epi8(pos, _mm512_set1_epi8(64));
            }
        }
    }
    #[inline(always)]
    unsafe fn item(
        &self,
        text: *const u8,
        from: usize,
        len: usize,
        blocks: usize,
        s: &mut Stream,
        n: usize,
    ) -> usize {
        unsafe {
            let mut added = 0;
            let mut pos = _mm512_setzero_si512();
            let mut last = pos;
            let mut done = 0;
            while done < len || done < 64 * blocks {
                let v = _mm512_loadu_si512(text.add(from + done).cast());
                let hits = self.append(v, &mut last, pos, Some(mask(len.saturating_sub(done))), s, n + added);
                added += hits.count_ones() as usize;
                pos = _mm512_add_epi8(pos, _mm512_set1_epi8(64));
                done += 64;
            }
            added
        }
    }
}

/// The items of a group of 64 whose signature has all of `sig`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
#[inline]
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
