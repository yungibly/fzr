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
        unsafe { load_4(p, 16 * stride) }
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

/// 16 bytes from each of 4 places, `stride` apart.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_4(p: *const u8, stride: usize) -> __m512i {
    let v: __m512i;
    // Not intrinsics, as the compiler turns those into insertions of
    // registers, which only one of the CPU's units can do.
    // SAFETY: reads only what the caller vouches for.
    unsafe {
        std::arch::asm!(
            "vbroadcasti32x4 {v}, [{p}]",
            "vinserti32x4 {v}, {v}, [{p} + {s}], 1",
            "vinserti32x4 {v}, {v}, [{p} + 2 * {s}], 2",
            "vinserti32x4 {v}, {v}, [{q} + 2 * {s}], 3",
            v = out(zmm_reg) v,
            p = in(reg) p,
            q = in(reg) p.wrapping_add(stride),
            s = in(reg) stride,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    v
}

/// Reduces each character to one byte: a code for each of the pattern's
/// characters in the upper half, whether it is an uppercase letter in bit 3,
/// and the class of the character before it.
#[derive(Clone, Copy)]
pub struct Codes {
    /// By character: its code, the upper bit, and its own class.
    table: [__m512i; 2],
    /// The codes are from 8 on, so that all have the highest bit.
    high: bool,
    /// The bonus by all bits that matter. In patterns of only letters the
    /// lower 4 do, otherwise, if all codes are high, the lower 7.
    bonus: [__m512i; 4],
    letters: bool,
    /// By code and upper bit, for the class that is assumed before an item.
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
                return _mm512_shuffle_epi8(b0, _mm512_and_si512(cur, _mm512_set1_epi8(15)));
            }
            let low = _mm512_permutex2var_epi8(b0, cur, b1);
            if self.high {
                return low;
            }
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

/// 0, 1, 2 and so on, less `N`.
const fn count_from<const N: u8>() -> [u8; 64] {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (i as u8).wrapping_sub(N);
        i += 1;
    }
    t
}
static COUNT: [u8; 64] = count_from::<0>();
static ONE_LESS: [u8; 64] = count_from::<1>();

impl Codes {
    /// None if the pattern has too many different characters.
    ///
    /// # Safety
    /// The CPU must have AVX-512 F and BW.
    #[inline(always)]
    pub unsafe fn new(p: &Plan) -> Option<Codes> {
        let count = p.distinct.len();
        if count > 15 {
            return None;
        }
        let high = count <= 8;
        let first = if high { 8 } else { 1 };
        let mut codes = [0; 256];
        for (i, &c) in (first..).zip(&p.distinct) {
            codes[c as usize] = i << 4;
            if !p.case_sensitive {
                codes[c.to_ascii_uppercase() as usize] = i << 4;
            }
        }
        let table: [u8; 128] = std::array::from_fn(|b| {
            let class = p.tables.class[b];
            let upper = codes[b] != 0 && class == UPPER;
            codes[b] | class | if upper { UPPER_BIT } else { 0 }
        });
        let bonus_of = |i: u8, prev: u8| {
            let c = p.distinct.get((i >> 4).wrapping_sub(first) as usize);
            if c.is_none() || prev as usize >= p.tables.bonus.len() {
                return 0;
            }
            let class = match p.tables.class[*c.unwrap() as usize] {
                LOWER | UPPER if i & UPPER_BIT == 0 => LOWER,
                LOWER | UPPER => UPPER,
                other => other,
            };
            p.tables.bonus[prev as usize][class as usize] as u8
        };
        let letters = p.distinct.iter().all(|c| c.is_ascii_alphabetic());
        let bonus: [u8; 256] = std::array::from_fn(|i| {
            let i = match (letters, high) {
                (true, _) => first << 4 | i as u8 & 15,
                (_, true) => i as u8 | 0x80,
                _ => i as u8,
            };
            bonus_of(i, i & 7)
        });
        let at_start: [u8; 64] = std::array::from_fn(|i| bonus_of((i as u8) << 3, p.tables.initial));
        Some(Codes {
            // SAFETY: both types have the same size, and any value is valid.
            table: unsafe { std::mem::transmute::<[u8; 128], [__m512i; 2]>(table) },
            high,
            // SAFETY: as above.
            bonus: unsafe { std::mem::transmute::<[u8; 256], [__m512i; 4]>(bonus) },
            letters,
            // SAFETY: as above.
            bonus_at_start: unsafe { std::mem::transmute::<[u8; 64], __m512i>(at_start) },
            rows: std::array::from_fn(|i| p.pattern.get(i).map_or(PAST_END, |&c| codes[c as usize])),
        })
    }

    /// The table entry of each character.
    #[inline(always)]
    unsafe fn look_up(&self, text: *const u8) -> __m512i {
        unsafe {
            let v = _mm512_loadu_si512(text.cast());
            _mm512_permutex2var_epi8(self.table[0], v, self.table[1])
        }
    }

    /// Which characters occur in the pattern, given their table entries.
    #[inline(always)]
    unsafe fn hits(&self, c: __m512i) -> __mmask64 {
        unsafe {
            if self.high {
                _mm512_movepi8_mask(c)
            } else {
                _mm512_test_epi8_mask(c, _mm512_set1_epi8(-16))
            }
        }
    }

    /// Puts the characters set in `hits` into `s` at `n` and returns how many.
    /// `c` has the table entries of all, `prev` those of the ones before, and
    /// `pos` their positions, the first a multiple of 64.
    #[inline(always)]
    unsafe fn append(
        &self,
        c: __m512i,
        prev: __m512i,
        hits: __mmask64,
        pos: __m512i,
        s: &mut Stream,
        n: usize,
    ) -> usize {
        unsafe {
            // c & !7 | prev & 7
            let c = _mm512_ternarylogic_epi64::<0xD8>(c, prev, _mm512_set1_epi8(7));
            // Moving the bytes of `c` like this is faster than compressing
            // them too. The permutation ignores the upper bits of `pos`.
            let pos = _mm512_maskz_compress_epi8(hits, pos);
            let cur = _mm512_permutexvar_epi8(pos, c);
            let (to_cur, to_pos) = (s.cur.as_mut_ptr().add(n), s.pos.as_mut_ptr().add(n));
            let count = hits.count_ones() as usize;
            // Half a vector is mostly enough and seldom crosses a cache line.
            _mm256_storeu_si256(to_cur.cast(), _mm512_castsi512_si256(cur));
            _mm256_storeu_si256(to_pos.cast(), _mm512_castsi512_si256(pos));
            if count > 32 {
                _mm512_storeu_si512(to_cur.cast(), cur);
                _mm512_storeu_si512(to_pos.cast(), pos);
            }
            count
        }
    }
}

impl Front for Codes {
    #[inline(always)]
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
        unsafe {
            // Two passes, as the second can then load each character's
            // predecessor from one byte before it.
            let entries = s.entries.as_mut_ptr().cast::<u8>();
            for b in 0..count {
                let p = text.add(from + 64 * b);
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD).cast());
                _mm512_storeu_si512(entries.add(64 + 64 * b).cast(), self.look_up(p));
            }
            let mut n = 0;
            let mut pos = _mm512_loadu_si512(COUNT.as_ptr().cast());
            for b in 0..count {
                let c = _mm512_loadu_si512(entries.add(64 + 64 * b).cast());
                let prev = _mm512_loadu_si512(entries.add(63 + 64 * b).cast());
                let hits = self.hits(c);
                s.blocks.as_mut_ptr().add(b).write(Block { hits, rank: n as u64 });
                n += self.append(c, prev, hits, pos, s, n);
                pos = _mm512_add_epi8(pos, _mm512_set1_epi8(64));
            }
            s.blocks.as_mut_ptr().add(count).write(Block { hits: 0, rank: n as u64 });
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
            let one_less = _mm512_loadu_si512(ONE_LESS.as_ptr().cast());
            let mut added = 0;
            let mut pos = _mm512_loadu_si512(COUNT.as_ptr().cast());
            let mut last = pos;
            let mut done = 0;
            while done < len || done < 64 * blocks {
                let c = self.look_up(text.add(from + done));
                // Byte 63 of the block before moves to the front.
                let past = _mm512_mask_blend_epi8(1 << 63, c, last);
                let prev = _mm512_permutexvar_epi8(one_less, past);
                last = c;
                let hits = self.hits(c) & mask(len.saturating_sub(done));
                added += self.append(c, prev, hits, pos, s, n + added);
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
