//! AVX-512 with the byte permutations of VBMI and VBMI2 (Ice Lake, Zen 4).
use crate::front::{AHEAD, BATCH_OF, Front, Group, List, ROOM, Stream, mask};
use crate::lanes::{Decode, Lanes, MAX_COLS, MAX_ROWS};
use crate::plan::Plan;
use fzr_core::kernel::{Hit, LOWER, UPPER};
use std::arch::x86_64::*;
use std::mem::offset_of;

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
    unsafe fn load_parts<const SCALE: usize>(base: *const u8, at: *const u32) -> __m512i {
        unsafe { load_4::<SCALE>(base, at) }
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
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: __m512i) -> __m512i {
        unsafe {
            if n <= 16 {
                // Has its result two cycles earlier.
                let table = _mm_loadu_si128(table.as_ptr().cast());
                return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(table), i);
            }
            _mm512_permutexvar_epi8(i, Self::load(table.as_ptr()))
        }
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
    unsafe fn count(a: __m512i, x: __m512i, y: __m512i) -> __m512i {
        // Going through a mask register would take longer.
        unsafe {
            let other = _mm512_xor_si512(x, y);
            _mm512_add_epi8(a, _mm512_subs_epu8(_mm512_set1_epi8(1), other))
        }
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

/// See `Lanes::load_parts`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_4<const SCALE: usize>(base: *const u8, at: *const u32) -> __m512i {
    let v: __m512i;
    // Not intrinsics, as the compiler turns those into insertions of
    // registers, which only one of the CPU's units can do.
    // SAFETY: reads only what the caller vouches for.
    unsafe {
        let at = |i: usize| SCALE * *at.add(16 * i) as usize;
        std::arch::asm!(
            "vbroadcasti32x4 {v}, [{p} + {a}]",
            "vinserti32x4 {v}, {v}, [{p} + {b}], 1",
            "vinserti32x4 {v}, {v}, [{p} + {c}], 2",
            "vinserti32x4 {v}, {v}, [{p} + {d}], 3",
            v = out(zmm_reg) v,
            p = in(reg) base,
            a = in(reg) at(0),
            b = in(reg) at(1),
            c = in(reg) at(2),
            d = in(reg) at(3),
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
    /// The number of each lane, less 1.
    one_less: __m512i,
    /// Selects the last lane.
    last: __m512i,
}

const UPPER_BIT: u8 = 8;
/// In no code.
const PAST_END: u8 = 1;

impl Decode<L64> for Codes {
    const PAIRS: bool = false;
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
            // SAFETY: as above.
            one_less: unsafe {
                let t: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_sub(1));
                std::mem::transmute::<[u8; 64], __m512i>(t)
            },
            // SAFETY: as above.
            last: unsafe {
                let t: [u8; 64] = std::array::from_fn(|i| if i == 63 { 255 } else { 0 });
                std::mem::transmute::<[u8; 64], __m512i>(t)
            },
        })
    }

    /// Puts the characters at `text` that occur in the pattern and are
    /// selected by `mask` into `s` at `n`; returns which they are. `last` holds
    /// the table entries of the block before, and then of this one. `pos` has
    /// the characters' positions; the first is a multiple of 64.
    #[inline(always)]
    unsafe fn append(
        &self,
        text: *const u8,
        last: &mut __m512i,
        pos: __m512i,
        mask: u64,
        s: &mut Stream,
        n: usize,
    ) -> u64 {
        unsafe {
            let v = _mm512_loadu_si512(text.cast());
            let c = _mm512_permutex2var_epi8(self.table[0], v, self.table[1]);
            let hits = if self.high {
                _mm512_movepi8_mask(c)
            } else {
                _mm512_test_epi8_mask(c, _mm512_set1_epi8(-16))
            };
            let hits = hits & mask;
            // The entries of the characters before: all move up by one, with
            // the last of the block before in place of the last of this one.
            let past = _mm512_ternarylogic_epi64::<0xCA>(self.last, *last, c);
            let prev = _mm512_permutexvar_epi8(self.one_less, past);
            *last = c;
            // c & !7 | prev & 7
            let c = _mm512_ternarylogic_epi64::<0xD8>(c, prev, _mm512_set1_epi8(7));
            // Moving the bytes of `c` like this is faster than compressing
            // them too. The permutation ignores the upper bits of `pos`.
            let pos = _mm512_maskz_compress_epi8(hits, pos);
            let cur = _mm512_permutexvar_epi8(pos, c);
            let (to_cur, to_pos) = (s.cur.as_mut_ptr().add(n), s.pos.as_mut_ptr().add(n));
            // Half a vector is mostly enough and seldom crosses a cache line.
            _mm256_storeu_si256(to_cur.cast(), _mm512_castsi512_si256(cur));
            _mm256_storeu_si256(to_pos.cast(), _mm512_castsi512_si256(pos));
            if hits.count_ones() > 32 {
                _mm512_storeu_si512(to_cur.cast(), cur);
                _mm512_storeu_si512(to_pos.cast(), pos);
            }
            hits
        }
    }
}

impl Front for Codes {
    #[inline(always)]
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
        unsafe {
            let mut n = s.len;
            let mut last = _mm512_setzero_si512();
            let mut pos = _mm512_loadu_si512(COUNT.as_ptr().cast());
            for b in 0..count {
                let p = text.add(from + 64 * b);
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD).cast());
                let hits = self.append(p, &mut last, pos, !0, s, n);
                s.hits.as_mut_ptr().add(b).write(hits);
                s.ranks.as_mut_ptr().add(b).write(n as u32);
                n += hits.count_ones() as usize;
                pos = _mm512_add_epi8(pos, _mm512_set1_epi8(64));
            }
            s.hits.as_mut_ptr().add(count).write(0);
            s.ranks.as_mut_ptr().add(count).write(n as u32);
            s.len = n;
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
    ) {
        unsafe {
            let mut last = _mm512_setzero_si512();
            let mut pos = _mm512_loadu_si512(COUNT.as_ptr().cast());
            let mut done = 0;
            while done < len || done < 64 * blocks {
                let mask = mask(len.saturating_sub(done));
                let hits = self.append(text.add(from + done), &mut last, pos, mask, s, s.len);
                s.len += hits.count_ones() as usize;
                pos = _mm512_add_epi8(pos, _mm512_set1_epi8(64));
                done += 64;
            }
        }
    }
    /// Does in vectors what `Scratch::dense` does item by item, except for the
    /// steps that would need loads from many addresses.
    #[inline(always)]
    unsafe fn list(&self, g: &Group, s: &Stream, list: &mut List) -> Option<usize> {
        if g.layout.gap > 1 {
            return None;
        }
        let count = g.items.len();
        assert!(count <= 64);
        unsafe {
            // Where each item starts, and the block and bit it ends at.
            let (mut offs, mut words, mut bits) = ([0u32; 64], [0u32; 64], [0u32; 64]);
            for i in (0..count).step_by(16) {
                let some = mask(count - i) as u32;
                let p = g.items.as_ptr().add(i).cast::<i64>();
                let a = _mm512_maskz_loadu_epi64(some as u8, p);
                let b = _mm512_maskz_loadu_epi64((some >> 8) as u8, p.wrapping_add(8));
                let even = _mm512_loadu_si512(EVEN.as_ptr().cast());
                let off = _mm512_permutex2var_epi32(a, even, b);
                let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
                let len = _mm512_permutex2var_epi32(a, odd, b);
                let off = _mm512_sub_epi32(off, set(g.from));
                let end = _mm512_add_epi32(off, len);
                _mm512_storeu_si512(offs.as_mut_ptr().add(i).cast(), off);
                let word = _mm512_srli_epi32::<6>(end);
                _mm512_storeu_si512(words.as_mut_ptr().add(i).cast(), word);
                let bit = _mm512_and_si512(end, _mm512_set1_epi32(63));
                _mm512_storeu_si512(bits.as_mut_ptr().add(i).cast(), bit);
            }

            // How much of the stream comes before each of these ends.
            let mut ends = [0u32; 65];
            let rank = |word: usize, bit: u32| {
                // Volatile, or the compiler would vectorize this too.
                let hits = s.hits.as_ptr().add(word).read_volatile();
                let before = hits & !(!0 << bit);
                (*s.ranks.as_ptr().add(word) + before.count_ones(), hits)
            };
            ends[0] = rank(offs[0] as usize / 64, offs[0] % 64).0;
            if g.layout.gap == 0 {
                for i in 0..count {
                    ends[i + 1] = rank(words[i] as usize, bits[i]).0;
                }
            } else {
                let mut between = 0;
                for i in 0..count {
                    let hits;
                    (ends[i + 1], hits) = rank(words[i] as usize, bits[i]);
                    between |= hits >> bits[i];
                }
                if between & 1 == 1 {
                    return None;
                }
            }

            let mut n = 0;
            list.wide = 0;
            for i in (0..count).step_by(16) {
                let start = _mm512_loadu_si512(ends.as_ptr().add(i).cast());
                let end = _mm512_loadu_si512(ends.as_ptr().add(i + 1).cast());
                let cols = _mm512_sub_epi32(end, start);
                let wanted = (g.bits >> i) as u16;
                let wanted = _mm512_mask_cmpge_epu32_mask(wanted, cols, set(g.rows));
                let fits = _mm512_mask_cmple_epu32_mask(wanted, cols, set(MAX_COLS));
                list.wide |= ((wanted & !fits) as u64) << i;
                // Widths are multiples of 4.
                let fours = _mm512_srli_epi32::<2>(_mm512_sub_epi32(cols, set(1)));
                let batch = _mm512_loadu_si512(BATCH_OF_FOURS.as_ptr().cast());
                let batch = _mm512_slli_epi32::<16>(_mm512_permutexvar_epi16(fours, batch));
                let off = _mm512_loadu_si512(offs.as_ptr().add(i).cast());
                let off = _mm512_and_si512(_mm512_slli_epi32::<8>(off), set(0xFF00));
                let shape = _mm512_or_si512(_mm512_or_si512(cols, off), batch);
                let id = _mm512_add_epi32(
                    set(g.base + i),
                    _mm512_cvtepu8_epi32(_mm_loadu_si128(COUNT.as_ptr().cast())),
                );
                let [ids, shapes, starts] = [&mut list.ids, &mut list.shapes, &mut list.starts]
                    .map(|to| to.as_mut_ptr().add(n).cast());
                _mm512_storeu_si512(ids, _mm512_maskz_compress_epi32(fits, id));
                _mm512_storeu_si512(shapes, _mm512_maskz_compress_epi32(fits, shape));
                _mm512_storeu_si512(starts, _mm512_maskz_compress_epi32(fits, start));
                n += fits.count_ones() as usize;
            }
            Some(n)
        }
    }
}

#[inline(always)]
unsafe fn set(x: usize) -> __m512i {
    unsafe { _mm512_set1_epi32(x as i32) }
}

static EVEN: [i32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
/// `BATCH_OF` for `4 * i + 1` to `4 * i + 4` columns.
static BATCH_OF_FOURS: [u16; 32] = {
    let mut t = [0; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = BATCH_OF[4 * i + 4] as u16;
        assert!(BATCH_OF[4 * i + 1] == BATCH_OF[4 * i + 4]);
        i += 1;
    }
    t
};

/// See `Engine::hits`.
///
/// # Safety
/// As there.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
#[inline]
pub unsafe fn hits(scores: &[u16], base: usize, to: *mut Hit) -> usize {
    const { assert!(size_of::<Hit>() == 8 && ROOM >= 8) };
    let item_at = _mm_cvtsi32_si128(8 * offset_of!(Hit, item) as i32);
    let score_at = _mm_cvtsi32_si128(8 * offset_of!(Hit, score) as i32);
    let mut n = 0;
    for (i, s) in scores.chunks(8).enumerate() {
        let k = (0xFFu32 >> (8 - s.len())) as u8;
        // SAFETY: reads only the `s.len()` elements whose mask bit is set, and
        // writes 8 hits at most `8 * i` behind `to`.
        unsafe {
            // Masked loads of 16-bit elements need another extension.
            let s = if k == 0xFF {
                _mm_loadu_si128(s.as_ptr().cast())
            } else {
                let mut t = [0u16; 8];
                t[..s.len()].copy_from_slice(s);
                _mm_loadu_si128(t.as_ptr().cast())
            };
            let score = _mm512_cvtepu16_epi64(s);
            let item = _mm512_cvtepu8_epi64(_mm_loadl_epi64(COUNT.as_ptr().cast()));
            let item = _mm512_add_epi64(item, _mm512_set1_epi64((base + 8 * i) as i64));
            let hit = _mm512_or_si512(
                _mm512_sll_epi64(item, item_at),
                _mm512_sll_epi64(score, score_at),
            );
            let some = _mm512_test_epi64_mask(score, score);
            _mm512_storeu_si512(to.add(n).cast(), _mm512_maskz_compress_epi64(some, hit));
            n += some.count_ones() as usize;
        }
    }
    n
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
