//! AVX-512 with the byte permutations of VBMI and VBMI2 (Ice Lake, Zen 4).
use crate::front::{AHEAD, Front, Group, List, ROOM, Stream, list_one_by_one, mask};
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
    #[inline(always)]
    unsafe fn list(&self, g: &Group, s: &Stream, list: &mut List) -> u64 {
        if g.gap > 1 {
            // SAFETY: passed on.
            return unsafe { list_one_by_one(g, s, list) };
        }
        let mut wide = 0;
        unsafe {
            let first = s.rank(g.items[0].off as usize - g.from).0;
            let mut next = _mm512_set1_epi64(first as i64);
            let even = _mm512_loadu_si512(EVEN.as_ptr().cast());
            let count = _mm512_cvtepu8_epi32(_mm_loadu_si128(COUNT.as_ptr().cast()));
            for i in (0..g.items.len()).step_by(16) {
                let a = locate(g, s, i, &mut next);
                let b = locate(g, s, i + 8, &mut next);
                let [off, cols, start] = [
                    _mm512_permutex2var_epi32(a[0], even, b[0]),
                    _mm512_permutex2var_epi32(a[1], even, b[1]),
                    _mm512_permutex2var_epi32(a[2], even, b[2]),
                ];
                let wanted = (g.bits >> i) as u16;
                let wanted = _mm512_mask_cmpge_epu32_mask(wanted, cols, set(g.rows));
                let fits = _mm512_mask_cmple_epu32_mask(wanted, cols, set(MAX_COLS));
                wide |= ((wanted & !fits) as u64) << i;
                // As `lanes::shape`.
                let shape = _mm512_or_si512(cols, _mm512_slli_epi32::<8>(off));
                let id = _mm512_add_epi32(set(g.base + i), count);
                let [ids, shapes, starts] = [&mut list.ids, &mut list.shapes, &mut list.starts]
                    .map(|to| to.as_mut_ptr().add(list.len).cast());
                _mm512_storeu_si512(ids, _mm512_maskz_compress_epi32(fits, id));
                _mm512_storeu_si512(shapes, _mm512_maskz_compress_epi32(fits, shape));
                _mm512_storeu_si512(starts, _mm512_maskz_compress_epi32(fits, start));
                list.len += fits.count_ones() as usize;
            }
        }
        wide
    }
}

/// For the 8 items from `i` on in a group: where they start in its text, how
/// many characters they have in the stream, and where these start. `next` is
/// where those of an item that follows start, in its highest lane.
#[inline(always)]
unsafe fn locate(g: &Group, s: &Stream, i: usize, next: &mut __m512i) -> [__m512i; 3] {
    let n = g.items.len().saturating_sub(i).min(8);
    unsafe {
        if n == 0 {
            return [_mm512_setzero_si512(); 3];
        }
        let some = (0xFFu32 >> (8 - n)) as u8;
        let low = _mm512_set1_epi64(0xFFFF_FFFF);
        // `len` above `off`
        let item = _mm512_maskz_loadu_epi64(some, g.items.as_ptr().add(i).cast());
        let off = _mm512_sub_epi64(_mm512_and_si512(item, low), _mm512_set1_epi64(g.from as i64));
        let end = _mm512_add_epi64(off, _mm512_srli_epi64::<32>(item));
        let block = _mm512_srli_epi64::<6>(end);
        let block_of = |i: usize| {
            let item = g.items.get_unchecked(i);
            ((item.off + item.len) as usize - g.from) / 64
        };
        let (first, last) = (block_of(i), block_of(i + n - 1));
        let (hits, rank) = (s.hits.as_ptr(), s.ranks.as_ptr());
        let (hits, rank) = if last - first < 16 {
            let i = _mm512_sub_epi64(block, _mm512_set1_epi64(first as i64));
            let (hits, rank) = (hits.add(first).cast::<__m512i>(), rank.add(first));
            let (a, b) = (hits.read_unaligned(), hits.add(1).read_unaligned());
            (
                _mm512_permutex2var_epi64(a, i, b),
                _mm512_permutexvar_epi32(i, _mm512_loadu_si512(rank.cast())),
            )
        } else {
            let zero = _mm512_setzero_si512();
            (
                _mm512_mask_i64gather_epi64::<8>(zero, some, block, hits.cast()),
                _mm512_mask_i64gather_epi64::<4>(zero, some, block, rank.cast()),
            )
        };
        let bit = _mm512_and_si512(end, _mm512_set1_epi64(63));
        // A shift by 64 leaves nothing.
        let before = _mm512_sllv_epi64(hits, _mm512_sub_epi64(_mm512_set1_epi64(64), bit));
        let end = _mm512_add_epi64(_mm512_and_si512(rank, low), _mm512_popcnt_epi64(before));
        // If the byte in between is in the stream, it is skipped.
        let gap = _mm512_and_si512(_mm512_srlv_epi64(hits, bit), _mm512_set1_epi64(g.gap as i64));
        let after = _mm512_add_epi64(end, gap);
        let start = _mm512_alignr_epi64::<7>(after, *next);
        *next = after;
        [off, _mm512_sub_epi64(end, start), start]
    }
}
#[inline(always)]
unsafe fn set(x: usize) -> __m512i {
    unsafe { _mm512_set1_epi32(x as i32) }
}

static EVEN: [i32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];

/// See `Engine::hits_of`.
///
/// # Safety
/// As there.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
#[inline]
pub unsafe fn hits_of(scores: &[u8; 64], ids: &[u32; 64], n: usize, to: *mut Hit) -> usize {
    let mut len = 0;
    for i in (0..n.min(64)).step_by(8) {
        // SAFETY: the arrays have 64 elements, and there is room for 8 hits
        // more than have been seen.
        unsafe {
            let score = _mm512_cvtepu8_epi64(_mm_loadl_epi64(scores.as_ptr().add(i).cast()));
            let id = _mm512_cvtepu32_epi64(_mm256_loadu_si256(ids.as_ptr().add(i).cast()));
            len += put_hits(score, id, to.add(len));
        }
    }
    len
}
/// Writes those of 8 hits whose score is not 0 and returns how many.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn put_hits(score: __m512i, id: __m512i, to: *mut Hit) -> usize {
    const { assert!(size_of::<Hit>() == 8 && ROOM >= 8) };
    let id = _mm512_sll_epi64(id, _mm_cvtsi32_si128(8 * offset_of!(Hit, item) as i32));
    let shifted = _mm512_sll_epi64(score, _mm_cvtsi32_si128(8 * offset_of!(Hit, score) as i32));
    let some = _mm512_test_epi64_mask(score, score);
    let hits = _mm512_maskz_compress_epi64(some, _mm512_or_si512(id, shifted));
    // SAFETY: the caller vouches for room for 8.
    unsafe { _mm512_storeu_si512(to.cast(), hits) };
    some.count_ones() as usize
}

/// See `Engine::hits`.
///
/// # Safety
/// As there.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2")]
#[inline]
pub unsafe fn hits(scores: &[u16], base: usize, to: *mut Hit) -> usize {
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
            let id = _mm512_cvtepu8_epi64(_mm_loadl_epi64(COUNT.as_ptr().cast()));
            let id = _mm512_add_epi64(id, _mm512_set1_epi64((base + 8 * i) as i64));
            n += put_hits(_mm512_cvtepu16_epi64(s), id, to.add(n));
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
