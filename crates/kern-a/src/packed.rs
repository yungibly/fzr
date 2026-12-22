//! Patterns of up to four characters, on CPUs that can pack bytes.
//!
//! Most of a text does not occur in such a pattern. All that the recurrence
//! needs to know about the rest is how much of it lies between the characters
//! that do. So a chunk's text streams by once, 64 bytes at a time, and leaves
//! behind only the relevant characters, each with its bonus and position. A
//! column then holds the n-th of these of 64 items, not their n-th character.
use crate::engine::{Line, Narrow, Rows};
use crate::plan::{Fold, Plan};
use crate::simd::*;
use crate::x86::Avx512;
use crate::{Long, Survivors, long_item};
use core::arch::x86_64::*;
use fzr_core::ItemSpan;
use fzr_core::kernel::{Hit, V2_MAX_CELLS};
use std::mem::offset_of;
use std::ops::Range;

/// Longest pattern handled here.
pub const MAX_PATTERN: usize = 4;
/// Most bytes in a chunk handled here, for offsets to fit in 32 bits.
pub const MAX_TEXT: usize = 1 << 24;
const LANES: usize = Avx512::LANES;

/// Tables made from a pattern.
pub struct Recipe {
    /// `low[c % 16] & high[c / 8]` is the bit of the pattern character that c
    /// stands for, one of the upper four, or 0. With up to three distinct
    /// characters, that leaves out bit 7, and the other five bits are the code
    /// of the class of c, as in `Plan::classes`.
    low: [u8; 16],
    high: [u8; 16],
    /// Whether they contain the class.
    merged: bool,
    /// The bits by position in the pattern.
    bits: [u8; MAX_PATTERN],
    /// By class code, `Plan::before << 4 | Plan::after`.
    around: [u8; 16],
    /// Index into `Plan::bonus` for the pattern's first character at the start
    /// of an item.
    first_index: u8,
}

impl Recipe {
    pub fn new(plan: &Plan) -> Option<Recipe> {
        let p = &plan.pattern;
        if p.len() > MAX_PATTERN {
            return None;
        }
        // The text may have the first character in either case.
        let index = |c| plan.before_item.0[0] & plan.around(c).1;
        let first_index = index(p[0]);
        let upper = |c: u8| if plan.fold == Fold::No { c } else { c.to_ascii_uppercase() };
        if plan.bonus[usize::from(first_index)] != plan.bonus[usize::from(index(upper(p[0])))] {
            return None;
        }
        let mut r = Recipe {
            low: [0; 16],
            high: [0; 16],
            merged: true,
            bits: [0; MAX_PATTERN],
            around: std::array::from_fn(|i| plan.before[i] << 4 | plan.after[i]),
            first_index,
        };
        for (i, &c) in p.iter().enumerate() {
            let bit = 16 << p.iter().position(|&p| p == c).unwrap_or(i);
            r.bits[i] = bit;
            r.merged &= bit != 128;
            for c in [c, upper(c)] {
                r.low[usize::from(c % 16)] |= bit;
                r.high[usize::from(c / 8)] |= bit;
            }
        }
        if r.merged {
            for i in 0..16 {
                r.low[i] |= plan.classes.0[i];
                r.high[i] |= plan.classes.1[i];
            }
        }
        Some(r)
    }
}

/// Which bytes of a block of 64 are relevant, and how many before it are.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Mark {
    mask: u64,
    rank: u64,
}

/// Items to be scored together. There is room for those that one step adds
/// past the last lane.
#[repr(C, align(64))]
struct Group {
    /// Where each item's codes start.
    row: [u32; LANES + 8],
    count: [u32; LANES + 8],
    item: [u32; LANES + 8],
    /// The items whose first character is relevant and whose code there was
    /// made for the wrong character before it.
    first: u128,
    n: usize,
}

pub struct Buffers {
    group: Box<Group>,
    /// Relevant characters: a bit of `Recipe::bits` and the index of the
    /// bonus.
    codes: Vec<u8>,
    /// The low bytes of their offsets.
    positions: Vec<u8>,
    marks: Vec<Mark>,
}

impl Default for Buffers {
    fn default() -> Self {
        let group = Group {
            row: [0; LANES + 8],
            count: [0; LANES + 8],
            item: [0; LANES + 8],
            first: 0,
            n: 0,
        };
        Buffers {
            group: Box::new(group),
            codes: Vec::new(),
            positions: Vec::new(),
            marks: Vec::new(),
        }
    }
}

/// Appends the hits among the items of a chunk of up to `MAX_TEXT` bytes.
///
/// # Safety
/// The CPU must have the instructions that [`crate::Isa::Avx512Vbmi2`] names.
pub unsafe fn run(s: &Survivors, plan: &Plan, r: &Recipe, b: &mut Buffers, out: &mut Vec<Hit>) {
    // SAFETY: the caller's promise.
    unsafe {
        match (plan.pattern.len(), r.merged) {
            (1, _) => run_as::<1, true>(s, plan, r, b, out),
            (2, _) => run_as::<2, true>(s, plan, r, b, out),
            (3, _) => run_as::<3, true>(s, plan, r, b, out),
            (_, true) => run_as::<4, true>(s, plan, r, b, out),
            (_, false) => run_as::<4, false>(s, plan, r, b, out),
        }
    }
}

/// For patterns of M characters.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,avx512vpopcntdq")]
#[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
unsafe fn run_as<const M: usize, const MERGED: bool>(
    s: &Survivors,
    plan: &Plan,
    r: &Recipe,
    b: &mut Buffers,
    out: &mut Vec<Hit>,
) {
    let (text, items) = (s.chunk.raw(), s.chunk.items());
    debug_assert!(text.len() <= MAX_TEXT);
    // A byte is packed at most twice, with the text around it and by itself.
    // After each of the latter, which takes a word whose items span 128 bytes
    // or more, up to 63 bytes are packed once more. Reading a group's rows
    // goes past the end of all but the longest, and storing goes up to 64
    // bytes too far.
    let room = 4 * text.len() + 128;
    if b.codes.len() < room {
        (b.codes, b.positions) = (vec![0; room], vec![0; room]);
    }
    if b.marks.len() < text.len() / 64 + 2 {
        b.marks = vec![Mark::default(); text.len() / 64 + 2];
    }
    out.reserve(items.len() + LANES);
    let g = &mut *b.group;
    g.n = 0;
    let (codes, positions) = (b.codes.as_mut_ptr(), b.positions.as_mut_ptr());
    let marks = b.marks.as_mut_ptr();
    let scorer = Scorer::<M> { plan, bits: &r.bits, first_index: r.first_index, codes, positions };
    let before_item = plan.before_item.0[0] << 4;
    // Codes so far, and the first block after those that `marks` describes.
    let (mut end, mut next) = (0, 0);
    // SAFETY: the CPU has the instructions. Items lie within the text in
    // ascending order, and it has padding for the last block. Above is why
    // `codes` and `positions` suffice; `marks` has an element for each block
    // and one more. Every item adds one hit at most, for which there is space.
    unsafe {
        for w in 0..items.len().div_ceil(64) {
            let bits = s.word::<Avx512>(w);
            if bits == 0 {
                continue;
            }
            let from = items[w * 64 + bits.trailing_zeros() as usize].off as usize;
            let last = items[w * 64 + 63 - bits.leading_zeros() as usize];
            let to = (last.off + last.len) as usize;
            let stream_by = to - from <= 128 * bits.count_ones() as usize;
            let blocks = next.max(from / 64)..to.div_ceil(64);
            if stream_by && !blocks.is_empty() {
                next = blocks.end;
                // Matters only if an item extends to both sides, so is ASCII.
                let before = blocks.start.checked_sub(1).map_or(0, |b| text[b * 64 + 63] % 128);
                let before = plan.around(before).0 << 4;
                let to = (codes, positions, end);
                end = stream::<M, MERGED>(plan, r, text.as_ptr(), blocks, before, marks, to);
            }
            for at in (w * 64..).step_by(8).take(8) {
                let mut some = (bits >> (at % 64)) as u8;
                while some != 0 {
                    let spans =
                        _mm512_maskz_loadu_epi64(some, items.as_ptr().wrapping_add(at).cast());
                    // Positions only tell distances below 256.
                    let long = _mm512_cmpge_epu64_mask(spans, _mm512_set1_epi64(256 << 32));
                    let alone = if stream_by { long & some } else { some };
                    let together = some & alone.wrapping_sub(1) & !alone;
                    if together != 0 {
                        locate::<M>(spans, together, at as u32, marks, g);
                        if g.n >= LANES {
                            scorer.score(g, out);
                        }
                    }
                    some &= !together;
                    if some == 0 {
                        break;
                    }
                    let i = at + some.trailing_zeros() as usize;
                    some &= some - 1;
                    let ItemSpan { off, len } = items[i];
                    let len = len as usize;
                    if len * M > V2_MAX_CELLS {
                        if let Some(Long::Score(score)) = long_item(s.kernel, plan, s.chunk.text(i))
                        {
                            scorer.score(g, out);
                            out.push(Hit { item: i as u32, score });
                        }
                        continue;
                    }
                    let to = (codes, positions, end);
                    let item = text.as_ptr().add(off as usize);
                    let count = pack::<M, MERGED>(plan, r, item, len, before_item, to);
                    if count >= M {
                        (g.row[g.n], g.count[g.n]) = (end as u32, count as u32);
                        g.item[g.n] = i as u32;
                        g.n += 1;
                        if g.n == LANES {
                            scorer.score(g, out);
                        }
                    }
                    end += count;
                    // The next items' codes must not have these between them.
                    next = 0;
                }
            }
        }
        scorer.score(g, out);
    }
}

/// [`Recipe`] in registers.
struct Tables {
    low: __m512i,
    high: __m512i,
    classes: (__m512i, __m512i),
    around: __m512i,
}

impl Tables {
    #[inline(always)]
    unsafe fn new(plan: &Plan, r: &Recipe) -> Tables {
        // SAFETY: only called from functions for AVX-512.
        unsafe {
            Tables {
                low: Avx512::table(&r.low),
                high: Avx512::table(&r.high),
                classes: (Avx512::table(&plan.classes.0), Avx512::table(&plan.classes.1)),
                around: Avx512::table(&r.around),
            }
        }
    }

    /// The code of each character, and which ones are relevant. `last` is
    /// what `around` has for the characters before these, of which only the
    /// final one counts; it is replaced by that for these.
    #[inline(always)]
    unsafe fn look_up<const MERGED: bool>(
        &self,
        raw: __m512i,
        last: &mut __m512i,
    ) -> (__m512i, __mmask64) {
        // SAFETY: only called from functions for AVX-512 with VBMI2.
        unsafe {
            let low4 = _mm512_set1_epi8(15);
            let i = _mm512_and_si512(_mm512_srli_epi16(raw, 3), low4);
            let both = _mm512_and_si512(
                _mm512_shuffle_epi8(self.low, raw),
                _mm512_shuffle_epi8(self.high, i),
            );
            let (class, bits) = if MERGED {
                // The shuffle by class ignores bits 4 to 6.
                (both, _mm512_set1_epi8(0x70))
            } else {
                let class = _mm512_and_si512(
                    _mm512_shuffle_epi8(self.classes.0, raw),
                    _mm512_shuffle_epi8(self.classes.1, i),
                );
                (class, _mm512_set1_epi8(0xf0u8 as i8))
            };
            let around = _mm512_shuffle_epi8(self.around, class);
            // Moves the upper half of each byte into the lower of the next.
            let before = _mm512_shldi_epi64(around, _mm512_alignr_epi64(around, *last, 7), 4);
            *last = around;
            // before & around & low4, then that | both & bits.
            let index = _mm512_ternarylogic_epi32(before, around, low4, 0x80);
            let code = _mm512_ternarylogic_epi32(index, both, bits, 0xf8);
            (code, _mm512_test_epi8_mask(both, bits))
        }
    }
}

/// `0, 1, 2, ...`
#[inline(always)]
unsafe fn iota() -> __m512i {
    static IOTA: Line = {
        let mut t = [0; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = i as u8;
            i += 1;
        }
        Line(t)
    };
    // SAFETY: only called from functions for AVX-512; a `Line` is aligned.
    unsafe { _mm512_load_si512((&raw const IOTA.0).cast()) }
}

/// Where codes and positions go, and how many are there already.
type Output = (*mut u8, *mut u8, usize);

/// Stores the relevant characters among these blocks of 64 bytes and describes
/// the blocks in `marks`, with the rank of the one after them. `before` is
/// `Recipe::around` for the character ahead. Returns how many are stored now.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,avx512vpopcntdq")]
#[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
unsafe fn stream<const M: usize, const MERGED: bool>(
    plan: &Plan,
    r: &Recipe,
    text: *const u8,
    blocks: Range<usize>,
    before: u8,
    marks: *mut Mark,
    (codes, positions, mut n): Output,
) -> usize {
    // SAFETY: the caller vouches for the blocks and that everything fits.
    unsafe {
        let tables = Tables::new(plan, r);
        let mut last = _mm512_set1_epi8(before as i8);
        let mut position = _mm512_add_epi8(iota(), _mm512_set1_epi8((blocks.start * 64) as i8));
        for b in blocks.clone() {
            _mm_prefetch::<_MM_HINT_T0>(text.wrapping_add(b * 64 + 2048).cast());
            let raw = _mm512_loadu_si512(text.add(b * 64).cast());
            let (code, mask) = tables.look_up::<MERGED>(raw, &mut last);
            marks.add(b).write(Mark { mask, rank: n as u64 });
            _mm512_storeu_si512(codes.add(n).cast(), _mm512_maskz_compress_epi8(mask, code));
            // A single character has no gaps to measure.
            if M > 1 {
                let these = _mm512_maskz_compress_epi8(mask, position);
                _mm512_storeu_si512(positions.add(n).cast(), these);
                position = _mm512_add_epi8(position, _mm512_set1_epi8(64));
            }
            n += mask.count_ones() as usize;
        }
        (*marks.add(blocks.end)).rank = n as u64;
        n
    }
}

/// Stores the relevant characters of one item, and for one longer than 255
/// some others in between, so that no two are 256 apart. Those match nothing.
/// Returns their number.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,avx512vpopcntdq")]
#[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
unsafe fn pack<const M: usize, const MERGED: bool>(
    plan: &Plan,
    r: &Recipe,
    item: *const u8,
    len: usize,
    before: u8,
    (codes, positions, start): Output,
) -> usize {
    // SAFETY: the caller vouches for the item and that everything fits.
    unsafe {
        let tables = Tables::new(plan, r);
        let mut last = _mm512_set1_epi8(before as i8);
        let mut n = start;
        for at in (0..len).step_by(64) {
            let raw = _mm512_loadu_si512(item.add(at).cast());
            let (code, mut mask) = tables.look_up::<MERGED>(raw, &mut last);
            if M > 1 && len > 255 {
                mask |= 1;
            }
            mask = _bzhi_u64(mask, (len - at).min(64) as u32);
            _mm512_storeu_si512(codes.add(n).cast(), _mm512_maskz_compress_epi8(mask, code));
            if M > 1 {
                let position = _mm512_add_epi8(iota(), _mm512_set1_epi8(at as i8));
                let these = _mm512_maskz_compress_epi8(mask, position);
                _mm512_storeu_si512(positions.add(n).cast(), these);
            }
            n += mask.count_ones() as usize;
        }
        n - start
    }
}

/// How many relevant characters come before each of the offsets `at`, and in
/// bit 0 whether there is one.
#[inline(always)]
unsafe fn rank(marks: *const Mark, lanes: __mmask8, at: __m512i) -> (__m512i, __m512i) {
    // SAFETY: only called from `locate`, which vouches for the marks.
    unsafe {
        let (marks, zero) = (marks.cast::<i64>(), _mm512_setzero_si512());
        let mark = _mm512_slli_epi64(_mm512_srli_epi64(at, 6), 1);
        let mask = _mm512_mask_i64gather_epi64::<8>(zero, lanes, mark, marks);
        let rank = _mm512_mask_i64gather_epi64::<8>(zero, lanes, mark, marks.add(1));
        let bit = _mm512_and_si512(at, _mm512_set1_epi64(63));
        let from_there = _mm512_sllv_epi64(_mm512_set1_epi64(-1), bit);
        let before = _mm512_popcnt_epi64(_mm512_andnot_si512(from_there, mask));
        (_mm512_add_epi64(rank, before), _mm512_srlv_epi64(mask, bit))
    }
}

/// Adds to the group those of the items in `lanes`, numbered from `item` on,
/// that have at least M relevant characters.
#[inline(always)]
unsafe fn locate<const M: usize>(
    spans: __m512i,
    lanes: __mmask8,
    item: u32,
    marks: *const Mark,
    g: &mut Group,
) {
    // SAFETY: only called from `run_as` with fewer than LANES items in the
    // group and marks that cover these.
    unsafe {
        let off = _mm512_and_si512(spans, _mm512_set1_epi64(0xffff_ffff));
        let (start, first) = rank(marks, lanes, off);
        let (end, _) = rank(marks, lanes, _mm512_add_epi64(off, _mm512_srli_epi64(spans, 32)));
        let count = _mm512_sub_epi64(end, start);
        let kept = _mm512_mask_cmpge_epu64_mask(lanes, count, _mm512_set1_epi64(M as i64));
        let first = _mm512_test_epi64_mask(first, _mm512_set1_epi64(1));
        let start = _mm512_cvtepi64_epi32(_mm512_maskz_compress_epi64(kept, start));
        let count = _mm512_cvtepi64_epi32(_mm512_maskz_compress_epi64(kept, count));
        let ascending = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let items = _mm256_add_epi32(_mm256_set1_epi32(item as i32), ascending);
        _mm256_storeu_si256(g.row.as_mut_ptr().add(g.n).cast(), start);
        _mm256_storeu_si256(g.count.as_mut_ptr().add(g.n).cast(), count);
        let items = _mm256_maskz_compress_epi32(kept, items);
        _mm256_storeu_si256(g.item.as_mut_ptr().add(g.n).cast(), items);
        g.first |= u128::from(_pext_u32(first.into(), kept.into())) << g.n;
        g.n += kept.count_ones() as usize;
    }
}

struct Scorer<'a, const M: usize> {
    plan: &'a Plan,
    bits: &'a [u8; MAX_PATTERN],
    first_index: u8,
    codes: *const u8,
    positions: *const u8,
}

impl<const M: usize> Scorer<'_, M> {
    /// Scores the group's first 64 items or fewer. The rest move up.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi2,avx512vpopcntdq")]
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn score(&self, g: &mut Group, out: &mut Vec<Hit>) {
        let n = g.n.min(LANES);
        if n == 0 {
            return;
        }
        for l in n..LANES {
            (g.row[l], g.count[l]) = (g.row[0], 0);
        }
        // SAFETY: `run_as` vouches for the CPU, for the group's rows, and that
        // `out` has space for 64 more hits.
        unsafe {
            let best = if M == 1 { self.single(g) } else { self.recurrence(g) };
            emit(g, best, n, out);
        }
        g.row.copy_within(LANES.., 0);
        g.count.copy_within(LANES.., 0);
        g.item.copy_within(LANES.., 0);
        g.first >>= LANES;
        g.n -= n;
    }

    /// The codes in the columns from `at`, and how many of these each item
    /// has.
    #[inline(always)]
    unsafe fn columns(&self, g: &Group, at: usize) -> ([__m512i; BLOCK], __m512i) {
        // SAFETY: the caller's promises to `score`.
        unsafe {
            let rows = g.row.first_chunk().unwrap_unchecked();
            let mut codes = Avx512::transpose(self.codes.add(at), rows, 0);
            if at == 0 {
                // Whether the lane has the pattern's first character does not
                // change, and the index does not matter if it has another.
                let bits = _mm512_and_si512(codes[0], _mm512_set1_epi8(0xf0u8 as i8));
                let fixed = _mm512_or_si512(bits, Avx512::splat(self.first_index));
                codes[0] = Avx512::select(g.first as u64, fixed, codes[0]);
            }
            let mut left = Line([0; 64]);
            for l in (0..LANES).step_by(16) {
                let count = _mm512_loadu_si512(g.count.as_ptr().add(l).cast());
                let at = _mm512_set1_epi32(at as i32);
                let count = _mm512_sub_epi32(_mm512_max_epu32(count, at), at);
                _mm_store_si128(left.0.as_mut_ptr().add(l).cast(), _mm512_cvtusepi32_epi8(count));
            }
            (codes, Avx512::load(left.0.as_ptr()))
        }
    }

    /// The score of an only character is that of its first occurrence with a
    /// bonus of 8 or more, or else of the one with the highest.
    #[inline(always)]
    unsafe fn single(&self, g: &Group) -> __m512i {
        // SAFETY: the caller's promises to `score`.
        unsafe {
            let bonus = Avx512::table(&self.plan.bonus);
            let undecided = Avx512::splat(16 + 8);
            let mut best = Avx512::splat(0);
            let longest = g.longest();
            for at in (0..longest).step_by(BLOCK) {
                let (codes, left) = self.columns(g, at);
                for (c, &code) in codes[..BLOCK.min(longest - at)].iter().enumerate() {
                    let own = Avx512::lut(bonus, _mm512_and_si512(code, Avx512::splat(15)));
                    let open =
                        Avx512::gt(undecided, best) & Avx512::gt(left, Avx512::splat(c as u8));
                    best = _mm512_mask_max_epu8(best, open, best, own);
                }
            }
            // The bonus counts twice, SCORE_MATCH once.
            Avx512::add(best, Avx512::subs(best, Avx512::splat(16)))
        }
    }

    /// The recurrence of `engine::small`, with gaps between columns.
    #[inline(always)]
    unsafe fn recurrence(&self, g: &Group) -> __m512i {
        // SAFETY: the caller's promises to `score`.
        unsafe {
            let (zero, one) = (Avx512::splat(0), Avx512::splat(1));
            let (low4, high4) = (Avx512::splat(15), Avx512::splat(0xf0));
            let bonus = Avx512::table(&self.plan.bonus);
            let [x, y] = Avx512::run_columns(&self.plan.run);
            let (x, y) = (Avx512::table(x), Avx512::table(y));
            let mut bits = [zero; M];
            for (v, &b) in bits.iter_mut().zip(self.bits) {
                *v = Avx512::splat(b);
            }
            // What the text must equal for a match in each row: nothing it
            // can, until the row before has one.
            let mut wanted = [Avx512::splat(255); M];
            wanted[0] = bits[0];
            let mut rows = Rows::<Avx512, Narrow, M>::new(Bonus { own: zero, x: zero, y: zero });
            let (mut best, mut last) = (zero, zero);
            let longest = g.longest();
            for at in (0..longest).step_by(BLOCK) {
                let (codes, left) = self.columns(g, at);
                let rows_at = g.row.first_chunk().unwrap_unchecked();
                let positions = Avx512::transpose(self.positions.add(at), rows_at, 0);
                for c in 0..BLOCK.min(longest - at) {
                    // The text left out since the column before.
                    let left_out = Avx512::sub(Avx512::sub(positions[c], last), one);
                    last = positions[c];
                    let adjacent = Avx512::eq(left_out, zero);
                    let less_one = Avx512::subs(left_out, one);
                    let i = _mm512_and_si512(codes[c], low4);
                    let b = Bonus {
                        own: Avx512::lut(bonus, i),
                        x: Avx512::lut(x, i),
                        y: Avx512::lut(y, i),
                    };
                    let there = Avx512::gt(left, Avx512::splat(c as u8));
                    let text = _mm512_maskz_and_epi32(!0, codes[c], high4);
                    let text = Avx512::keep(there, text);
                    for r in (1..M).rev() {
                        let eq = Avx512::eq(text, wanted[r]);
                        if r + 1 < M {
                            wanted[r + 1] = Avx512::select(eq, bits[r + 1], wanted[r + 1]);
                        }
                        // The cell before is that of the column before, or
                        // one that extends its gap.
                        let score = _mm512_mask_subs_epu8(
                            rows.score[r - 1],
                            !adjacent,
                            rows.gap[r - 1],
                            less_one,
                        );
                        let (run, some) = rows.run[r - 1];
                        rows.gap[r] = Avx512::subs(rows.gap[r], left_out);
                        rows.step(r, eq, b, (score, (run, some & adjacent)), None);
                    }
                    let eq = Avx512::eq(text, wanted[0]);
                    wanted[1] = Avx512::select(eq, bits[1], wanted[1]);
                    rows.gap[0] = Avx512::subs(rows.gap[0], left_out);
                    rows.step_first(eq, b);
                    best = Avx512::max(best, rows.score[M - 1]);
                }
            }
            best
        }
    }
}

impl Group {
    #[inline(always)]
    unsafe fn longest(&self) -> usize {
        // SAFETY: only called from functions for AVX-512.
        unsafe {
            let mut most = _mm512_setzero_si512();
            for l in (0..LANES).step_by(16) {
                let count = _mm512_loadu_si512(self.count.as_ptr().add(l).cast());
                most = _mm512_max_epu32(most, count);
            }
            _mm512_reduce_max_epu32(most) as usize
        }
    }
}

/// Appends the first `n` items whose score is not 0.
#[inline(always)]
unsafe fn emit(g: &Group, scores: __m512i, n: usize, out: &mut Vec<Hit>) {
    // SAFETY: only called from `Scorer::score`, which vouches for the space.
    unsafe {
        let mut s = Line([0; 64]);
        Avx512::store(s.0.as_mut_ptr(), scores);
        debug_assert!(out.capacity() - out.len() >= LANES);
        if size_of::<Hit>() != 8 || offset_of!(Hit, item) != 0 || offset_of!(Hit, score) != 4 {
            for (&item, &score) in g.item[..n].iter().zip(&s.0).filter(|h| *h.1 > 0) {
                out.push(Hit { item, score: score.into() });
            }
            return;
        }
        for l in (0..n).step_by(8) {
            let item = _mm512_cvtepu32_epi64(_mm256_loadu_si256(g.item.as_ptr().add(l).cast()));
            let score = _mm512_cvtepu8_epi64(_mm_loadl_epi64(s.0.as_ptr().add(l).cast()));
            // Lanes to spare have no characters and so score 0.
            let some = _mm512_test_epi64_mask(score, score);
            let hits = _mm512_or_si512(item, _mm512_slli_epi64(score, 32));
            let to = out.as_mut_ptr().add(out.len());
            _mm512_storeu_si512(to.cast(), _mm512_maskz_compress_epi64(some, hits));
            out.set_len(out.len() + some.count_ones() as usize);
        }
    }
}
