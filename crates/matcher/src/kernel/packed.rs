//! Patterns of up to four characters, on CPUs that can pack bytes.
//!
//! Most of a text does not occur in such a pattern. All that the recurrence
//! needs to know about the rest is how much of it lies between the characters
//! that do. So a chunk's text streams by once, 64 bytes at a time, and leaves
//! behind only the relevant characters, each with its bonus and position. A
//! column then holds the n-th of these of 64 items, not their n-th character.
use super::engine::{Line, Narrow, Rows};
use super::plan::{Fold, Plan};
use super::simd::*;
use super::x86::Avx512;
use super::{Long, Survivors, long_item};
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
    /// By ASCII character. Of those that stand for one of the pattern, the
    /// upper half tells which: it is 8 or more. For others it is 0. The lower
    /// half is `Plan::after`.
    own: [u8; 128],
    /// By the character before: `Plan::before`, and ones in the upper half.
    before: [u8; 128],
    /// The upper halves in `own` by position in the pattern.
    letters: [u8; MAX_PATTERN],
    /// `before` for the start of an item.
    start: u8,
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
            own: std::array::from_fn(|c| plan.around(c as u8).1),
            before: std::array::from_fn(|c| plan.around(c as u8).0 | 0xf0),
            letters: [0; MAX_PATTERN],
            start: plan.before_item.0[0] | 0xf0,
            first_index,
        };
        for (i, &c) in p.iter().enumerate() {
            let letter = 0x80 | (p.iter().position(|&p| p == c).unwrap_or(i) as u8) << 4;
            r.letters[i] = letter;
            for c in [c, upper(c)] {
                r.own[usize::from(c)] = letter | plan.around(c).1;
            }
        }
        Some(r)
    }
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
impl Default for Group {
    fn default() -> Self {
        let zeros = [0; LANES + 8];
        Group { row: zeros, count: zeros, item: zeros, first: 0, n: 0 }
    }
}

#[derive(Default)]
pub struct Buffers {
    group: Group,
    stream: Stream,
}

/// The relevant characters of a chunk, back to back.
struct Stream {
    /// For each, one of `Recipe::letters` and the index of the bonus.
    codes: Vec<u8>,
    /// The low bytes of their offsets.
    positions: Vec<u8>,
    /// Of the blocks of 64 bytes that were added last, and an empty one after
    /// them: which bytes are relevant,
    masks: [u64; MAX_BLOCKS + 16],
    /// and how many codes come before theirs.
    ranks: [u32; MAX_BLOCKS + 16],
}
/// Most text that is reduced as a whole for each item in it.
const SPARSE: usize = 128;
/// The blocks that 64 items can be in then, and an empty one.
const MAX_BLOCKS: usize = SPARSE + 2;
/// Bytes that a block's codes may be followed by: more is written than kept,
/// and read when an item has fewer codes than others in its group.
const SLACK: usize = 128;

impl Default for Stream {
    fn default() -> Self {
        let (codes, positions) = (Vec::new(), Vec::new());
        Stream { codes, positions, masks: [0; _], ranks: [0; _] }
    }
}

impl Stream {
    /// Makes room for `n` codes. `longest` is the most that any item has.
    #[inline(always)]
    fn reserve(&mut self, n: usize, longest: usize) {
        if self.codes.len() < n + longest + SLACK {
            self.grow(n + longest + SLACK);
        }
    }
    #[cold]
    fn grow(&mut self, n: usize) {
        let n = n.next_power_of_two().max(1 << 16);
        self.codes.resize(n, 0);
        self.positions.resize(n, 0);
    }
}

/// Appends the hits among the items of a chunk of up to `MAX_TEXT` bytes.
///
/// # Safety
/// The CPU must have the instructions that [`super::Isa::Avx512Vbmi2`] names.
pub unsafe fn run(s: &Survivors, plan: &Plan, r: &Recipe, b: &mut Buffers, out: &mut Vec<Hit>) {
    // SAFETY: the caller's promise.
    unsafe {
        match plan.pattern.len() {
            1 => run_as::<1>(s, plan, r, b, out),
            2 => run_as::<2>(s, plan, r, b, out),
            3 => run_as::<3>(s, plan, r, b, out),
            _ => run_as::<4>(s, plan, r, b, out),
        }
    }
}

/// For patterns of M characters.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
#[target_feature(enable = "avx512vbmi,avx512vbmi2,avx512vpopcntdq,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn run_as<const M: usize>(
    s: &Survivors,
    plan: &Plan,
    r: &Recipe,
    b: &mut Buffers,
    out: &mut Vec<Hit>,
) {
    let (text, items) = (s.chunk.raw(), s.chunk.items());
    debug_assert!(text.len() <= MAX_TEXT);
    let Buffers { group: g, stream: b } = b;
    out.reserve(items.len() + LANES);
    g.n = 0;
    let scorer = Scorer::<M> { plan, letters: &r.letters, first_index: r.first_index };
    // Codes so far, and the most that an item can have.
    let (mut end, mut longest) = (0, 256);
    // SAFETY: the CPU has the instructions. Items lie within the text in
    // ascending order, and it has padding for the last block. `reserve` is
    // called before codes are added. Every item adds one hit at most, for
    // which there is space.
    unsafe {
        let tables = Tables::new(r);
        for w in 0..items.len().div_ceil(64) {
            let bits = s.word::<Avx512>(w);
            if bits == 0 {
                continue;
            }
            let from = items[w * 64 + bits.trailing_zeros() as usize].off as usize;
            let last = items[w * 64 + 63 - bits.leading_zeros() as usize];
            let to = (last.off + last.len) as usize;
            let stream_by = to - from <= SPARSE * bits.count_ones() as usize;
            // Blocks are whole cache lines, except at the start of the text.
            let skew = (text.as_ptr() as usize + from) % 64;
            let from = from.saturating_sub(skew);
            if stream_by {
                let blocks = (to - from).div_ceil(64);
                b.reserve(end + 64 * blocks, longest);
                end = tables.stream::<M>(&text[from..], blocks, b, end);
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
                        let first = items[at + together.trailing_zeros() as usize].off;
                        let last = items[at + 7 - together.leading_zeros() as usize];
                        let place = |at: u32| at as usize - from;
                        let blocks = place(first) / 64..place(last.off + last.len) / 64 + 1;
                        // The offset is the lower half.
                        let spans = _mm512_sub_epi64(spans, _mm512_set1_epi64(from as i64));
                        locate::<M>(spans, together, at as u32, blocks, b, g);
                        if g.n >= LANES {
                            scorer.score(g, b, out);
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
                            scorer.score(g, b, out);
                            out.push(Hit { item: i as u32, score });
                        }
                        continue;
                    }
                    longest = longest.max(len);
                    b.reserve(end + len.next_multiple_of(64), longest);
                    let item = text.as_ptr().add(off as usize);
                    let count = tables.pack::<M>(item, len, r.start, b, end);
                    if count >= M {
                        (g.row[g.n], g.count[g.n]) = (end as u32, count as u32);
                        g.item[g.n] = i as u32;
                        g.n += 1;
                        if g.n == LANES {
                            scorer.score(g, b, out);
                        }
                    }
                    end += count;
                }
            }
        }
        scorer.score(g, b, out);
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

/// [`Recipe`] in registers.
struct Tables {
    own: [__m512i; 2],
    before: [__m512i; 2],
}

// SAFETY (all blocks): only called from functions for AVX-512 with VBMI2 whose
// caller vouches for the text and that everything fits.
impl Tables {
    #[inline(always)]
    unsafe fn new(r: &Recipe) -> Tables {
        let halves = |t: &[u8; 128]| unsafe {
            [_mm512_loadu_si512(t.as_ptr().cast()), _mm512_loadu_si512(t[64..].as_ptr().cast())]
        };
        Tables { own: halves(&r.own), before: halves(&r.before) }
    }

    /// Stores the relevant ones of 64 characters behind the `n` that are there
    /// already, and returns which they are. `last` is what `Recipe::before`
    /// has for the characters before these, of which only the final one
    /// counts; it is replaced by that for these. Of characters that `mask`
    /// lacks, none is relevant; those in `always` are.
    #[inline(always)]
    unsafe fn append<const M: usize>(
        &self,
        raw: __m512i,
        last: &mut __m512i,
        position: __m512i,
        (mask, always): (u64, u64),
        s: &mut Stream,
        n: usize,
    ) -> u64 {
        unsafe {
            let own = _mm512_permutex2var_epi8(self.own[0], raw, self.own[1]);
            let before = _mm512_permutex2var_epi8(self.before[0], raw, self.before[1]);
            // Moves each byte to the next place.
            let shifted = _mm512_shldi_epi64(before, _mm512_alignr_epi64(before, *last, 7), 8);
            *last = before;
            let code = _mm512_and_si512(own, shifted);
            let found = (_mm512_movepi8_mask(own) | always) & mask;
            let (codes, positions) = (s.codes.as_mut_ptr().add(n), s.positions.as_mut_ptr().add(n));
            // A single character has no gaps to measure.
            let (code, position) = if M == 1 {
                (_mm512_maskz_compress_epi8(found, code), position)
            } else {
                // Costs less than to compress twice. Only the lower 6 bits of
                // the index count.
                let position = _mm512_maskz_compress_epi8(found, position);
                (_mm512_permutexvar_epi8(position, code), position)
            };
            // Mostly half a vector is enough, and seldom crosses a cache line.
            _mm256_storeu_si256(codes.cast(), _mm512_castsi512_si256(code));
            _mm256_storeu_si256(positions.cast(), _mm512_castsi512_si256(position));
            if found.count_ones() > 32 {
                _mm512_storeu_si512(codes.cast(), code);
                _mm512_storeu_si512(positions.cast(), position);
            }
            found
        }
    }

    /// Appends so many blocks of 64 bytes and describes them in `masks` and
    /// `ranks`. The first character's code is made as if a NUL came before it.
    /// Returns how many codes there are now.
    #[inline(always)]
    unsafe fn stream<const M: usize>(
        &self,
        text: &[u8],
        blocks: usize,
        s: &mut Stream,
        mut n: usize,
    ) -> usize {
        unsafe {
            debug_assert!(blocks < MAX_BLOCKS && blocks * 64 <= text.len());
            let mut last = _mm512_set1_epi8(0xf0u8 as i8);
            let mut position = iota();
            for block in 0..blocks {
                let from = text.as_ptr().add(block * 64);
                _mm_prefetch::<_MM_HINT_T0>(from.wrapping_add(AHEAD).cast());
                let raw = _mm512_loadu_si512(from.cast());
                let found = self.append::<M>(raw, &mut last, position, (!0, 0), s, n);
                position = _mm512_add_epi8(position, _mm512_set1_epi8(64));
                *s.masks.get_unchecked_mut(block) = found;
                *s.ranks.get_unchecked_mut(block) = n as u32;
                n += found.count_ones() as usize;
            }
            *s.masks.get_unchecked_mut(blocks) = 0;
            *s.ranks.get_unchecked_mut(blocks) = n as u32;
            n
        }
    }

    /// Appends one item, and of one longer than 255 some other characters in
    /// between, so that no two are 256 apart. Those match nothing. Returns
    /// their number.
    #[inline(always)]
    unsafe fn pack<const M: usize>(
        &self,
        item: *const u8,
        len: usize,
        before: u8,
        s: &mut Stream,
        start: usize,
    ) -> usize {
        unsafe {
            let mut last = _mm512_set1_epi8(before as i8);
            let mut position = iota();
            let mut n = start;
            let always = u64::from(M > 1 && len > 255);
            for at in (0..len).step_by(64) {
                let mask = _bzhi_u64(!0, (len - at).min(64) as u32);
                let raw = _mm512_loadu_si512(item.add(at).cast());
                let found = self.append::<M>(raw, &mut last, position, (mask, always), s, n);
                position = _mm512_add_epi8(position, _mm512_set1_epi8(64));
                n += found.count_ones() as usize;
            }
            n - start
        }
    }
}

/// How far ahead of the text in use to fetch more, in bytes.
const AHEAD: usize = 4096;

/// The masks and ranks of some blocks, for the lanes of `lanes`.
struct Window {
    lanes: __mmask8,
    /// The first block, if there are few enough for them to be in registers.
    first: Option<__m512i>,
    masks: [__m512i; 2],
    ranks: __m512i,
}

impl Window {
    /// How many relevant characters come before each of the offsets `at`, and
    /// in bit 0 whether there is one.
    #[inline(always)]
    unsafe fn rank(&self, s: &Stream, at: __m512i) -> (__m512i, __m512i) {
        // SAFETY: only called from `locate`, which vouches for the blocks.
        unsafe {
            let (zero, block) = (_mm512_setzero_si512(), _mm512_srli_epi64(at, 6));
            let (mask, rank) = if let Some(first) = self.first {
                let i = _mm512_sub_epi64(block, first);
                (
                    _mm512_permutex2var_epi64(self.masks[0], i, self.masks[1]),
                    _mm512_maskz_permutexvar_epi32(0x5555, i, self.ranks),
                )
            } else {
                let (masks, ranks) = (s.masks.as_ptr().cast(), s.ranks.as_ptr().cast());
                let ranks = _mm512_mask_i64gather_epi64::<4>(zero, self.lanes, block, ranks);
                (
                    _mm512_mask_i64gather_epi64::<8>(zero, self.lanes, block, masks),
                    _mm512_and_si512(ranks, _mm512_set1_epi64(0xffff_ffff)),
                )
            };
            let bit = _mm512_and_si512(at, _mm512_set1_epi64(63));
            // A shift by 64 leaves nothing.
            let before = _mm512_sllv_epi64(mask, _mm512_sub_epi64(_mm512_set1_epi64(64), bit));
            (_mm512_add_epi64(rank, _mm512_popcnt_epi64(before)), _mm512_srlv_epi64(mask, bit))
        }
    }
}

/// Adds to the group those of the items in `lanes`, numbered from `item` on,
/// that have at least M relevant characters. They are in `blocks`.
#[inline(always)]
unsafe fn locate<const M: usize>(
    spans: __m512i,
    lanes: __mmask8,
    item: u32,
    blocks: Range<usize>,
    s: &Stream,
    g: &mut Group,
) {
    debug_assert!(blocks.end <= MAX_BLOCKS);
    // SAFETY: only called from `run_as` with fewer than LANES items in the
    // group and blocks that have been described. 16 more can be read.
    unsafe {
        let load = |p: *const u64| _mm512_loadu_si512(p.cast());
        let masks = s.masks.as_ptr().add(blocks.start);
        let window = Window {
            lanes,
            first: (blocks.len() <= 16).then(|| _mm512_set1_epi64(blocks.start as i64)),
            masks: [load(masks), load(masks.add(8))],
            ranks: load(s.ranks.as_ptr().add(blocks.start).cast()),
        };
        let off = _mm512_and_si512(spans, _mm512_set1_epi64(0xffff_ffff));
        let (start, first) = window.rank(s, off);
        let (end, _) = window.rank(s, _mm512_add_epi64(off, _mm512_srli_epi64(spans, 32)));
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
    letters: &'a [u8; MAX_PATTERN],
    first_index: u8,
}

impl<const M: usize> Scorer<'_, M> {
    /// Scores the group's first 64 items or fewer. The rest move up.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    #[target_feature(enable = "avx512vbmi,avx512vbmi2,avx512vpopcntdq,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn score(&self, g: &mut Group, s: &Stream, out: &mut Vec<Hit>) {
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
            let best = if M == 1 { self.single(g, s) } else { self.recurrence(g, s) };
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
    unsafe fn columns(&self, g: &Group, s: &Stream, at: usize) -> ([__m512i; BLOCK], __m512i) {
        // SAFETY: the caller's promises to `score`.
        unsafe {
            let mut codes = Avx512::transpose(s.codes.as_ptr().add(at), &g.row);
            if at == 0 {
                // Whether the lane has the pattern's first character does not
                // change, and the index does not matter if it has another.
                let bits = _mm512_and_si512(codes[0], _mm512_set1_epi8(0xf0u8 as i8));
                let fixed = _mm512_or_si512(bits, Avx512::splat(self.first_index));
                codes[0] = Avx512::select(g.first as u64, fixed, codes[0]);
            }
            let left = |l: usize| {
                let count = _mm512_loadu_si512(g.count.as_ptr().add(l).cast());
                let at = _mm512_set1_epi32(at as i32);
                let left = _mm512_sub_epi32(_mm512_max_epu32(count, at), at);
                _mm512_min_epu32(left, _mm512_set1_epi32(255))
            };
            let low = _mm512_packus_epi32(left(0), left(16));
            let high = _mm512_packus_epi32(left(32), left(48));
            // Packing keeps each 16 bytes apart; this puts them in order.
            let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            let left = _mm512_permutexvar_epi32(order, _mm512_packus_epi16(low, high));
            (codes, left)
        }
    }

    /// `engine::single`.
    #[inline(always)]
    unsafe fn single(&self, g: &Group, s: &Stream) -> __m512i {
        // SAFETY: the caller's promises to `score`.
        unsafe {
            let bonus = Avx512::table(&self.plan.bonus);
            let counts = self.plan.counts;
            let (decided, restart) =
                (Avx512::splat(counts.decided()), Avx512::splat(counts.restart()));
            let mut best = Avx512::splat(0);
            let longest = g.longest();
            for at in (0..longest).step_by(BLOCK) {
                let (codes, left) = self.columns(g, s, at);
                for (c, &code) in codes[..BLOCK.min(longest - at)].iter().enumerate() {
                    let own = Avx512::lut(bonus, _mm512_and_si512(code, Avx512::splat(15)));
                    let open = Avx512::gt(decided, best) & Avx512::gt(left, Avx512::splat(c as u8));
                    let from = Avx512::keep(Avx512::gt(restart, own), best);
                    best = _mm512_mask_max_epu8(best, open, from, own);
                }
            }
            // The bonus counts twice, SCORE_MATCH once.
            Avx512::add(best, Avx512::subs(best, Avx512::splat(16)))
        }
    }

    /// The recurrence of `engine::small`, with gaps between columns.
    #[inline(always)]
    unsafe fn recurrence(&self, g: &Group, s: &Stream) -> __m512i {
        // SAFETY: the caller's promises to `score`.
        unsafe {
            let (zero, one) = (Avx512::splat(0), Avx512::splat(1));
            let (low4, high4) = (Avx512::splat(15), Avx512::splat(0xf0));
            let bonus = Avx512::table(&self.plan.bonus);
            let [x, y] = Avx512::run_columns(&self.plan.run);
            let (x, y) = (Avx512::table(x), Avx512::table(y));
            let mut letters = [zero; M];
            for (v, &l) in letters.iter_mut().zip(self.letters) {
                *v = Avx512::splat(l);
            }
            // What the text must equal for a match in each row: nothing it
            // can, until the row before has one.
            let mut wanted = [Avx512::splat(255); M];
            wanted[0] = letters[0];
            let mut rows = Rows::<Avx512, Narrow, M>::new(Bonus { own: zero, x: zero, y: zero });
            let (mut best, mut last) = (zero, zero);
            let longest = g.longest();
            for at in (0..longest).step_by(BLOCK) {
                let (codes, left) = self.columns(g, s, at);
                let positions = Avx512::transpose(s.positions.as_ptr().add(at), &g.row);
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
                            wanted[r + 1] = Avx512::select(eq, letters[r + 1], wanted[r + 1]);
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
                    wanted[1] = Avx512::select(eq, letters[1], wanted[1]);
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
