//! Items of up to 128 bytes, one at a time, as bit sets of the positions
//! where each pattern character occurs.
//!
//! fzf's matrix has a row per pattern character and a column per position. A
//! cell's score only depends on its row's occurrences, so this visits just
//! those. Between them the score falls by one per position, so it is kept as
//! `score + position`, which stays put.
use crate::bits::Bits;
use crate::plan::Plan;
use crate::simd::Simd;
use fzr_core::ItemSpan;

/// Items looked at together.
pub const BATCH: usize = 8;

#[derive(Default)]
pub struct Buffers {
    /// Occurrence sets of one batch, by character, word and item.
    sets: Vec<[u64; BATCH]>,
    /// The rows of one item.
    rows: Vec<u128>,
    cells: [Vec<Cell>; 2],
}

/// Longest item handled here.
pub const MAX: usize = 128;

/// Scores the items `cand` of a chunk into `scores`, 0 for no match. Each has
/// between 1 and `64 * B::WORDS` bytes.
///
/// # Safety
/// The CPU must support `S`. The items must lie in `text` with `PAD` bytes
/// behind each, and `scores` must have an entry for each.
#[inline(always)]
pub unsafe fn run<S: Simd, B: Bits>(
    plan: &Plan, text: &[u8], items: &[ItemSpan], cand: &[u32], buf: &mut Buffers, scores: &mut [u16],
) {
    buf.sets.resize(plan.chars.len() * B::WORDS, [0; BATCH]);
    buf.rows.resize(MAX, 0);
    let all = cand;
    for c in &mut buf.cells {
        c.resize(MAX, 0);
    }
    // SAFETY: the items are readable, with `PAD` more bytes, so every block of
    // 64 that starts within one is. `sets` has the size `find` needs.
    unsafe {
        for (n, cand) in cand.chunks(BATCH).enumerate() {
            for &i in all.get(n * BATCH + 24..).unwrap_or(&[]).iter().take(BATCH) {
                let p = text.as_ptr().add(items.get_unchecked(i as usize).off as usize);
                S::prefetch(p);
                S::prefetch(p.add(64));
            }
            let mut lens = [0; BATCH];
            for (k, &i) in cand.iter().enumerate() {
                let span = *items.get_unchecked(i as usize);
                let p = text.as_ptr().add(span.off as usize);
                lens[k] = span.len as u64;
                for w in 0..B::WORDS {
                    let out = buf.sets.as_mut_ptr().add(w).cast::<u64>().add(k);
                    S::find(p.add(w * 64), &plan.chars, plan.letters, out, B::WORDS * BATCH);
                }
                *scores.get_unchecked_mut(i as usize) = 0;
            }
            let mut found = S::follow::<B>(&plan.rows, &buf.sets, &lens);
            while found != 0 {
                let k = found.trailing_zeros() as usize;
                found &= found - 1;
                let i = cand[k] as usize;
                let p = text.as_ptr().add(items.get_unchecked(i).off as usize);
                *scores.get_unchecked_mut(i) = score::<S, B>(plan, p, lens[k] as u32, k, buf);
            }
        }
    }
}

/// Which items of a batch have all rows' characters in order: `follow` for
/// CPUs without anything better. An item of length 0 never has.
#[inline(always)]
pub fn follow<B: Bits>(rows: &[u8], sets: &[[u64; BATCH]], lens: &[u64; BATCH]) -> u32 {
    let mut found = 0;
    for (k, &len) in lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let mut rest = B::first(len as u32);
        let mut at = B::NONE;
        for &c in rows {
            at = B::pick(&sets[c as usize * B::WORDS..], k) & rest;
            rest = rest & !at.through_lowest();
        }
        found |= ((at != B::NONE) as u32) << k;
    }
    found
}

/// Score of an item that matches.
#[inline(always)]
unsafe fn score<S: Simd, B: Bits>(plan: &Plan, p: *const u8, len: u32, k: usize, buf: &mut Buffers) -> u16 {
    // SAFETY: `sets` has sets for each character, and `plan.rows` their
    // numbers; there are at most `len` rows, as the item matches.
    unsafe {
        let m = plan.rows.len();
        let sets = &buf.sets[..];
        let at = |i: usize| B::pick(sets.get_unchecked(*plan.rows.get_unchecked(i) as usize * B::WORDS..), k);
        let bonus = Bonus::<B>::new::<S>(plan, p);
        if let Some(s) = perfect(m, B::first(len), at, &bonus) {
            return s;
        }
        // Only what lies between the leftmost and the rightmost way to match
        // counts: the occurrences that are part of any match.
        let rows: &mut [B] = std::slice::from_raw_parts_mut(buf.rows.as_mut_ptr().cast(), MAX);
        let mut rest = B::first(len);
        for i in 0..m {
            let r = at(i) & rest;
            *rows.get_unchecked_mut(i) = r;
            rest = rest & !r.through_lowest();
        }
        let mut rest = !B::NONE;
        for i in (0..m).rev() {
            let r = *rows.get_unchecked(i) & rest;
            *rows.get_unchecked_mut(i) = r;
            rest = B::through_highest(r) >> 1;
        }
        let from = rows[0].lowest();
        if B::WORDS > 1 && rows.get_unchecked(m - 1).highest() - from < 64 {
            let mut narrow = [const { std::mem::MaybeUninit::<u64>::uninit() }; 64];
            for i in 0..m {
                narrow.get_unchecked_mut(i).write((*rows.get_unchecked(i) >> from).low_word());
            }
            let narrow = std::slice::from_raw_parts(narrow.as_ptr().cast::<u64>(), m);
            matrix(narrow, &mut buf.cells, |j| bonus.at(plan, p, j + from))
        } else {
            matrix(&rows[..m], &mut buf.cells, |j| bonus.at(plan, p, j))
        }
    }
}

/// The bonus at each position of an item.
struct Bonus<B> {
    /// Where it is at least 7, 8, 9 and 10.
    at_least: [B; 4],
}

impl<B: Bits> Bonus<B> {
    #[inline(always)]
    unsafe fn new<S: Simd>(plan: &Plan, p: *const u8) -> Bonus<B> {
        unsafe {
            let mut words = [[0; 2]; 4];
            for w in 0..B::WORDS {
                let l = S::levels(p.add(w * 64), plan, w == 0);
                for k in 0..4 {
                    words[k][w] = l.at_least[k];
                }
            }
            Bonus { at_least: words.map(|w| B::from_words(w)) }
        }
    }
    #[inline(always)]
    unsafe fn at(&self, plan: &Plan, p: *const u8, j: u32) -> i32 {
        unsafe {
            let j = j as usize;
            let before = if j == 0 { plan.initial8 } else { plan.class8[*p.add(j - 1) as usize] };
            let class = plan.pattern.tables.class[*p.add(j) as usize];
            *plan.pair.get_unchecked((before + class) as usize) as i32
        }
    }
    /// The highest bonus in the set, and where that and more is given.
    #[inline(always)]
    fn top(&self, set: B) -> (u16, B, B) {
        let l = &self.at_least;
        if set & l[3] != B::NONE {
            (10, l[3], B::NONE)
        } else if set & l[2] != B::NONE {
            (9, l[2], l[3])
        } else if set & l[1] != B::NONE {
            (8, l[1], l[2])
        } else if set & l[0] != B::NONE {
            (7, l[0], l[1])
        } else {
            (0, !B::NONE, l[0])
        }
    }
}

/// The score if the item matches as well as its characters allow at all.
///
/// That is judged row by row. A row can continue the run of the last one if
/// any of its occurrences follows one of the last row's; it then gets the
/// highest bonus since the run began, at best. Otherwise it costs a gap of
/// one and gets the highest bonus of its own occurrences, at best. `on` is
/// the set of positions where all rows so far got their best. fzf's matrix
/// then has exactly these scores there: nothing in it is higher, so no gap
/// beats them, and the state a run carries along is the expected one.
#[inline(always)]
fn perfect<B: Bits>(m: usize, all: B, at: impl Fn(usize) -> B, bonus: &Bonus<B>) -> Option<u16> {
    let mut last = at(0) & all;
    let (mut top, best, mut above) = bonus.top(last);
    let mut on = last & best;
    let mut score = 16 + 2 * top;
    let mut beaten = B::NONE;
    for i in 1..m {
        let row = at(i) & all;
        if (last << 1) & row != B::NONE {
            on = (on << 1) & row;
            beaten = beaten | row & above;
            score += 16 + top.max(4);
        } else {
            let best;
            (top, best, above) = bonus.top(row);
            on = (on << 2) & row & best;
            score += 13 + top;
        }
        last = row;
    }
    (on != B::NONE && beaten == B::NONE).then_some(score)
}

/// What a row leaves behind at a position where its character occurs, for
/// the next row to pick up right after it (upper half) or later on (lower).
/// Each half has the score plus the position, and the bonus of the run that
/// ends there, 0 if none does.
type Cell = u64;

#[inline(always)]
fn cell(near: i32, run: i32, far: i32) -> Cell {
    far as u64 | ((near + 2) as u64) << 32 | (run as u64) << 48
}

/// Scores the last row. `rows` must be sets that `score` narrowed down.
#[inline(always)]
unsafe fn matrix<B: Bits>(rows: &[B], cells: &mut [Vec<Cell>; 2], bonus: impl Fn(u32) -> i32) -> u16 {
    unsafe {
        let [last, next] = cells;
        let (mut last, mut next) = (&mut last[..], &mut next[..]);
        let mut best = 0;
        for i in 1..rows.len() {
            let before = *rows.get_unchecked(i - 1);
            let mut row = *rows.get_unchecked(i);
            let mut gap = i32::MIN / 2;
            while row != B::NONE {
                let j = row.lowest();
                let k = (before & (row.through_lowest() >> 1)).highest();
                row = row.without_lowest();
                let from = if i == 1 {
                    // The first row takes every occurrence, however good an
                    // earlier one was.
                    let b = bonus(k);
                    let sum = 15 + 2 * b + k as i32;
                    cell(sum, b.max(4), sum)
                } else {
                    *last.get_unchecked(k as usize)
                };
                let from = from >> if k + 1 == j { 32 } else { 0 };
                let (sum, run) = ((from & 0xffff) as i32, (from >> 16 & 0xffff) as i32);
                let b = bonus(j);
                let score = (sum - j as i32).max(0) + 16 + b.max(run);
                if i == rows.len() - 1 {
                    best = best.max(score);
                    continue;
                }
                let run = if run > 0 && b < 8 { run } else { run.max(b).max(4) };
                let sum = score - 1 + j as i32;
                let take = sum + 2 >= gap;
                *next.get_unchecked_mut(j as usize) = if take { cell(sum, run, sum) } else { cell(gap - 2, 0, gap) };
                gap = if take { sum } else { gap };
            }
            std::mem::swap(&mut last, &mut next);
        }
        best as u16
    }
}
