//! Scoring many items at once, one byte lane per item.
//!
//! The items of a batch come as columns: column `x` holds, for each item, the
//! `x`-th of its characters that occur in the pattern at all. Characters that
//! do not occur only add to the distance between two columns, so a batch of
//! 80-character paths takes some 15 steps instead of 80.
//!
//! As in `sparse`, a row of fzf's matrix is kept as the last match that was
//! worth taking. For row `i`:
//! - `gap[i]`: that match's score minus 2, less one for each character since.
//!   What the matrix holds `d >= 1` characters after the match is `gap - d`,
//!   or zero.
//! - `ran[i]`: the match is in the previous column.
//! - `first[i]`: bonus of the first character of its run, plus `RUN`.
//! - `open[i]`: the row has matched somewhere.
//!
//! Scores of 10 or more characters do not fit into a byte. From row
//! `FULL_ROWS` on, a row stores its scores less a base that grows by the
//! largest gain a row can bring. What would be negative is stored as zero and
//! may be wrong from there on, but an error can never reach a final score
//! above a known limit; see [`Bias`].
use fzr_core::kernel::*;

pub trait Lanes: Copy {
    type V: Copy;
    /// One truth value per lane.
    type M: Copy;
    /// Lanes per vector: 16, 32 or 64.
    const N: usize;
    unsafe fn splat(b: u8) -> Self::V;
    unsafe fn load(p: *const u8) -> Self::V;
    unsafe fn store(p: *mut u8, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    /// `a - b`, or zero if that is negative.
    unsafe fn subs(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    /// Entry of a table of 16 for each lane, which must be below 16.
    unsafe fn lookup(table: Self::V, i: Self::V) -> Self::V;
    unsafe fn none() -> Self::M;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn eq_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    unsafe fn ge(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn ge_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    unsafe fn and(a: Self::M, b: Self::M) -> Self::M;
    unsafe fn or(a: Self::M, b: Self::M) -> Self::M;
    unsafe fn and_not(a: Self::M, b: Self::M) -> Self::M;
    /// `a` where the mask is set, else zero.
    unsafe fn keep(m: Self::M, a: Self::V) -> Self::V;
    /// `a` where the mask is set, else `b`.
    unsafe fn select(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// `a - b` where the mask is set, else `c`.
    unsafe fn sub_or(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `max(a, b)` where the mask is set, else `c`.
    unsafe fn max_or(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    unsafe fn bits(m: Self::M) -> u64;
    /// Interleaves the low, and the high, 8 bytes of each 16.
    unsafe fn zip(a: Self::V, b: Self::V) -> (Self::V, Self::V);
}

/// Turns the bytes of a column into what the scoring needs.
pub trait Decode<L: Lanes>: Copy {
    /// Whether items carry a second byte per column.
    const PREV: bool;
    /// What a character of the pattern looks like in `.0` of `decode`.
    fn code(&self, row: usize) -> u8;
    /// The character's code and its bonus.
    unsafe fn decode(&self, cur: L::V, prev: L::V) -> (L::V, L::V);
    /// Makes a first character's bonus that of the start of an item.
    unsafe fn at_start(&self, m: L::M, cur: L::V, prev: L::V) -> (L::V, L::V);
}

/// Columns are stored in planes of 16.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Plane {
    pub cur: [u8; 1024],
    pub prev: [u8; 1024],
    pub pos: [u8; 1024],
}

#[repr(C, align(64))]
pub struct Batch {
    /// Columns of each item.
    pub cols: [u8; 64],
    /// Low byte of the item's position in the chunk.
    pub off: [u8; 64],
    pub item: [u32; 64],
    /// Items in the batch.
    pub fill: usize,
    pub planes: Vec<Plane>,
}

impl Batch {
    pub fn new(planes: usize) -> Batch {
        let plane = Plane { cur: [0; 1024], prev: [0; 1024], pos: [0; 1024] };
        Batch { cols: [0; 64], off: [0; 64], item: [0; 64], fill: 0, planes: vec![plane; planes] }
    }
}

/// Where lane `i` lies in a plane, for vectors of `n` lanes: such that the
/// lanes of each 16-byte part of `n / 16`-part vectors are in order after
/// `transpose`.
pub const fn place(i: usize, n: usize) -> usize {
    i % 16 * n + i / 16 * 16
}

/// Rows with the largest gain the scores of which always fit into a byte.
pub const FULL_ROWS: usize = 9;
/// Largest score a row can add: a match and the highest bonus.
const GAIN: u8 = 26;
/// Longest pattern for batches.
pub const MAX_ROWS: usize = 64;

/// How to read the final scores of a batch.
#[derive(Clone, Copy)]
pub struct Bias {
    /// To add to the stored scores.
    pub base: u16,
    /// Stored scores up to this may be wrong.
    ///
    /// A stored `gap` is wrong only if both it and the true one are at most
    /// 0 in the first such row, and at most 2 more in each row after. The
    /// reason for the 2: a match is taken if its `gap` is at most 2 less than
    /// what it replaces, so a wrong decision is made only between values that
    /// are that close to a wrong one.
    pub doubt: u8,
}
impl Bias {
    pub const fn new(m: usize) -> Bias {
        if m <= FULL_ROWS {
            return Bias { base: 0, doubt: 0 };
        }
        let rows = m - FULL_ROWS;
        Bias { base: GAIN as u16 * rows as u16 + 2, doubt: 2 * rows as u8 }
    }
}

/// Swaps rows and columns of each 16 by 16 square. Only the first `COLS`
/// outputs are valid.
#[inline(always)]
unsafe fn transpose<L: Lanes, const COLS: usize>(p: *const u8) -> [L::V; 16] {
    unsafe {
        let mut v = [L::splat(0); 16];
        let mut i = 0;
        while i < 16 {
            v[i] = L::load(p.add(i * L::N));
            i += 1;
        }
        // Four perfect shuffles of 256 bytes move the byte at (r, c) to (c, r).
        let mut round = 0;
        while round < 4 {
            let mut t = v;
            let mut i = 0;
            while i < 8 {
                (t[2 * i], t[2 * i + 1]) = L::zip(v[i], v[i + 8]);
                i += 1;
            }
            v = t;
            round += 1;
        }
        v
    }
}

/// Scores patterns of two or more characters; `M` is their number, or 0 to
/// take it from `m`. Writes the best stored score of each lane, and returns
/// the lanes that match.
#[inline(always)]
pub unsafe fn score<L: Lanes, D: Decode<L>, const M: usize>(
    d: &D,
    m: usize,
    b: &Batch,
    out: &mut [u8; 64],
) -> u64 {
    unsafe {
        let m = if M > 0 { M } else { m };
        let s = |b: u8| L::splat(b);
        let widest = b.cols[..b.fill].iter().fold(0, |a, &c| a.max(c)) as usize;
        let cols = L::load(b.cols.as_ptr());
        let mut code = [s(0); MAX_ROWS];
        for i in 0..m {
            code[i] = s(d.code(i));
        }
        let (one, two) = (s(1), s(2));
        // Bonuses of at least 8, plus `RUN`; zero for others.
        let strong: [u8; 16] = std::array::from_fn(|b| if b >= 8 { b as u8 + RUN } else { 0 });
        let mut wide = [0u8; 64];
        for i in 0..64 {
            wide[i] = strong[i % 16];
        }
        let strong = L::load(wide.as_ptr());

        let mut gap = [s(0); MAX_ROWS];
        let mut first = [s(0); MAX_ROWS];
        let mut ran = [L::none(); MAX_ROWS];
        let mut open = [L::none(); MAX_ROWS];
        let mut best = s(0);
        let mut found = L::none();
        let mut before = L::load(b.off.as_ptr());
        for (pi, plane) in b.planes.iter().enumerate() {
            let left = widest.saturating_sub(16 * pi).min(16);
            if left == 0 {
                break;
            }
            let curs = transpose::<L, 16>(plane.cur.as_ptr());
            let poss = transpose::<L, 16>(plane.pos.as_ptr());
            let prevs = if D::PREV { transpose::<L, 16>(plane.prev.as_ptr()) } else { curs };
            for x in 0..left {
                let alive = L::ge(cols, s((16 * pi + x + 1) as u8));
                let mut cur = L::keep(alive, curs[x]);
                let mut prev = prevs[x];
                if pi == 0 && x == 0 {
                    (cur, prev) = d.at_start(L::eq(before, poss[0]), cur, prev);
                }
                let (c, bonus) = d.decode(cur, prev);
                let dist = L::sub(poss[x], before);
                before = poss[x];
                let skipped = L::sub(dist, one);
                let near = L::eq(dist, one);
                let b16 = L::add(bonus, s(16));
                let b18 = L::add(bonus, s(RUN));
                let start = L::max(b18, s(RUN + BONUS_CONSECUTIVE as u8));
                let strong = L::lookup(strong, bonus);
                for i in (1..m).rev() {
                    let next = L::and(ran[i - 1], near);
                    let diag = L::subs(gap[i - 1], skipped);
                    // `RUN` makes up for the 2 that `gap` is short of the
                    // score right after a match.
                    let gain = L::max_or(next, b18, first[i - 1], b16);
                    let hit = L::eq_and(open[i - 1], c, code[i]);
                    if i < FULL_ROWS {
                        let score = L::add(diag, gain);
                        if i == m - 1 {
                            best = L::max_or(hit, best, score, best);
                            continue;
                        }
                        let own = L::subs(gap[i], dist);
                        let take = L::ge_and(hit, score, own);
                        gap[i] = L::sub_or(take, score, two, own);
                        ran[i] = take;
                        open[i] = L::or(open[i], take);
                    } else {
                        let score = L::subs(diag, L::sub(s(GAIN + 2), gain));
                        if i == m - 1 {
                            best = L::max_or(hit, best, score, best);
                            found = L::or(found, hit);
                            continue;
                        }
                        let own = L::subs(gap[i], dist);
                        let take = L::ge_and(hit, score, L::subs(own, two));
                        gap[i] = L::select(take, score, own);
                        ran[i] = take;
                        open[i] = L::or(open[i], take);
                    }
                    first[i] = L::max_or(next, first[i - 1], strong, start);
                }
                let hit = L::eq(c, code[0]);
                let twice = L::add(L::add(bonus, bonus), s(14));
                gap[0] = L::select(hit, twice, L::subs(gap[0], dist));
                ran[0] = hit;
                open[0] = L::or(open[0], hit);
                first[0] = start;
            }
        }
        L::store(out.as_mut_ptr(), best);
        if m > FULL_ROWS { L::bits(found) } else { L::bits(L::ge(best, one)) }
    }
}

/// Added to bonuses of characters that continue a run.
const RUN: u8 = 18;

/// Scores patterns of one character: the first match with a bonus of 8 or
/// more, or else the best one.
#[inline(always)]
pub unsafe fn score_single<L: Lanes, D: Decode<L>>(d: &D, b: &Batch, out: &mut [u8; 64]) -> u64 {
    unsafe {
        let s = |b: u8| L::splat(b);
        let widest = b.cols[..b.fill].iter().fold(0, |a, &c| a.max(c)) as usize;
        let cols = L::load(b.cols.as_ptr());
        let mut best = s(0);
        for (pi, plane) in b.planes.iter().enumerate() {
            let left = widest.saturating_sub(16 * pi).min(16);
            if left == 0 {
                break;
            }
            let curs = transpose::<L, 16>(plane.cur.as_ptr());
            let prevs = if D::PREV { transpose::<L, 16>(plane.prev.as_ptr()) } else { curs };
            for x in 0..left {
                let alive = L::ge(cols, s((16 * pi + x + 1) as u8));
                let (mut cur, mut prev) = (curs[x], prevs[x]);
                if pi == 0 && x == 0 {
                    let pos = transpose::<L, 16>(plane.pos.as_ptr())[0];
                    (cur, prev) = d.at_start(L::eq(L::load(b.off.as_ptr()), pos), cur, prev);
                }
                let (_, bonus) = d.decode(cur, prev);
                let score = L::add(L::add(bonus, bonus), s(16));
                let settled = L::ge(best, s(32));
                best = L::max_or(L::and_not(alive, settled), best, score, best);
            }
        }
        L::store(out.as_mut_ptr(), best);
        L::bits(L::ge(best, s(1)))
    }
}
