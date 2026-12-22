//! Scoring many items at once, one byte lane per item.
//!
//! The items of a batch come as columns: column `x` holds, for each item, the
//! `x`-th of its characters that occur in the pattern at all. Characters that
//! do not occur only add to the distance between two columns, so a batch of
//! 80-character paths takes some 15 steps instead of 80.
//!
//! As in `sparse`, a row of fzf's matrix is kept as the last match that was
//! worth taking. For the row of one pattern character:
//! - `gap`: that match's score minus 2, less one for each character since.
//!   What the matrix holds `d >= 1` characters after the match is `gap - d`,
//!   or zero.
//! - `first`: bonus of the first character of the run that ends there, plus
//!   `RUN`. It counts for the next row if that matches the next character.
//!
//! Scores of 10 or more characters do not fit into a byte. From row
//! `FULL_ROWS` on, a row stores its scores less a base that grows by the
//! largest gain a row can bring. What would be negative is stored as zero and
//! may be wrong from there on, but an error can never reach a final score
//! above a known limit; see [`Bias`].
// The functions here need the instruction set of their type parameter, and
// pointers and batches as described where these come from. Blocks around each
// operation would say nothing beyond that.
#![allow(unsafe_op_in_unsafe_fn)]
use fzr_core::kernel::*;

/// Vectors of bytes. All functions need the instruction set of the type.
pub trait Lanes: Copy {
    type V: Copy;
    /// One truth value per lane.
    type M: Copy;
    /// Lanes per vector: 16, 32 or 64.
    const N: usize;
    unsafe fn splat(b: u8) -> Self::V;
    unsafe fn load(p: *const u8) -> Self::V;
    unsafe fn store(p: *mut u8, v: Self::V);
    /// Loads 16 bytes from each of `base + SCALE * at[i]` for every 16th `i`
    /// below `N`.
    unsafe fn load_parts<const SCALE: usize>(base: *const u8, at: *const u32) -> Self::V;
    /// Fetches a cache line, which need not exist.
    unsafe fn prefetch(p: *const u8);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    /// `a - b`, or zero if that is negative.
    unsafe fn subs(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and_v(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or_v(a: Self::V, b: Self::V) -> Self::V;
    /// Entry of a table of 16 for each lane, which must be below 16.
    unsafe fn lookup(table: Self::V, i: Self::V) -> Self::V;
    /// Entry of a table for each lane. For numbers from `n` on, that may be any
    /// entry or zero.
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: Self::V) -> Self::V;
    /// For each of 64 characters `c`, which of `sets` have a bit in common with
    /// `pair[0][c & 15] & pair[1][c >> 4]`.
    unsafe fn sets<const K: usize>(
        pair: &[Self::V; 2],
        sets: &[u8; K],
        text: *const u8,
    ) -> [u64; K];
    unsafe fn none() -> Self::M;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn ge(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn gt(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn and(a: Self::M, b: Self::M) -> Self::M;
    unsafe fn or(a: Self::M, b: Self::M) -> Self::M;
    /// `eq`, `ge` and `gt` where `m` is set.
    unsafe fn eq_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    unsafe fn ge_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    unsafe fn gt_and(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    /// `a` where the mask is set, else zero.
    unsafe fn keep(m: Self::M, a: Self::V) -> Self::V;
    /// `a` where the mask is set, else `b`.
    unsafe fn select(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// `a - b` where the mask is set, else `c`.
    unsafe fn sub_or(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `max(a, b)` where the mask is set, else `c`.
    unsafe fn max_or(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `a + 1` where `x == y`, else `a`.
    unsafe fn count(a: Self::V, x: Self::V, y: Self::V) -> Self::V;
    unsafe fn any(m: Self::M) -> bool;
    unsafe fn bits(m: Self::M) -> u64;
    /// Interleaves the low, and the high, 8 bytes of each 16.
    unsafe fn zip(a: Self::V, b: Self::V) -> (Self::V, Self::V);
}

/// Turns the bytes of a column into what the scoring needs.
pub trait Decode<L: Lanes>: Copy {
    /// Whether items carry two bytes per column: `prev` and `cur`.
    const PAIRS: bool;
    /// What `code` makes of the pattern's character in this row, never 0;
    /// for rows past the end, what it makes of no character.
    fn row(&self, row: usize) -> u8;
    unsafe fn code(&self, cur: L::V) -> L::V;
    unsafe fn bonus(&self, cur: L::V, prev: L::V) -> L::V;
    /// The bonus if `cur` is the first character of an item.
    unsafe fn bonus_at_start(&self, cur: L::V) -> L::V;
}

/// Items to score together. Their columns stay where the text was reduced.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    /// The number of items.
    pub fill: usize,
    /// See `shape`.
    pub shapes: &'a [u32; 64],
    /// Which character of the stream each item starts with. Any 128 from there
    /// on can be read.
    pub starts: &'a [u32; 64],
}
/// What scoring must know of an item. The lowest byte is its number of columns,
/// the next one the position a character would have if it were its first. The
/// other two bytes do not matter.
#[inline(always)]
pub fn shape(cols: usize, off: usize) -> u32 {
    (cols | off << 8) as u32
}

/// Characters of items one after the other, reduced to those in the pattern.
#[derive(Clone, Copy)]
pub struct Text {
    /// One or two bytes for each, see `Decode::PAIRS`.
    pub cur: *const u8,
    /// The lower byte of each one's position.
    pub pos: *const u8,
}

/// The widths of a batch's items.
struct Widths<L: Lanes> {
    cols: L::V,
    /// See `shape`.
    off: L::V,
    /// The least and the most columns.
    least: usize,
    most: usize,
}
impl<L: Lanes> Widths<L> {
    #[inline(always)]
    unsafe fn new(b: Batch) -> Self {
        let (mut cols, mut off) = ([0u8; 64], [0u8; 64]);
        for i in 0..L::N {
            cols[i] = b.shapes[i] as u8;
            off[i] = (b.shapes[i] >> 8) as u8;
        }
        if b.fill < L::N {
            cols[b.fill..].fill(0);
        }
        let (mut least, mut most) = (255, 0);
        for &c in &cols[..L::N] {
            least = c.min(least);
            most = c.max(most);
        }
        Widths {
            cols: L::load(cols.as_ptr()),
            off: L::load(off.as_ptr()),
            least: least as usize,
            most: most as usize,
        }
    }
    /// `v`, or zero in lanes that do not have column `x`.
    #[inline(always)]
    unsafe fn within(&self, x: usize, v: L::V) -> L::V {
        if x < self.least { v } else { L::keep(L::gt(self.cols, L::splat(x as u8)), v) }
    }
}

/// Rows with the largest gain the scores of which always fit into a byte.
pub const FULL_ROWS: usize = 9;
/// Longest pattern for `score_short`.
pub const SHORT_ROWS: usize = 8;
/// Largest score a row can add: a match and the highest bonus.
const GAIN: u8 = 26;
/// Longest pattern for batches.
pub const MAX_ROWS: usize = 63;
/// Most columns of an item in a batch.
pub const MAX_COLS: usize = 128;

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

/// Added to the bonus of a character that continues a run: the score of the
/// match, and the 2 that `gap` is short of the score right after a match.
const RUN: u8 = SCORE_MATCH as u8 + 2;
const CONSECUTIVE: u8 = BONUS_CONSECUTIVE as u8;

/// One vector for each of 16 columns, the first at `base + SCALE * at[i]` for
/// lane `i`; the second 8 are junk if not `ALL`.
#[inline(always)]
unsafe fn transpose<L: Lanes, const SCALE: usize, const ALL: bool>(
    base: *const u8,
    at: *const u32,
) -> [L::V; 16] {
    let mut v = [L::splat(0); 16];
    for i in 0..16 {
        v[i] = L::load_parts::<SCALE>(base, at.add(i));
    }
    // Four perfect shuffles of 256 bytes move the byte at (r, c) to (c, r).
    for _ in 0..4 {
        let mut t = v;
        for i in 0..8 {
            (t[2 * i], t[2 * i + 1]) = L::zip(v[i], v[i + 8]);
        }
        v = t;
    }
    if !ALL {
        // Spares the compiler half of the work above.
        for i in 8..16 {
            v[i] = v[0];
        }
    }
    v
}

/// 16 columns of a batch.
struct Columns16<L: Lanes> {
    cur: [L::V; 16],
    pos: [L::V; 16],
    prev: [L::V; 16],
}
impl<L: Lanes> Columns16<L> {
    /// Those from `16 * part` on, of which `n` are of interest.
    #[inline(always)]
    unsafe fn new<D: Decode<L>>(t: Text, b: Batch, part: usize, n: usize) -> Self {
        if n <= 8 { Self::load::<D, false>(t, b, part) } else { Self::load::<D, true>(t, b, part) }
    }
    #[inline(always)]
    unsafe fn load<D: Decode<L>, const ALL: bool>(t: Text, b: Batch, part: usize) -> Self {
        let pos = transpose::<L, 1, ALL>(t.pos.add(16 * part), b.starts.as_ptr());
        let (prev, cur) = Self::chars::<D, ALL>(t, b, part);
        Columns16 { cur, pos, prev }
    }
    /// Only `prev` and `cur`.
    #[inline(always)]
    unsafe fn chars<D: Decode<L>, const ALL: bool>(
        t: Text,
        b: Batch,
        part: usize,
    ) -> ([L::V; 16], [L::V; 16]) {
        if !D::PAIRS {
            let cur = transpose::<L, 1, ALL>(t.cur.add(16 * part), b.starts.as_ptr());
            return (cur, cur);
        }
        let from = t.cur.add(32 * part);
        let low = transpose::<L, 2, true>(from, b.starts.as_ptr());
        let high = if ALL { transpose::<L, 2, true>(from.add(16), b.starts.as_ptr()) } else { low };
        let (mut prev, mut cur) = (low, low);
        for x in 0..8 {
            (prev[x], cur[x]) = (low[2 * x], low[2 * x + 1]);
            (prev[8 + x], cur[8 + x]) = (high[2 * x], high[2 * x + 1]);
        }
        (prev, cur)
    }
    /// The same for `n` columns.
    #[inline(always)]
    unsafe fn first_chars<D: Decode<L>>(
        t: Text,
        b: Batch,
        part: usize,
        n: usize,
    ) -> ([L::V; 16], [L::V; 16]) {
        if n <= 8 {
            Self::chars::<D, false>(t, b, part)
        } else {
            Self::chars::<D, true>(t, b, part)
        }
    }
}

/// Maps bonuses of at least 8 to themselves plus `run`, others to zero.
#[inline(always)]
unsafe fn strong_table<L: Lanes>(run: u8) -> L::V {
    let t: [u8; 64] = std::array::from_fn(|b| if b % 16 >= 8 { (b % 16) as u8 + run } else { 0 });
    L::load(t.as_ptr())
}

/// What `score_short` knows of the rows before a column.
struct State<L: Lanes, const M: usize> {
    gap: [L::V; M],
    first: [L::V; M],
    /// Whether the row's match is in the previous column.
    ran: [L::M; M],
    /// The row's code once the row before has matched, else `PAST_END`.
    want: [L::V; M],
    best: L::V,
}
/// What `score_short` knows of a column.
struct Now<L: Lanes> {
    code: L::V,
    /// Distance to the column before, and that less 1.
    dist: L::V,
    skipped: L::V,
    /// What a match gains, not counting the bonus of the run it may continue.
    alone: L::V,
    in_run: L::V,
    /// `first` of a new run, and the least it is for one that goes on.
    start: L::V,
    strong: L::V,
}

impl<L: Lanes, const M: usize> State<L, M> {
    /// Any row but the first.
    #[inline(always)]
    unsafe fn row(&mut self, i: usize, codes: &[L::V; M], t: &Now<L>) {
        let next = L::eq_and(self.ran[i - 1], t.dist, L::splat(1));
        let diag = L::subs(self.gap[i - 1], t.skipped);
        let score = L::add(diag, L::max_or(next, t.in_run, self.first[i - 1], t.alone));
        let hit = L::eq(t.code, self.want[i]);
        if i == M - 1 {
            self.best = L::max_or(hit, self.best, score, self.best);
            return;
        }
        let own = L::subs(self.gap[i], t.dist);
        let take = L::ge_and(hit, score, own);
        self.gap[i] = L::sub_or(take, score, L::splat(2), own);
        self.first[i] = L::max_or(next, self.first[i - 1], t.strong, t.start);
        self.ran[i] = take;
        self.want[i + 1] = L::select(take, codes[i + 1], self.want[i + 1]);
    }
}

/// Scores patterns of `M >= 2` characters, all rows at once for one column
/// after the other. Fastest if the state of all rows fits into registers.
/// Writes the best score of each lane, or 0.
#[inline(always)]
pub unsafe fn score_short<L: Lanes, D: Decode<L>, const M: usize>(
    d: &D,
    text: Text,
    b: Batch,
    out: &mut [u8; 64],
) {
    const { assert!(M >= 2 && M <= SHORT_ROWS) };
    let w = Widths::<L>::new(b);
    let mut codes = [L::splat(0); M];
    for i in 0..M {
        codes[i] = L::splat(d.row(i));
    }
    let strong_of = strong_table::<L>(RUN);
    let mut s = State::<L, M> {
        gap: [L::splat(0); M],
        first: [L::splat(0); M],
        ran: [L::none(); M],
        want: [L::splat(d.row(M)); M],
        best: L::splat(0),
    };
    let mut before = w.off;
    for part in 0..w.most.div_ceil(16) {
        let n = (w.most - 16 * part).min(16);
        let c = Columns16::<L>::new::<D>(text, b, part, n);
        for x in 0..n {
            let mut bonus = d.bonus(c.cur[x], c.prev[x]);
            if part + x == 0 {
                let start = L::eq(before, c.pos[0]);
                bonus = L::select(start, d.bonus_at_start(c.cur[0]), bonus);
            }
            let dist = L::sub(c.pos[x], before);
            before = c.pos[x];
            let in_run = L::add(bonus, L::splat(RUN));
            let t = Now::<L> {
                code: w.within(16 * part + x, d.code(c.cur[x])),
                dist,
                skipped: L::sub(dist, L::splat(1)),
                alone: L::add(bonus, L::splat(RUN - 2)),
                in_run,
                start: L::max(in_run, L::splat(RUN + CONSECUTIVE)),
                strong: L::lookup(strong_of, bonus),
            };
            // From the last on, as each needs what the one before it was
            // in the previous column. Not a loop: with constant indices
            // the arrays live in registers.
            if M > 7 {
                s.row(7, &codes, &t);
            }
            if M > 6 {
                s.row(6, &codes, &t);
            }
            if M > 5 {
                s.row(5, &codes, &t);
            }
            if M > 4 {
                s.row(4, &codes, &t);
            }
            if M > 3 {
                s.row(3, &codes, &t);
            }
            if M > 2 {
                s.row(2, &codes, &t);
            }
            s.row(1, &codes, &t);
            let hit = L::eq(t.code, codes[0]);
            let twice = L::add(L::add(bonus, bonus), L::splat(RUN - 4));
            s.gap[0] = L::select(hit, twice, L::subs(s.gap[0], dist));
            s.first[0] = t.start;
            s.ran[0] = hit;
            s.want[1] = L::select(hit, codes[1], s.want[1]);
        }
    }
    L::store(out.as_mut_ptr(), s.best);
}

/// The pattern's rows as tables for `lookup64`, forwards and backwards.
pub struct Order {
    rows: usize,
    forth: [u8; 64],
    back: [u8; 64],
}
impl Order {
    pub fn new<L: Lanes, D: Decode<L>>(d: &D, m: usize) -> Order {
        Order {
            rows: m,
            forth: std::array::from_fn(|i| d.row(i)),
            back: std::array::from_fn(|i| if i < m { d.row(m - 1 - i) } else { d.row(i) }),
        }
    }
}

/// Finds items that match without reducing them first.
pub struct Sieve {
    rows: usize,
    /// What to join upper and lower case with.
    fold: u8,
    /// The pattern's characters after that, then ones that do not exist.
    want: [u8; 64],
}
impl Sieve {
    pub fn new(pattern: &[u8], case_sensitive: bool) -> Sieve {
        let fold = if case_sensitive { 0 } else { b'a' - b'A' };
        let want = std::array::from_fn(|i| pattern.get(i).map_or(0xFF, |c| c | fold));
        Sieve { rows: pattern.len(), fold, want }
    }
}
/// Finds those of 64 items that have the pattern's characters in order, and
/// maybe a few others, as `Sieve::fold` also joins some characters that are not
/// letters. A batch here has all characters of the items as columns, and
/// `Batch::starts` counts from `text`. For each item, up to `most` rounded up
/// to 16 must be readable, if that is the most columns of any.
///
/// Each step waits for the one before. Several vectors side by side make use of
/// that time.
#[inline(always)]
pub unsafe fn sift<L: Lanes>(e: &Sieve, text: *const u8, b: Batch) -> u64 {
    match 64 / L::N {
        1 => sift_ways::<L, 1>(e, text, b),
        2 => sift_ways::<L, 2>(e, text, b),
        _ => sift_ways::<L, 4>(e, text, b),
    }
}
#[inline(always)]
unsafe fn sift_ways<L: Lanes, const WAYS: usize>(e: &Sieve, text: *const u8, b: Batch) -> u64 {
    let mut len = [0u8; 64];
    for (len, shape) in len[..b.fill].iter_mut().zip(b.shapes) {
        *len = *shape as u8;
    }
    let least = len.iter().fold(255, |a, &b| b.min(a)) as usize;
    let most = len.iter().fold(0, |a, &b| b.max(a)) as usize;
    let fold = L::splat(e.fold);
    let mut done = [L::splat(0); WAYS];
    for from in (0..most).step_by(16) {
        let mut c = [[L::splat(0); 16]; WAYS];
        for i in 0..WAYS {
            c[i] = transpose::<L, 1, true>(text.add(from), b.starts.as_ptr().add(i * L::N));
        }
        // Whether to look at the lengths is decided outside of the loop, so
        // that the compiler makes two.
        if from + 16 <= least {
            for x in 0..16 {
                for i in 0..WAYS {
                    // Beyond the last row anything may match, as counts only
                    // grow and still fit into a byte.
                    let want = L::lookup64(&e.want, e.rows, done[i]);
                    done[i] = L::count(done[i], L::or_v(c[i][x], fold), want);
                }
            }
        } else {
            for x in 0..(most - from).min(16) {
                for i in 0..WAYS {
                    let len = L::load(len.as_ptr().add(i * L::N));
                    let inside = L::gt(len, L::splat((from + x) as u8));
                    let want = L::lookup64(&e.want, e.rows, done[i]);
                    let c = L::keep(inside, L::or_v(c[i][x], fold));
                    done[i] = L::count(done[i], c, want);
                }
            }
        }
    }
    let mut found = 0;
    for i in 0..WAYS {
        found |= L::bits(L::ge(done[i], L::splat(e.rows as u8))) << (i * L::N);
    }
    found
}

/// Buffers for `match_long` and `score_long`: one vector per column.
#[repr(C, align(64))]
pub struct Columns {
    /// First column where a lane can use each row: where the row matches if all
    /// characters are matched as early as possible.
    from: [u8; 64],
    /// The bytes that `Decode` takes.
    cur: Column,
    prev: Column,
    code: Column,
    /// Characters between this column and the one before.
    skipped: Column,
    /// All ones in lanes where that is zero.
    near: Column,
    /// What a match gains after a gap, plus 1.
    gain: Column,
    /// The same if it continues a run and the run's `first` is no higher.
    gain_near: Column,
    /// `first` of a new run.
    start: Column,
    /// The least `first` is for a run continued here, or `start` if nothing
    /// can continue here.
    strong: Column,
    /// If the current row matches in this column, its score if the match is
    /// taken: plus 1, or if it has a base, less that and 2. Zero if that is
    /// not possible, as the row before has no match yet.
    score: Column,
    /// `first` if the match is taken.
    first: Column,
}
type Column = [[u8; 64]; MAX_COLS + 1];
impl Default for Columns {
    fn default() -> Self {
        let z = [[0; 64]; MAX_COLS + 1];
        Columns {
            from: [0; 64],
            cur: z,
            prev: z,
            code: z,
            skipped: z,
            near: z,
            gain: z,
            gain_near: z,
            start: z,
            strong: z,
            score: z,
            first: z,
        }
    }
}
#[inline(always)]
unsafe fn get<L: Lanes>(c: &Column, x: usize) -> L::V {
    L::load(c.get_unchecked(x).as_ptr())
}
#[inline(always)]
unsafe fn put<L: Lanes>(c: &mut Column, x: usize, v: L::V) {
    L::store(c.get_unchecked_mut(x).as_mut_ptr(), v)
}

/// Finds the lanes that have the pattern's characters in order. `score_long`
/// needs what this leaves in `t` if `KEEP` is set.
#[inline(always)]
pub unsafe fn match_long<L: Lanes, D: Decode<L>, const KEEP: bool>(
    d: &D,
    o: &Order,
    text: Text,
    b: Batch,
    t: &mut Columns,
) -> u64 {
    let w = Widths::<L>::new(b);
    // Characters matched so far, and the most in any lane.
    let (mut done, mut most) = (L::splat(0), 0);
    for part in 0..w.most.div_ceil(16) {
        let n = (w.most - 16 * part).min(16);
        let (prev, cur) = Columns16::<L>::first_chars::<D>(text, b, part, n);
        for x in 0..n {
            let at = 16 * part + x;
            let c = w.within(at, d.code(cur[x]));
            // As in `sift`, too many do no harm.
            done = L::count(done, c, L::lookup64(&o.forth, o.rows, done));
            if KEEP {
                put::<L>(&mut t.cur, at, cur[x]);
                if D::PAIRS {
                    put::<L>(&mut t.prev, at, prev[x]);
                }
                put::<L>(&mut t.code, at, c);
                // The CPU guesses this right more often than not, and need not
                // wait for the count then.
                if most < o.rows && L::any(L::gt(done, L::splat(most as u8))) {
                    t.from[most & 63] = at as u8;
                    most += 1;
                }
            }
        }
    }
    L::bits(L::ge(done, L::splat(o.rows as u8)))
}

/// Added to `first` here: `RUN`, and 1 as scores are stored one higher so that
/// zero can stand for no match.
const RUN1: u8 = RUN + 1;

/// What the row before says about a match in column `x`, from its state after
/// column `x - 1`. Returns what is left of `gap` there.
#[inline(always)]
unsafe fn hand_on<L: Lanes, const BASED: bool>(
    t: &mut Columns,
    x: usize,
    gap: L::V,
    take: L::M,
    open: L::M,
    first: L::V,
) -> L::V {
    let diag = L::subs(gap, get::<L>(&t.skipped, x));
    let run = L::and_v(first, get::<L>(&t.near, x));
    let gain = L::max_or(take, get::<L>(&t.gain_near, x), run, get::<L>(&t.gain, x));
    let score =
        if BASED { L::subs(diag, L::sub(L::splat(GAIN + 3), gain)) } else { L::add(diag, gain) };
    put::<L>(&mut t.score, x, L::keep(open, score));
    let first = L::max_or(take, run, get::<L>(&t.strong, x), get::<L>(&t.start, x));
    put::<L>(&mut t.first, x, first);
    diag
}

/// Columns in which a row is evaluated.
struct Window {
    from: usize,
    /// End of those where a match of the row is of use.
    to: usize,
    /// End of those where a match of the next row is of use.
    to_next: usize,
}

/// One row but the first and last. `BASED` says whether this row's scores are
/// stored less a base, `NEXT_BASED` whether the next row's are.
#[inline(always)]
unsafe fn row<L: Lanes, const BASED: bool, const NEXT_BASED: bool>(
    t: &mut Columns,
    code: u8,
    w: Window,
) {
    let (code, one, three) = (L::splat(code), L::splat(1), L::splat(3));
    let (mut diag, mut open) = (L::splat(0), L::none());
    let (mut score, mut first) = (get::<L>(&t.score, w.from), get::<L>(&t.first, w.from));
    for x in w.from..w.to {
        let own = L::subs(diag, one);
        let hit = L::eq(get::<L>(&t.code, x), code);
        let (take, gap);
        if BASED {
            take = L::gt_and(hit, score, L::subs(own, three));
            gap = L::select(take, score, own);
        } else {
            take = L::gt_and(hit, score, own);
            gap = L::sub_or(take, score, three, own);
        }
        open = L::or(open, take);
        let next = (get::<L>(&t.score, x + 1), get::<L>(&t.first, x + 1));
        diag = hand_on::<L, NEXT_BASED>(t, x + 1, gap, take, open, first);
        (score, first) = next;
    }
    for x in w.to..w.to_next.saturating_sub(1) {
        let own = L::subs(diag, one);
        diag = hand_on::<L, NEXT_BASED>(t, x + 1, own, L::none(), open, first);
    }
}

/// Scores patterns of 2 to `MAX_ROWS` characters, one row after the other,
/// and each only where it can matter. All of the batch's items must match and
/// `match_long` have been called for it. See [`Bias`] for the scores.
#[inline(always)]
pub unsafe fn score_long<L: Lanes, D: Decode<L>>(
    d: &D,
    o: &Order,
    text: Text,
    b: Batch,
    t: &mut Columns,
    out: &mut [u8; 64],
) {
    let m = o.rows;
    let w = Widths::<L>::new(b);
    // The end of the columns where a lane can use each row: where the row
    // matches if all characters are matched as late as possible.
    let mut to = [0u8; 64];
    let (mut n, mut done) = (L::splat(0), 0);
    for x in (0..w.most).rev() {
        n = L::count(n, get::<L>(&t.code, x), L::lookup64(&o.back, m, n));
        if done < m && L::any(L::gt(n, L::splat(done as u8))) {
            done += 1;
            to[(m - done) & 63] = x as u8 + 1;
        }
    }
    debug_assert!(done == m);
    let from = t.from;

    let one = L::splat(1);
    let strong_of = strong_table::<L>(RUN1);
    let mut before = w.off;
    for part in 0..w.most.div_ceil(16) {
        let n = (w.most - 16 * part).min(16);
        let from = text.pos.add(16 * part);
        let pos = if n <= 8 {
            transpose::<L, 1, false>(from, b.starts.as_ptr())
        } else {
            transpose::<L, 1, true>(from, b.starts.as_ptr())
        };
        for x in 0..n {
            let at = 16 * part + x;
            let cur = get::<L>(&t.cur, at);
            let prev = if D::PAIRS { get::<L>(&t.prev, at) } else { cur };
            let mut bonus = d.bonus(cur, prev);
            if at == 0 {
                let start = L::eq(before, pos[0]);
                bonus = L::select(start, d.bonus_at_start(cur), bonus);
            }
            let skipped = L::sub(L::sub(pos[x], before), one);
            before = pos[x];
            let near = L::eq(skipped, L::splat(0));
            let gain = L::add(bonus, L::splat(RUN1 - 2));
            let gain_near = L::add(bonus, L::splat(RUN1));
            let start = L::max(gain_near, L::splat(RUN1 + CONSECUTIVE));
            put::<L>(&mut t.skipped, at, skipped);
            put::<L>(&mut t.near, at, L::keep(near, L::splat(255)));
            put::<L>(&mut t.gain, at, gain);
            put::<L>(&mut t.gain_near, at, L::select(near, gain_near, gain));
            put::<L>(&mut t.start, at, start);
            put::<L>(&mut t.strong, at, L::select(near, L::lookup(strong_of, bonus), start));
        }
    }

    let code = L::splat(d.row(0));
    let (mut diag, mut open) = (L::splat(0), L::none());
    for x in from[0] as usize..to[1] as usize - 1 {
        let hit = L::eq(get::<L>(&t.code, x), code);
        let gain = get::<L>(&t.gain, x);
        // 16 + 2 * bonus - 2
        let twice = L::sub(L::add(gain, gain), L::splat(2 * (RUN1 - 2) - 14));
        let gap = L::select(hit, twice, L::subs(diag, one));
        open = L::or(open, hit);
        let first = get::<L>(&t.start, x);
        diag = hand_on::<L, false>(t, x + 1, gap, hit, open, first);
    }
    for i in 1..m - 1 {
        let (from, to, to_next) = (from[i] as usize, to[i] as usize, to[i + 1] as usize);
        let (c, w) = (d.row(i), Window { from, to, to_next });
        if i + 1 < FULL_ROWS {
            row::<L, false, false>(t, c, w);
        } else if i < FULL_ROWS {
            row::<L, false, true>(t, c, w);
        } else {
            row::<L, true, true>(t, c, w);
        }
    }
    let code = L::splat(d.row(m - 1));
    let mut best = L::splat(0);
    for x in from[m - 1] as usize..to[m - 1] as usize {
        let hit = L::eq(get::<L>(&t.code, x), code);
        best = L::max_or(hit, best, get::<L>(&t.score, x), best);
    }
    if m <= FULL_ROWS {
        best = L::subs(best, one);
    }
    L::store(out.as_mut_ptr(), best);
}

/// Scores patterns of one character: the first match with a bonus of 8 or
/// more, or else the best one. Writes 0 for lanes that do not match.
#[inline(always)]
pub unsafe fn score_single<L: Lanes, D: Decode<L>>(
    d: &D,
    text: Text,
    b: Batch,
    out: &mut [u8; 64],
) {
    let w = Widths::<L>::new(b);
    let mut best = L::splat(0);
    for part in 0..w.most.div_ceil(16) {
        let n = (w.most - 16 * part).min(16);
        let (prev, cur) = Columns16::<L>::first_chars::<D>(text, b, part, n);
        for x in 0..n {
            let mut bonus = d.bonus(cur[x], prev[x]);
            if part + x == 0 {
                let pos = transpose::<L, 1, false>(text.pos, b.starts.as_ptr())[0];
                bonus = L::select(L::eq(w.off, pos), d.bonus_at_start(cur[0]), bonus);
            }
            let score = L::add(L::add(bonus, bonus), L::splat(SCORE_MATCH as u8));
            let score = w.within(16 * part + x, score);
            // Once the best is at a boundary it stays.
            let settled = L::gt(best, L::splat(31));
            best = L::select(settled, best, L::max(best, score));
        }
    }
    L::store(out.as_mut_ptr(), best);
}
