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
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    /// `a - b`, or zero if that is negative.
    unsafe fn subs(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and_v(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or_v(a: Self::V, b: Self::V) -> Self::V;
    /// Entry of a table of 16 for each lane, which must be below 16.
    unsafe fn lookup(table: Self::V, i: Self::V) -> Self::V;
    /// Entry of a table of 64 for each lane, which must be below 64. `n` is
    /// the number of entries in use.
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: Self::V) -> Self::V;
    unsafe fn none() -> Self::M;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn ge(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn gt(a: Self::V, b: Self::V) -> Self::M;
    unsafe fn and(a: Self::M, b: Self::M) -> Self::M;
    unsafe fn or(a: Self::M, b: Self::M) -> Self::M;
    unsafe fn and_not(a: Self::M, b: Self::M) -> Self::M;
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
    /// `a + 1` where the mask is set, else `a`.
    unsafe fn count(a: Self::V, m: Self::M) -> Self::V;
    unsafe fn any(m: Self::M) -> bool;
    unsafe fn bits(m: Self::M) -> u64;
    /// Interleaves the low, and the high, 8 bytes of each 16.
    unsafe fn zip(a: Self::V, b: Self::V) -> (Self::V, Self::V);
}

/// Turns the bytes of a column into what the scoring needs.
pub trait Decode<L: Lanes>: Copy {
    /// Whether items carry a second byte per column.
    const PREV: bool;
    /// What `code` makes of the pattern's character in this row, never 0;
    /// for rows past the end, what it makes of no character.
    fn row(&self, row: usize) -> u8;
    unsafe fn code(&self, cur: L::V) -> L::V;
    unsafe fn bonus(&self, cur: L::V, prev: L::V) -> L::V;
    /// The bonus if `cur` is the first character of an item.
    unsafe fn bonus_at_start(&self, cur: L::V) -> L::V;
}

/// 16 columns of a batch.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Plane {
    pub cur: [u8; 1024],
    pub pos: [u8; 1024],
    pub prev: [u8; 1024],
}

#[repr(C, align(64))]
pub struct Batch {
    /// Columns of each item.
    pub cols: [u8; 64],
    /// The position that a character would have in `pos` if it were the
    /// first of its item.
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
    /// Appends a lane of another batch with no more planes.
    #[inline(always)]
    pub fn push_lane<const N: usize>(&mut self, from: &Batch, lane: usize) {
        let (a, b) = (place(lane, N), place(self.fill, N));
        for (from, to) in from.planes.iter().zip(&mut self.planes) {
            to.cur[b..b + 16].copy_from_slice(&from.cur[a..a + 16]);
            to.pos[b..b + 16].copy_from_slice(&from.pos[a..a + 16]);
            to.prev[b..b + 16].copy_from_slice(&from.prev[a..a + 16]);
        }
        self.cols[self.fill] = from.cols[lane];
        self.off[self.fill] = from.off[lane];
        self.item[self.fill] = from.item[lane];
        self.fill += 1;
    }
    fn widest(&self) -> usize {
        self.cols[..self.fill].iter().fold(0, |a, &c| a.max(c)) as usize
    }
}

/// Where the 16 columns of lane `i` lie in a plane, for vectors of `n` lanes:
/// such that `transpose` puts the lanes in order.
pub const fn place(i: usize, n: usize) -> usize {
    i % 16 * n + i / 16 * 16
}

/// Rows with the largest gain the scores of which always fit into a byte.
pub const FULL_ROWS: usize = 9;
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

/// Swaps rows and columns of each 16 by 16 square.
#[inline(always)]
unsafe fn transpose<L: Lanes>(p: *const u8) -> [L::V; 16] {
    unsafe {
        let mut v = [L::splat(0); 16];
        for i in 0..16 {
            v[i] = L::load(p.add(i * L::N));
        }
        // Four perfect shuffles of 256 bytes move the byte at (r, c) to (c, r).
        for _ in 0..4 {
            let mut t = v;
            for i in 0..8 {
                (t[2 * i], t[2 * i + 1]) = L::zip(v[i], v[i + 8]);
            }
            v = t;
        }
        v
    }
}

/// Maps bonuses of at least 8 to themselves plus `run`, others to zero.
#[inline(always)]
unsafe fn strong_table<L: Lanes>(run: u8) -> L::V {
    let t: [u8; 64] =
        std::array::from_fn(|b| if b % 16 >= 8 { (b % 16) as u8 + run } else { 0 });
    unsafe { L::load(t.as_ptr()) }
}

/// Scores patterns of `M >= 2` characters, all rows at once for one column
/// after the other. Fastest if the state of all rows fits into registers.
/// Writes the best score of each lane, or 0.
#[inline(always)]
pub unsafe fn score_short<L: Lanes, D: Decode<L>, const M: usize>(
    d: &D,
    b: &Batch,
    out: &mut [u8; 64],
) {
    const { assert!(M >= 2 && M <= FULL_ROWS) };
    unsafe {
        let s = |b: u8| L::splat(b);
        let widest = b.widest();
        let cols = L::load(b.cols.as_ptr());
        let mut code = [s(0); M];
        for i in 0..M {
            code[i] = s(d.row(i));
        }
        let (one, two) = (s(1), s(2));
        let strong_of = strong_table::<L>(RUN);
        let mut gap = [s(0); M];
        let mut first = [s(0); M];
        // Whether the row's match is in the previous column.
        let mut ran = [L::none(); M];
        // Whether the row has matched somewhere.
        let mut open = [L::none(); M];
        let mut best = s(0);
        let mut before = L::load(b.off.as_ptr());
        for (pi, plane) in b.planes.iter().enumerate() {
            let left = widest.saturating_sub(16 * pi).min(16);
            if left == 0 {
                break;
            }
            let curs = transpose::<L>(plane.cur.as_ptr());
            let poss = transpose::<L>(plane.pos.as_ptr());
            let prevs = if D::PREV { transpose::<L>(plane.prev.as_ptr()) } else { curs };
            for x in 0..left {
                let alive = L::ge(cols, s((16 * pi + x + 1) as u8));
                let c = L::keep(alive, d.code(curs[x]));
                let cur = curs[x];
                let mut bonus = d.bonus(cur, prevs[x]);
                let dist = L::sub(poss[x], before);
                if pi == 0 && x == 0 {
                    bonus = L::select(L::eq(before, poss[0]), d.bonus_at_start(cur), bonus);
                }
                before = poss[x];
                let skipped = L::sub(dist, one);
                let near = L::eq(dist, one);
                let b16 = L::add(bonus, s(RUN - 2));
                let b18 = L::add(bonus, s(RUN));
                let start = L::max(b18, s(RUN + CONSECUTIVE));
                let strong = L::lookup(strong_of, bonus);
                for i in (1..M).rev() {
                    let next = L::and(ran[i - 1], near);
                    let diag = L::subs(gap[i - 1], skipped);
                    let gain = L::max_or(next, b18, first[i - 1], b16);
                    let hit = L::eq_and(open[i - 1], c, code[i]);
                    let score = L::add(diag, gain);
                    if i == M - 1 {
                        best = L::max_or(hit, best, score, best);
                        continue;
                    }
                    let own = L::subs(gap[i], dist);
                    let take = L::ge_and(hit, score, own);
                    gap[i] = L::sub_or(take, score, two, own);
                    ran[i] = take;
                    open[i] = L::or(open[i], take);
                    first[i] = L::max_or(next, first[i - 1], strong, start);
                }
                let hit = L::eq(c, code[0]);
                let twice = L::add(L::add(bonus, bonus), s(RUN - 4));
                gap[0] = L::select(hit, twice, L::subs(gap[0], dist));
                ran[0] = hit;
                open[0] = L::or(open[0], hit);
                first[0] = start;
            }
        }
        L::store(out.as_mut_ptr(), best);
    }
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

/// Buffers for `match_long` and `score_long`: one vector per column.
#[repr(C, align(64))]
pub struct Columns {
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
    unsafe { L::load(c.get_unchecked(x).as_ptr()) }
}
#[inline(always)]
unsafe fn put<L: Lanes>(c: &mut Column, x: usize, v: L::V) {
    unsafe { L::store(c.get_unchecked_mut(x).as_mut_ptr(), v) }
}

/// Finds the lanes that have the pattern's characters in order.
#[inline(always)]
pub unsafe fn match_long<L: Lanes, D: Decode<L>>(
    d: &D,
    o: &Order,
    b: &Batch,
    t: &mut Columns,
) -> u64 {
    unsafe {
        let widest = b.widest();
        let cols = L::load(b.cols.as_ptr());
        // Characters matched so far.
        let mut n = L::splat(0);
        for (pi, plane) in b.planes.iter().enumerate() {
            let left = widest.saturating_sub(16 * pi).min(16);
            if left == 0 {
                break;
            }
            let curs = transpose::<L>(plane.cur.as_ptr());
            for x in 0..left {
                let at = 16 * pi + x;
                let c = L::keep(L::ge(cols, L::splat(at as u8 + 1)), d.code(curs[x]));
                put::<L>(&mut t.code, at, c);
                n = L::count(n, L::eq(c, L::lookup64(&o.forth, o.rows + 1, n)));
            }
        }
        L::bits(L::ge(n, L::splat(o.rows as u8)))
    }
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
    unsafe {
        let diag = L::subs(gap, get::<L>(&t.skipped, x));
        let run = L::and_v(first, get::<L>(&t.near, x));
        let gain = L::max_or(take, get::<L>(&t.gain_near, x), run, get::<L>(&t.gain, x));
        let score = if BASED {
            L::subs(diag, L::sub(L::splat(GAIN + 3), gain))
        } else {
            L::add(diag, gain)
        };
        put::<L>(&mut t.score, x, L::keep(open, score));
        let first = L::max_or(take, run, get::<L>(&t.strong, x), get::<L>(&t.start, x));
        put::<L>(&mut t.first, x, first);
        diag
    }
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
    unsafe {
        let s = |b: u8| L::splat(b);
        let (code, one, three) = (s(code), s(1), s(3));
        let (mut diag, mut open) = (s(0), L::none());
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
}

/// Scores patterns of 2 to `MAX_ROWS` characters, one row after the other,
/// and each only where it can matter. All of the batch's items must match and
/// `match_long` have been called for it. See [`Bias`] for the scores.
#[inline(always)]
pub unsafe fn score_long<L: Lanes, D: Decode<L>>(
    d: &D,
    o: &Order,
    b: &Batch,
    t: &mut Columns,
    out: &mut [u8; 64],
) {
    unsafe {
        let s = |b: u8| L::splat(b);
        let m = o.rows;
        let widest = b.widest();
        // The first and last column where a lane can use each row: where the
        // row matches if all characters are matched as early, and as late, as
        // possible.
        let (mut from, mut to) = ([0u8; 64], [0u8; 64]);
        let (mut n, mut done) = (s(0), 0);
        for x in 0..widest {
            n = L::count(n, L::eq(get::<L>(&t.code, x), L::lookup64(&o.forth, m + 1, n)));
            from[done & 63] = x as u8;
            done += L::any(L::ge(n, s(done as u8 + 1))) as usize;
        }
        debug_assert!(done == m);
        (n, done) = (s(0), 0);
        for x in (0..widest).rev() {
            n = L::count(n, L::eq(get::<L>(&t.code, x), L::lookup64(&o.back, m + 1, n)));
            to[(m + 63 - done) & 63] = x as u8 + 1;
            done += L::any(L::ge(n, s(done as u8 + 1))) as usize;
        }

        let one = s(1);
        let strong_of = strong_table::<L>(RUN1);
        let mut before = L::load(b.off.as_ptr());
        for (pi, plane) in b.planes.iter().enumerate() {
            let left = widest.saturating_sub(16 * pi).min(16);
            if left == 0 {
                break;
            }
            let curs = transpose::<L>(plane.cur.as_ptr());
            let poss = transpose::<L>(plane.pos.as_ptr());
            let prevs = if D::PREV { transpose::<L>(plane.prev.as_ptr()) } else { curs };
            for x in 0..left {
                let at = 16 * pi + x;
                let mut bonus = d.bonus(curs[x], prevs[x]);
                if at == 0 {
                    bonus = L::select(L::eq(before, poss[0]), d.bonus_at_start(curs[0]), bonus);
                }
                let skipped = L::sub(L::sub(poss[x], before), one);
                before = poss[x];
                let near = L::eq(skipped, s(0));
                let gain = L::add(bonus, s(RUN1 - 2));
                let gain_near = L::add(bonus, s(RUN1));
                let start = L::max(gain_near, s(RUN1 + CONSECUTIVE));
                put::<L>(&mut t.skipped, at, skipped);
                put::<L>(&mut t.near, at, L::keep(near, s(255)));
                put::<L>(&mut t.gain, at, gain);
                put::<L>(&mut t.gain_near, at, L::select(near, gain_near, gain));
                put::<L>(&mut t.start, at, start);
                put::<L>(&mut t.strong, at, L::select(near, L::lookup(strong_of, bonus), start));
            }
        }

        let code = s(d.row(0));
        let (mut diag, mut open) = (s(0), L::none());
        for x in from[0] as usize..to[1] as usize - 1 {
            let hit = L::eq(get::<L>(&t.code, x), code);
            let gain = get::<L>(&t.gain, x);
            // 16 + 2 * bonus - 2
            let twice = L::sub(L::add(gain, gain), s(2 * (RUN1 - 2) - 14));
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
        let code = s(d.row(m - 1));
        let mut best = s(0);
        for x in from[m - 1] as usize..to[m - 1] as usize {
            let hit = L::eq(get::<L>(&t.code, x), code);
            best = L::max_or(hit, best, get::<L>(&t.score, x), best);
        }
        if m <= FULL_ROWS {
            best = L::subs(best, one);
        }
        L::store(out.as_mut_ptr(), best);
    }
}

/// Scores patterns of one character: the first match with a bonus of 8 or
/// more, or else the best one. Writes 0 for lanes that do not match.
#[inline(always)]
pub unsafe fn score_single<L: Lanes, D: Decode<L>>(d: &D, b: &Batch, out: &mut [u8; 64]) {
    unsafe {
        let s = |b: u8| L::splat(b);
        let widest = b.widest();
        let cols = L::load(b.cols.as_ptr());
        let mut best = s(0);
        for (pi, plane) in b.planes.iter().enumerate() {
            let left = widest.saturating_sub(16 * pi).min(16);
            if left == 0 {
                break;
            }
            let curs = transpose::<L>(plane.cur.as_ptr());
            let prevs = if D::PREV { transpose::<L>(plane.prev.as_ptr()) } else { curs };
            for x in 0..left {
                let alive = L::ge(cols, s((16 * pi + x + 1) as u8));
                let mut bonus = d.bonus(curs[x], prevs[x]);
                if pi == 0 && x == 0 {
                    let pos = transpose::<L>(plane.pos.as_ptr())[0];
                    let start = L::eq(L::load(b.off.as_ptr()), pos);
                    bonus = L::select(start, d.bonus_at_start(curs[0]), bonus);
                }
                let score = L::add(L::add(bonus, bonus), s(16));
                let settled = L::ge(best, s(32));
                best = L::max_or(L::and_not(alive, settled), best, score, best);
            }
        }
        L::store(out.as_mut_ptr(), best);
    }
}
