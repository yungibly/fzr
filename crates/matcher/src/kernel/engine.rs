//! Scores items in groups, one item per vector lane.
//!
//! Items of similar length are gathered into groups, whose text is
//! transposed: a vector then holds the same column of every item. A state
//! machine finds out which items contain the pattern as a subsequence. Where
//! many do not, those that do are gathered into groups again. The scoring
//! recurrence then runs down the columns, several pattern characters at a
//! time so that most intermediate results never leave the registers.
use super::plan::{Counts, Fold, MAX_PATTERN, Plan};
use super::simd::*;
use fzr_core::kernel::Hit;
use std::marker::PhantomData;

/// Items longer than this are matched only from their first to their last
/// possible match, and are not binned.
pub const SHORT: usize = 1024;
/// The columns that share one bound of the band.
const STEP: usize = 4;
/// Patterns up to this length are scored without storing anything.
const SMALL: usize = 4;
/// From this length on it pays to find out where each row can end.
const BOUND_ABOVE: usize = 7;

/// A long item, known to match.
#[derive(Clone, Copy)]
pub struct Row {
    /// Where the part to be matched starts in the chunk's text.
    pub off: u32,
    pub len: u32,
    /// The item's position in the chunk.
    pub item: u32,
    /// `Plan::before_class` of the character before that part.
    pub before: u8,
}

/// A byte per lane.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Line(pub [u8; 64]);

/// Items to be processed together, up to one per lane, or for fresh items one
/// per lane of `Simd::WAYS` vectors.
#[repr(C, align(64))]
#[derive(Clone)]
struct Group {
    off: [u32; MAX_LANES],
    len: [u32; MAX_LANES],
    item: [u32; MAX_LANES],
    n: usize,
    /// Bounds on the items' lengths.
    shortest: usize,
    longest: usize,
}

impl Group {
    const EMPTY: Group = Group {
        off: [0; MAX_LANES],
        len: [0; MAX_LANES],
        item: [0; MAX_LANES],
        n: 0,
        shortest: 0,
        longest: 0,
    };

    #[inline(always)]
    fn push(&mut self, off: u32, len: u32, item: u32) {
        let n = self.n % MAX_LANES;
        self.off[n] = off;
        self.len[n] = len;
        self.item[n] = item;
        self.n = n + 1;
    }
}

/// Groups by length: bin i holds lengths from `16 * i + 1` to `16 * i + 16`.
struct Bins(Vec<Group>);
impl Default for Bins {
    fn default() -> Self {
        let mut bins = vec![Group::EMPTY; SHORT / BLOCK];
        for (i, b) in bins.iter_mut().enumerate() {
            (b.shortest, b.longest) = (i * BLOCK + 1, (i + 1) * BLOCK);
        }
        Bins(bins)
    }
}

#[derive(Default)]
pub struct Buffers {
    /// Items that passed the prefilter.
    fresh: Bins,
    /// Items known to match.
    matching: Bins,
    /// Items too long for a bin, known to match.
    long: Vec<Row>,
    shared: Shared,
}

/// What processing a group leaves behind.
#[derive(Default)]
struct Shared {
    work: Work,
    out: Output,
    /// Items whose score is too low for 8-bit lanes to be sure of it.
    unsure: Vec<Row>,
}

/// Scores by item, 0 for no match.
#[derive(Default)]
struct Output {
    scores: Vec<u16>,
    /// Matches whose score may be 0.
    zeros: Vec<u64>,
}

#[derive(Default)]
struct Work {
    memory: Vec<Line>,
    won: Vec<u64>,
    /// The share of recent fresh items that matched, of 256.
    density: usize,
}

/// One vector per column in each array. Column -1 exists as well.
#[derive(Clone, Copy)]
struct Columns {
    raw: *mut u8,
    /// Case-folded text, save for what `Fold::Letters` leaves to its users.
    text: *mut u8,
    /// How many pattern characters each item has matched, in order, up to and
    /// including this column.
    state: *mut u8,
    /// Index into `Plan::bonus`.
    bonus: *mut u8,
    /// The latest row of the recurrence.
    run: *mut u8,
    won: *mut u64,
    /// Two vectors per column when scores are 16 bits wide.
    score: *mut u8,
}

impl Output {
    #[inline(always)]
    fn start(&mut self, items: usize) {
        self.scores.clear();
        self.scores.resize(items.next_multiple_of(64), 0);
        self.zeros.clear();
        self.zeros.resize(items.div_ceil(64), 0);
    }
    #[inline(always)]
    fn put<S: Simd>(&mut self, i: &Input, scores: &[u16; MAX_LANES]) {
        let items = &i.group.item[i.first..i.group.n];
        for (&i, &s) in items.iter().zip(&scores[..S::LANES]) {
            self.scores[i as usize] = s;
        }
    }
    #[inline(always)]
    unsafe fn hits<S: Simd>(&self, out: &mut Vec<Hit>) {
        out.reserve(self.scores.len());
        for (w, scores) in self.scores.chunks_exact(64).enumerate() {
            let scores: &[u16; 64] = scores.try_into().unwrap();
            // SAFETY: the caller vouches for S.
            let mut bits = unsafe { S::nonzero(scores) } | self.zeros[w];
            let hit = |i: usize| Hit { item: (w * 64 + i) as u32, score: scores[i] };
            let n = bits.count_ones() as usize;
            let free = &mut out.spare_capacity_mut()[..64];
            if n > 20 {
                let mut at = 0;
                for i in 0..64 {
                    free[at % 64].write(hit(i));
                    at += (bits >> i & 1) as usize;
                }
            } else {
                for slot in &mut free[..n] {
                    slot.write(hit(bits.trailing_zeros() as usize));
                    bits &= bits - 1;
                }
            }
            // SAFETY: both branches wrote the first `n` slots.
            unsafe { out.set_len(out.len() + n) };
        }
    }
}

impl Work {
    fn columns(&mut self, n: usize, lanes: usize) -> Columns {
        // One more column in front for each array, and whole blocks.
        let n = n.next_multiple_of(BLOCK) + 1;
        let lines = (n * lanes).div_ceil(64);
        if self.memory.len() < 7 * lines {
            self.memory.resize(7 * lines, Line([0; 64]));
        }
        if self.won.len() < n {
            self.won.resize(n, 0);
        }
        let base = self.memory.as_mut_ptr().cast::<u8>();
        // Within `memory`, whose length is ensured above.
        let array = |i: usize| base.wrapping_add(i * lines * 64 + lanes);
        Columns {
            raw: array(0),
            text: array(1),
            state: array(2),
            bonus: array(3),
            run: array(4),
            won: self.won.as_mut_ptr().wrapping_add(1),
            score: base.wrapping_add(5 * lines * 64 + 2 * lanes),
        }
    }
}

/// A group on its way through the engine.
struct Input<'a> {
    plan: &'a Plan,
    text: &'a [u8],
    group: &'a mut Group,
    /// The item in the first lane.
    first: usize,
    /// `Plan::before_class` of the character before each item.
    before: &'a Line,
}

impl Input<'_> {
    /// Lanes to spare repeat the last item.
    #[inline(always)]
    fn fill_up(&mut self, lanes: usize) {
        let g = &mut *self.group;
        for l in g.n..self.first + lanes {
            (g.off[l], g.len[l]) = (g.off[g.n - 1], g.len[g.n - 1]);
        }
    }

    /// Transposes the 16 columns from `at`. Those past an item's end are 255.
    /// `way` counts vectors from the first lane.
    #[inline(always)]
    unsafe fn block<S: Simd>(&self, at: usize, way: usize) -> [S::V; BLOCK] {
        // SAFETY: the caller vouches for S. Items shorter than `at + 16` by no
        // more than PAD are read into the padding that follows the text;
        // beyond that, reads are moved to where they stay inside of it.
        unsafe {
            let g = &*self.group;
            let first = if S::WAYS == 1 { 0 } else { self.first + way * S::LANES };
            let (off, len) = (&g.off[first..][..S::LANES], &g.len[first..][..S::LANES]);
            // What keeps the reads below in bounds, for spare lanes too.
            debug_assert!(off.iter().zip(len).all(|(&o, &l)| {
                (g.shortest..=g.longest).contains(&(l as usize))
                    && (o + l) as usize + fzr_core::PAD <= self.text.len()
            }));
            if at + BLOCK <= g.shortest {
                return S::transpose(self.text.as_ptr().add(at), off);
            }
            let mut cols = if at + BLOCK <= g.shortest + fzr_core::PAD {
                S::transpose(self.text.as_ptr().add(at), off)
            } else {
                let last = self.text.len() - BLOCK;
                let mut moved = [0; MAX_LANES];
                for (to, &o) in moved.iter_mut().zip(off) {
                    *to = (o as usize + at).min(last) as u32;
                }
                S::transpose(self.text.as_ptr(), &moved)
            };
            let mut left = Line([0; 64]);
            for (left, len) in left.0.iter_mut().zip(len) {
                *left = len.saturating_sub(at as u32).min(BLOCK as u32) as u8;
            }
            let left = S::load(left.0.as_ptr());
            for (c, col) in cols.iter_mut().enumerate() {
                *col = S::select(S::gt(left, S::splat(c as u8)), *col, S::splat(255));
            }
            cols
        }
    }

    /// Bit i is set if lane i has an item of its own, of any vector.
    #[inline(always)]
    fn lanes(&self) -> u64 {
        u64::MAX >> (64 - (self.group.n - self.first))
    }
}

/// Tables in registers.
struct Lookups<S: Simd> {
    classes: (S::V, S::V),
    before: S::V,
    after: S::V,
    bonus: S::V,
    x: S::V,
    y: S::V,
}

impl<S: Simd> Lookups<S> {
    #[inline(always)]
    unsafe fn new(p: &Plan) -> Self {
        // SAFETY: the caller vouches for S.
        unsafe {
            let [x, y] = S::run_columns(&p.run);
            Lookups {
                classes: (S::table(&p.classes.0), S::table(&p.classes.1)),
                before: S::table(&p.before),
                after: S::table(&p.after),
                bonus: S::table(&p.bonus),
                x: S::table(x),
                y: S::table(y),
            }
        }
    }
    /// The index of the bonus of a column, given what came `before` it.
    /// Replaces that with what the next column needs.
    #[inline(always)]
    unsafe fn index(&self, before: &mut S::V, raw: S::V) -> S::V {
        // SAFETY: the caller vouches for S.
        unsafe {
            let class = S::and(S::lut_low(self.classes.0, raw), S::lut_high(self.classes.1, raw));
            let index = S::and(*before, S::lut(self.after, class));
            *before = S::lut(self.before, class);
            index
        }
    }
    #[inline(always)]
    unsafe fn bonus(&self, index: S::V) -> Bonus<S::V> {
        // SAFETY: the caller vouches for S.
        unsafe {
            Bonus {
                own: S::lut(self.bonus, index),
                x: S::lut(self.x, index),
                y: S::lut(self.y, index),
            }
        }
    }
}

#[inline(always)]
unsafe fn folded<S: Simd>(p: &Plan, raw: S::V) -> S::V {
    // SAFETY: the caller vouches for S.
    unsafe {
        let t = match p.fold {
            Fold::Letters => return S::or(raw, S::splat(32)),
            Fold::Yes => S::lowercase(raw),
            Fold::No => raw,
        };
        if p.hide_nul { S::max(t, S::splat(1)) } else { t }
    }
}

/// A walk along the text that takes each pattern character where it first can.
/// Its state is the number of characters taken plus `Simd::INDEX_BIAS`. T is
/// what [`tables`] gives for the pattern.
struct Walk<'a, S: Simd, const T: usize> {
    /// `Plan::forward` or `Plan::backward`.
    tables: &'a [[u8; 16]],
    one: S::V,
    /// The state in which all characters are taken.
    end: S::V,
}

/// 1 or 2 if so many tables hold the pattern's characters and at least one
/// byte that is not in the text, 3 for others. A pattern of 16 needs no such
/// byte: `Simd::lut` gives 0 after the first table.
fn tables(p: &Plan) -> usize {
    match p.pattern.len() {
        ..=16 => 1,
        17..=31 => 2,
        _ => 3,
    }
}

impl<'a, S: Simd, const T: usize> Walk<'a, S, T> {
    /// The walk and its first state.
    #[inline(always)]
    unsafe fn new(p: &Plan, tables: &'a [[u8; 16]]) -> (Self, S::V) {
        // SAFETY: the caller vouches for S.
        unsafe {
            let end = S::splat(S::INDEX_BIAS + p.pattern.len() as u8);
            (Walk { tables, one: S::one(), end }, S::splat(S::INDEX_BIAS))
        }
    }
    #[inline(always)]
    unsafe fn next(&self, state: S::V, text: S::V) -> S::V {
        // SAFETY: the caller vouches for S.
        unsafe {
            let mut c = S::lut(S::table(&self.tables[0]), state);
            if T == 2 {
                // From one table to the next, INDEX_BIAS makes bit 7 change.
                let by = if S::INDEX_BIAS == 0 { 16 } else { 128 };
                let i = S::sub(state, S::splat(by));
                c = S::or(c, S::lut(S::table(&self.tables[1]), i));
            } else if T > 2 {
                let taken = Self::taken(state);
                for (k, table) in self.tables.iter().enumerate().skip(1) {
                    let first = 16 * k as u8;
                    let i = S::sub(state, S::splat(first));
                    let here = S::gt(taken, S::splat(first - 1));
                    c = S::select(here, S::lut(S::table(table), i), c);
                }
            }
            S::inc_equal(state, c, text, self.one)
        }
    }
    #[inline(always)]
    unsafe fn taken(state: S::V) -> S::V {
        // SAFETY: the caller vouches for S.
        unsafe { S::sub(state, S::splat(S::INDEX_BIAS)) }
    }
}

/// Runs `$f` compiled for the plan's `tables`.
macro_rules! by_tables {
    ($plan:expr, $f:ident($($arg:expr),*)) => {
        match tables($plan) {
            1 => $f::<S, 1>($($arg),*),
            2 => $f::<S, 2>($($arg),*),
            _ => $f::<S, 3>($($arg),*),
        }
    };
}

/// Finds the lanes that match. With `KEEP`, fills `raw`, `text` and `state`.
#[inline(always)]
unsafe fn scan<S: Simd, const T: usize, const KEEP: bool>(i: &Input, c: Option<&Columns>) -> u64 {
    // SAFETY: the caller vouches for S and made `c` for this group.
    unsafe {
        let p = i.plan;
        let (walk, mut state) = Walk::<S, T>::new(p, &p.forward);
        for at in (0..i.group.longest).step_by(BLOCK) {
            let raw = i.block::<S>(at, 0);
            for (k, &raw) in raw.iter().enumerate() {
                let t = folded::<S>(p, raw);
                state = walk.next(state, t);
                if let (true, Some(c)) = (KEEP, c) {
                    let j = (at + k) * S::LANES;
                    S::store(c.raw.add(j), raw);
                    S::store(c.text.add(j), t);
                    S::store(c.state.add(j), Walk::<S, T>::taken(state));
                }
            }
        }
        S::bits(S::eq(state, walk.end)) & i.lanes()
    }
}

#[inline(always)]
unsafe fn fill<S: Simd, const T: usize>(i: &Input, c: &Columns) -> u64 {
    // SAFETY: as in `scan`.
    unsafe { scan::<S, T, true>(i, Some(c)) }
}

/// Finds the lanes that match among those of `Simd::WAYS` vectors.
#[inline(always)]
unsafe fn sift<S: Simd, const T: usize>(i: &Input) -> u64 {
    const { assert!(S::WAYS == 1 || S::WAYS == 4) };
    // SAFETY: the caller vouches for S.
    unsafe {
        if S::WAYS == 1 {
            return scan::<S, T, false>(i, None);
        }
        let p = i.plan;
        let (walk, start) = Walk::<S, T>::new(p, &p.forward);
        let mut state = [start; 4];
        for at in (0..i.group.longest).step_by(BLOCK) {
            let raw = [
                i.block::<S>(at, 0),
                i.block::<S>(at, 1),
                i.block::<S>(at, 2),
                i.block::<S>(at, 3),
            ];
            for c in 0..BLOCK {
                for (state, raw) in state.iter_mut().zip(&raw) {
                    *state = walk.next(*state, folded::<S>(p, raw[c]));
                }
            }
        }
        let mut found = 0;
        for (way, &state) in state.iter().enumerate() {
            found |= S::bits(S::eq(state, walk.end)) << (way * S::LANES);
        }
        found & i.lanes()
    }
}

/// The columns `[low, high)` of each row that can be part of a match.
struct Band {
    low: [u16; MAX_PATTERN],
    high: [u16; MAX_PATTERN],
}

/// Finds the band for the items in `lanes`, all of which match.
#[inline(always)]
unsafe fn band<S: Simd, const T: usize>(i: &Input, c: &Columns, lanes: S::V) -> Band {
    // SAFETY: the caller vouches for S and `scan` filled `c`.
    unsafe {
        let m = i.plan.pattern.len();
        let columns = i.group.longest.next_multiple_of(BLOCK);
        let mut band = Band { low: [0; _], high: [columns as u16; _] };
        let (mut j, mut row) = (0, 0);
        while row < m {
            let state = S::load(c.state.add((j + STEP - 1) * S::LANES));
            let most = S::largest(S::and(state, lanes)) as usize;
            while row < most {
                band.low[row] = j as u16;
                row += 1;
            }
            j += STEP;
        }
        if m < BOUND_ABOVE {
            return band;
        }
        let (walk, mut state) = Walk::<S, T>::new(i.plan, &i.plan.backward);
        let mut left = 0;
        let mut j = columns;
        while left < m {
            for _ in 0..STEP {
                j -= 1;
                let t = S::load(c.text.add(j * S::LANES));
                state = walk.next(state, t);
            }
            let taken = Walk::<S, T>::taken(state);
            let most = S::largest(S::and(taken, lanes)) as usize;
            while left < most {
                // The last `left + 1` characters fit in from some column in
                // `j..j + STEP`. The row before those needs no column from
                // there on.
                left += 1;
                if left == 1 {
                    band.high[m - 1] = (j + STEP) as u16;
                }
                if left < m {
                    band.high[m - 1 - left] = (j + STEP - 1) as u16;
                }
            }
        }
        band
    }
}

/// How the recurrence holds its scores.
pub trait Score<S: Simd> {
    type H: Copy;
    const WIDE: bool;
    unsafe fn zero() -> Self::H;
    unsafe fn load(p: *const u8, j: usize) -> Self::H;
    unsafe fn store(p: *mut u8, j: usize, h: Self::H);
    unsafe fn max(a: Self::H, b: Self::H) -> Self::H;
    unsafe fn lower(h: Self::H, by: S::V) -> Self::H;
    unsafe fn add(h: Self::H, bonus: S::V) -> Self::H;
    unsafe fn settle(eq: S::M, s: Self::H, gap: Self::H) -> (Self::H, S::M, Self::H);
    /// `settle` where the match wins over any gap.
    unsafe fn first(eq: S::M, s: S::V, gap: Self::H) -> (Self::H, Self::H);
    unsafe fn read(h: Self::H, out: &mut [u16; MAX_LANES]);
}

pub struct Narrow;
// SAFETY (all blocks): the caller vouches for S and the columns.
impl<S: Simd> Score<S> for Narrow {
    type H = S::V;
    const WIDE: bool = false;
    #[inline(always)]
    unsafe fn zero() -> S::V {
        unsafe { S::splat(0) }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8, j: usize) -> S::V {
        unsafe { S::load(p.add(j * S::LANES)) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, j: usize, h: S::V) {
        unsafe { S::store(p.add(j * S::LANES), h) }
    }
    #[inline(always)]
    unsafe fn max(a: S::V, b: S::V) -> S::V {
        unsafe { S::max(a, b) }
    }
    #[inline(always)]
    unsafe fn lower(h: S::V, by: S::V) -> S::V {
        unsafe { S::subs(h, by) }
    }
    #[inline(always)]
    unsafe fn add(h: S::V, bonus: S::V) -> S::V {
        unsafe { S::add(h, bonus) }
    }
    #[inline(always)]
    unsafe fn settle(eq: S::M, s: S::V, gap: S::V) -> (S::V, S::M, S::V) {
        unsafe { S::settle(eq, s, gap) }
    }
    #[inline(always)]
    unsafe fn first(eq: S::M, s: S::V, gap: S::V) -> (S::V, S::V) {
        unsafe {
            let h = S::select(eq, s, gap);
            (h, S::subs(h, S::select(eq, S::splat(3), S::splat(1))))
        }
    }
    #[inline(always)]
    unsafe fn read(h: S::V, out: &mut [u16; MAX_LANES]) {
        unsafe {
            let mut b = Line([0; 64]);
            S::store(b.0.as_mut_ptr(), h);
            for (o, &b) in out.iter_mut().zip(&b.0[..S::LANES]) {
                *o = u16::from(b);
            }
        }
    }
}

struct Wide;
// SAFETY (all blocks): the caller vouches for S and the columns.
impl<S: Simd> Score<S> for Wide {
    type H = [S::V; 2];
    const WIDE: bool = true;
    #[inline(always)]
    unsafe fn zero() -> [S::V; 2] {
        unsafe { [S::splat(0); 2] }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8, j: usize) -> [S::V; 2] {
        unsafe {
            let p = p.add(2 * j * S::LANES);
            [S::load(p), S::load(p.add(S::LANES))]
        }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, j: usize, h: [S::V; 2]) {
        unsafe {
            let p = p.add(2 * j * S::LANES);
            S::store(p, h[0]);
            S::store(p.add(S::LANES), h[1]);
        }
    }
    #[inline(always)]
    unsafe fn max(a: [S::V; 2], b: [S::V; 2]) -> [S::V; 2] {
        unsafe { S::max_wide(a, b) }
    }
    #[inline(always)]
    unsafe fn lower(h: [S::V; 2], _: S::V) -> [S::V; 2] {
        h
    }
    #[inline(always)]
    unsafe fn add(h: [S::V; 2], bonus: S::V) -> [S::V; 2] {
        unsafe { S::add_wide(h, bonus) }
    }
    #[inline(always)]
    unsafe fn settle(eq: S::M, s: [S::V; 2], gap: [S::V; 2]) -> ([S::V; 2], S::M, [S::V; 2]) {
        unsafe { S::settle_wide(eq, s, gap) }
    }
    #[inline(always)]
    unsafe fn first(eq: S::M, s: S::V, gap: [S::V; 2]) -> ([S::V; 2], [S::V; 2]) {
        unsafe {
            // `settle` agrees once the gap is cleared where the match wins.
            // Row 0 scores at most 36, so its gaps fit in the low byte.
            let zero = [S::splat(0); 2];
            let clear = S::add_wide(zero, S::select(eq, S::splat(0), S::splat(255)));
            let gap = [S::and(gap[0], clear[0]), S::and(gap[1], clear[1])];
            let (h, _, next) = S::settle_wide(eq, S::add_wide(zero, s), gap);
            (h, next)
        }
    }
    #[inline(always)]
    unsafe fn read(h: [S::V; 2], out: &mut [u16; MAX_LANES]) {
        unsafe { S::read_wide(h, out) }
    }
}

/// With 8-bit scores, row i holds the true score less `base(i)`, saturating
/// at 0, so that its greatest possible score just fits.
///
/// Saturation makes low scores wrong, but never by lifting them past
/// `UNSURE`: a match adds at most 26 to the previous row's true score, which
/// is what the base grows by, so a value that rests on a saturated one stays
/// at 26 or below, and so does the true value it stands for. Any higher value
/// beat only values it was right to beat, hence is exact.
fn base(row: usize) -> usize {
    (26 * (row + 1) + 10).saturating_sub(255)
}
const UNSURE: u16 = 26;

/// R rows of the recurrence, with the cells of the latest column.
pub struct Rows<S: Simd, H: Score<S>, const R: usize> {
    pub gap: [H::H; R],
    pub score: [H::H; R],
    pub run: [S::Run; R],
}

impl<S: Simd, H: Score<S>, const R: usize> Rows<S, H, R> {
    #[inline(always)]
    pub unsafe fn new(b: Bonus<S::V>) -> Self {
        // SAFETY: the caller vouches for S.
        unsafe {
            let nowhere = S::eq(S::splat(0), S::splat(1));
            Rows { gap: [H::zero(); R], score: [H::zero(); R], run: [S::run_start(nowhere, b); R] }
        }
    }
    /// The next column of row r, where the text equals the pattern in the
    /// lanes of `eq`. `above` is the cell diagonally before it. Rows must be
    /// updated from the last to the first.
    #[inline(always)]
    pub unsafe fn step(
        &mut self,
        r: usize,
        eq: S::M,
        b: Bonus<S::V>,
        above: (H::H, S::Run),
        lower: Option<S::V>,
    ) {
        // SAFETY: the caller vouches for S.
        unsafe {
            let from = if let Some(by) = lower { H::lower(above.0, by) } else { above.0 };
            let s = H::add(from, S::run_bonus(above.1, b));
            let (h, won, gap) = H::settle(eq, s, self.gap[r]);
            self.gap[r] = gap;
            self.score[r] = h;
            self.run[r] = S::run_extend(above.1, won, b);
        }
    }
    /// The next column of row 0 if that is the pattern's first character.
    #[inline(always)]
    pub unsafe fn step_first(&mut self, eq: S::M, b: Bonus<S::V>) {
        // SAFETY: the caller vouches for S.
        unsafe {
            let s = S::add(b.own, S::sub(b.own, S::splat(16)));
            (self.score[0], self.gap[0]) = H::first(eq, s, self.gap[0]);
            self.run[0] = S::run_start(eq, b);
        }
    }
}

/// Runs rows `row..row + R` over their band, updating the arrays in place.
/// The FIRST pass also fills `bonus`.
///
/// All rows cover the union of their bands. Cells outside a row's own band
/// may hold stale values, but nothing that counts depends on them: to the
/// left, `state` rules out matches; to the right, no match can follow.
#[inline(always)]
unsafe fn pass<
    S: Simd,
    H: Score<S>,
    const R: usize,
    const FIRST: bool,
    const LAST: bool,
    const LOWER: bool,
>(
    i: &Input,
    k: &Lookups<S>,
    c: &Columns,
    band: &Band,
    row: usize,
) -> H::H {
    // SAFETY: the caller vouches for S and filled `c` over the whole band.
    unsafe {
        let p = i.plan;
        let (low, high) = (band.low[row] as usize, band.high[row + R - 1] as usize);
        let mut chars = [S::splat(0); R];
        let mut numbers = [S::splat(0); R];
        let mut lower = [None; R];
        for r in 0..R {
            chars[r] = S::splat(p.pattern[row + r]);
            numbers[r] = S::splat((row + r) as u8);
            if LOWER {
                lower[r] = Some(S::splat((base(row + r) - base(row + r - 1)) as u8));
            }
        }
        let fold = S::splat(if p.fold == Fold::Letters { 32 } else { 0 });
        let mut rows = Rows::<S, H, R>::new(k.bonus(S::splat(0)));
        let mut best = H::zero();
        let mut above = (H::zero(), rows.run[0]);
        let mut before = S::load(i.before.0.as_ptr());
        if FIRST {
            if low > 0 {
                k.index(&mut before, S::load(c.raw.add((low - 1) * S::LANES)));
            }
        } else {
            let back = |n: usize| (low * n) as isize - n as isize;
            let score = c.score.offset(back(size_of::<H::H>()));
            above = (
                H::load(score, 0),
                S::run_load(c.run.offset(back(S::LANES)), c.won.offset(back(1))),
            );
        }
        for j in low..high {
            let at = j * S::LANES;
            let t = S::or(S::load(c.text.add(at)), fold);
            let state = S::load(c.state.add(at));
            let index = if FIRST {
                let index = k.index(&mut before, S::load(c.raw.add(at)));
                S::store(c.bonus.add(at), index);
                index
            } else {
                S::load(c.bonus.add(at))
            };
            let b = k.bonus(index);
            for r in (1..R).rev() {
                let eq = S::eq_and_gt(t, chars[r], state, numbers[r]);
                rows.step(r, eq, b, (rows.score[r - 1], rows.run[r - 1]), lower[r]);
            }
            if FIRST {
                rows.step_first(S::eq(t, chars[0]), b);
            } else {
                let eq = S::eq_and_gt(t, chars[0], state, numbers[0]);
                rows.step(0, eq, b, above, lower[0]);
                above = (H::load(c.score, j), S::run_load(c.run.add(at), c.won.add(j)));
            }
            if LAST {
                best = H::max(best, rows.score[R - 1]);
            } else {
                H::store(c.score, j, rows.score[R - 1]);
                S::run_store(c.run.add(at), c.won.add(j), rows.run[R - 1]);
            }
        }
        if FIRST {
            // Later rows reach further.
            for j in high..band.high[p.pattern.len() - 1] as usize {
                let raw = S::load(c.raw.add(j * S::LANES));
                S::store(c.bonus.add(j * S::LANES), k.index(&mut before, raw));
            }
        }
        best
    }
}

/// Runs the recurrence and gives each lane's best score, less `base` unless
/// H is `Wide`. The pattern is longer than `SMALL`.
#[inline(always)]
unsafe fn recurrence<S: Simd, H: Score<S>>(
    i: &Input,
    c: &Columns,
    band: &Band,
) -> [u16; MAX_LANES] {
    // SAFETY: the caller vouches for S and filled `c`.
    unsafe {
        let m = i.plan.pattern.len();
        let k = Lookups::<S>::new(i.plan);
        // The odd rows out go first, where they cost least.
        let mut row = (m - 1) % S::ROWS + 1;
        match row {
            1 => pass::<S, H, 1, true, false, false>(i, &k, c, band, 0),
            2 => pass::<S, H, 2, true, false, false>(i, &k, c, band, 0),
            3 => pass::<S, H, 3, true, false, false>(i, &k, c, band, 0),
            _ => pass::<S, H, 4, true, false, false>(i, &k, c, band, 0),
        };
        let mut best = H::zero();
        while row < m {
            let next = row + S::ROWS;
            let lower = !H::WIDE && base(next - 1) > 0;
            macro_rules! pass {
                ($r:literal) => {
                    match (lower, next == m) {
                        (false, false) => {
                            pass::<S, H, $r, false, false, false>(i, &k, c, band, row)
                        }
                        (false, true) => pass::<S, H, $r, false, true, false>(i, &k, c, band, row),
                        (true, false) => pass::<S, H, $r, false, false, true>(i, &k, c, band, row),
                        (true, true) => pass::<S, H, $r, false, true, true>(i, &k, c, band, row),
                    }
                };
            }
            best = if S::ROWS == 2 { pass!(2) } else { pass!(4) };
            row = next;
        }
        let mut out = [0; MAX_LANES];
        H::read(best, &mut out);
        out
    }
}

/// Scores a pattern of M characters, 0 for no match.
#[inline(always)]
unsafe fn small<S: Simd, const M: usize>(i: &Input) -> [u16; MAX_LANES] {
    // SAFETY: the caller vouches for S.
    unsafe {
        let p = i.plan;
        let k = Lookups::<S>::new(p);
        let mut chars = [S::splat(0); M];
        for (v, &c) in chars.iter_mut().zip(&p.pattern) {
            *v = S::splat(c);
        }
        let mut rows = Rows::<S, Narrow, M>::new(k.bonus(S::splat(0)));
        // The lanes in which each row has a match.
        let mut begun = [S::eq(S::splat(0), S::splat(1)); M];
        let mut best = S::splat(0);
        let mut before = S::load(i.before.0.as_ptr());
        for at in (0..i.group.longest).step_by(BLOCK) {
            for raw in i.block::<S>(at, 0) {
                let t = folded::<S>(p, raw);
                let b = k.bonus(k.index(&mut before, raw));
                for r in (1..M).rev() {
                    let eq = S::eq_in(begun[r - 1], t, chars[r]);
                    begun[r] = S::either(begun[r], eq);
                    rows.step(r, eq, b, (rows.score[r - 1], rows.run[r - 1]), None);
                }
                let eq = S::eq(t, chars[0]);
                begun[0] = S::either(begun[0], eq);
                rows.step_first(eq, b);
                best = S::max(best, rows.score[M - 1]);
            }
        }
        let mut out = [0; MAX_LANES];
        <Narrow as Score<S>>::read(best, &mut out);
        out
    }
}

/// Scores a pattern of one character, 0 for no match.
#[inline(always)]
unsafe fn single<S: Simd, const LAST: bool>(i: &Input) -> [u16; MAX_LANES] {
    // SAFETY: the caller vouches for S.
    unsafe {
        let p = i.plan;
        let k = Lookups::<S>::new(p);
        let chr = S::splat(p.pattern[0]);
        let (decided, restart) = (S::splat(p.counts.decided()), S::splat(p.counts.restart()));
        let mut before = S::load(i.before.0.as_ptr());
        let mut best = S::splat(0);
        for at in (0..i.group.longest).step_by(BLOCK) {
            for raw in i.block::<S>(at, 0) {
                let own = S::lut(k.bonus, k.index(&mut before, raw));
                let eq = S::eq_and_gt(folded::<S>(p, raw), chr, decided, best);
                if LAST {
                    let eq = S::eq_in(eq, S::max(own, restart), own);
                    best = S::select(eq, S::splat(0), best);
                }
                best = S::max(best, S::keep(eq, own));
            }
            if S::bits(S::gt(decided, best)) & i.lanes() == 0 {
                break;
            }
        }
        // 16 + bonus becomes 16 + 2 * bonus, and 0 stays 0.
        let score = S::add(best, S::subs(best, S::splat(16)));
        let mut out = [0; MAX_LANES];
        <Narrow as Score<S>>::read(score, &mut out);
        out
    }
}

/// The share of matches among fresh items, of 256, that makes up for the lanes
/// lost to others.
fn enough(m: usize) -> usize {
    match m {
        1 => 0,
        ..=SMALL => 140,
        _ => 190,
    }
}

/// Finds the items that match in a group for all of `Simd::WAYS` vectors.
struct Sift<'a, S> {
    input: Input<'a>,
    s: PhantomData<S>,
}

impl<S: Simd> Task for Sift<'_, S> {
    type Out = u64;
    #[inline(always)]
    unsafe fn run(mut self) -> u64 {
        self.input.fill_up(S::LANES * S::WAYS);
        // SAFETY: the caller vouches for S.
        unsafe { by_tables!(self.input.plan, sift(&self.input)) }
    }
}

// The ways to score a group are functions of their own. Without optimisation,
// one that has all of them inlined needs more stack than a thread has.

struct Single<'a, 'i, S, const LAST: bool>(&'a Input<'i>, PhantomData<S>);
impl<S: Simd, const LAST: bool> Task for Single<'_, '_, S, LAST> {
    type Out = [u16; MAX_LANES];
    #[inline(always)]
    unsafe fn run(self) -> [u16; MAX_LANES] {
        // SAFETY: the caller vouches for S.
        unsafe { single::<S, LAST>(self.0) }
    }
}

struct Small<'a, 'i, S, const M: usize>(&'a Input<'i>, PhantomData<S>);
impl<S: Simd, const M: usize> Task for Small<'_, '_, S, M> {
    type Out = [u16; MAX_LANES];
    #[inline(always)]
    unsafe fn run(self) -> [u16; MAX_LANES] {
        // SAFETY: the caller vouches for S.
        unsafe { small::<S, M>(self.0) }
    }
}

struct Banded<'a, 'i, S, H>(&'a Input<'i>, &'a Columns, &'a Band, PhantomData<(S, H)>);
impl<S: Simd, H: Score<S>> Task for Banded<'_, '_, S, H> {
    type Out = [u16; MAX_LANES];
    #[inline(always)]
    unsafe fn run(self) -> [u16; MAX_LANES] {
        // SAFETY: the caller vouches for S.
        unsafe { recurrence::<S, H>(self.0, self.1, self.2) }
    }
}

/// Scores a group, or one vector of it. FRESH items may not match; if few do,
/// those that do are left for another group.
struct Process<'a, S, const FRESH: bool> {
    input: Input<'a>,
    shared: &'a mut Shared,
    wide: bool,
    s: PhantomData<S>,
}

impl<S: Simd, const FRESH: bool> Task for Process<'_, S, FRESH> {
    /// Lanes that match but were not scored.
    type Out = u64;
    #[inline(always)]
    unsafe fn run(mut self) -> u64 {
        // SAFETY: the caller vouches for S.
        unsafe {
            self.input.fill_up(S::LANES);
            let i = &self.input;
            let Shared { work, out, unsure } = self.shared;
            let m = i.plan.pattern.len();
            if m == 1 {
                let scores = match i.plan.counts {
                    Counts::Last => S::enter(Single::<S, true>(i, PhantomData)),
                    _ => S::enter(Single::<S, false>(i, PhantomData)),
                };
                out.put::<S>(i, &scores);
                return 0;
            }
            if m <= SMALL {
                let scores = match m {
                    2 => S::enter(Small::<S, 2>(i, PhantomData)),
                    3 => S::enter(Small::<S, 3>(i, PhantomData)),
                    _ => S::enter(Small::<S, 4>(i, PhantomData)),
                };
                if FRESH {
                    work.saw(S::LANES, S::nonzero(&scores) & i.lanes());
                }
                out.put::<S>(i, &scores);
                return 0;
            }
            let columns = work.columns(i.group.longest, S::LANES);
            let found = by_tables!(i.plan, fill(i, &columns));
            if FRESH {
                work.saw(S::LANES, found);
                if found.count_ones() as usize * 256 < S::LANES * enough(m) {
                    return found;
                }
            }
            let mut lanes = Line([0; 64]);
            for l in 0..S::LANES {
                lanes.0[l] = if found >> l & 1 == 1 { 255 } else { 0 };
            }
            let lanes = S::load(lanes.0.as_ptr());
            let band = by_tables!(i.plan, band(i, &columns, lanes));
            let (mut scores, base) = if self.wide {
                (S::enter(Banded::<S, Wide>(i, &columns, &band, PhantomData)), 0)
            } else {
                let task = Banded::<S, Narrow>(i, &columns, &band, PhantomData);
                (S::enter(task), base(m - 1) as u16)
            };
            let g = &*i.group;
            for (l, score) in scores[..S::LANES.min(g.n - i.first)].iter_mut().enumerate() {
                if found >> l & 1 == 0 {
                    *score = 0;
                } else if base > 0 && *score <= UNSURE {
                    let at = i.first + l;
                    let (off, len, item) = (g.off[at], g.len[at], g.item[at]);
                    unsure.push(Row { off, len, item, before: i.before.0[l] });
                } else {
                    *score += base;
                }
            }
            out.put::<S>(i, &scores);
            0
        }
    }
}

impl Work {
    /// Takes note of how many items of a group matched.
    #[inline(always)]
    fn saw(&mut self, lanes: usize, found: u64) {
        let share = found.count_ones() as usize * 256 / lanes;
        self.density = (self.density * 7 + share) / 8;
    }
}

/// Where items come from.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    plan: &'a Plan,
    text: &'a [u8],
    /// `Plan::before_class` of the character before each item.
    before: &'a Line,
}

/// Takes in a chunk's items one by one.
pub struct Engine<'a, S: Simd> {
    source: Source<'a>,
    b: &'a mut Buffers,
    s: PhantomData<S>,
}

// SAFETY (all blocks): whoever calls an unsafe method vouches for S.
impl<'a, S: Simd> Engine<'a, S> {
    /// `text` is a chunk's text with its padding.
    #[inline(always)]
    pub fn new(plan: &'a Plan, text: &'a [u8], items: usize, b: &'a mut Buffers) -> Self {
        assert!(text.len() >= fzr_core::PAD);
        b.shared.out.start(items);
        let before = &plan.before_item;
        Engine { source: Source { plan, text, before }, b, s: PhantomData }
    }

    /// Adds an item of 1 to `SHORT` bytes that may match.
    #[inline(always)]
    pub unsafe fn add(&mut self, off: u32, len: u32, item: u32) {
        let start = self.source.text.as_ptr().wrapping_add(off as usize);
        let bin = bin(len);
        let g = &mut self.b.fresh.0[bin];
        g.push(off, len, item);
        unsafe {
            S::prefetch(start);
            S::prefetch(start.wrapping_add(len as usize - 1));
            if g.n == S::LANES * S::WAYS {
                self.fresh(bin);
            }
        }
    }

    /// Adds an item that is known to match.
    pub fn add_long(&mut self, row: Row) {
        self.b.long.push(row);
    }

    /// Takes the score of an item that was dealt with elsewhere.
    pub fn put(&mut self, item: usize, score: u16) {
        let out = &mut self.b.shared.out;
        out.scores[item] = score;
        out.zeros[item / 64] |= 1 << (item % 64);
    }

    /// Scores what is left and lists the matches.
    #[inline(always)]
    pub unsafe fn finish(mut self, out: &mut Vec<Hit>) {
        unsafe {
            // Neighbouring bins now share groups.
            let mut rest = Group::EMPTY;
            for bin in 0..self.b.fresh.0.len() {
                while rest.take_from(&mut self.b.fresh.0[bin], S::LANES * S::WAYS) {
                    self.fresh_rest(&mut rest);
                }
            }
            if rest.n > 0 {
                self.fresh_rest(&mut rest);
            }
            for bin in &mut self.b.matching.0 {
                while rest.take_from(bin, S::LANES) {
                    self.source.process::<S, false>(&mut rest, 0, &mut self.b.shared, false);
                    rest.n = 0;
                }
            }
            if rest.n > 0 {
                self.source.process::<S, false>(&mut rest, 0, &mut self.b.shared, false);
            }
            let shared = &mut self.b.shared;
            self.source.rows::<S>(&mut self.b.long, shared, false);
            let mut unsure = std::mem::take(&mut shared.unsure);
            self.source.rows::<S>(&mut unsure, shared, true);
            shared.unsure = unsure;
            shared.out.hits::<S>(out);
        }
    }

    unsafe fn fresh(&mut self, bin: usize) {
        let Buffers { fresh, matching, shared, .. } = &mut *self.b;
        unsafe { self.source.fresh::<S>(&mut fresh.0[bin], matching, shared) }
    }

    unsafe fn fresh_rest(&mut self, g: &mut Group) {
        let Buffers { matching, shared, .. } = &mut *self.b;
        unsafe { self.source.fresh::<S>(g, matching, shared) }
    }
}

#[inline(always)]
fn bin(len: u32) -> usize {
    (len as usize - 1) / BLOCK % (SHORT / BLOCK)
}

impl Group {
    /// Moves items over until this group is full, which gives true, or `from`
    /// is empty. `from` holds longer items than any so far.
    fn take_from(&mut self, from: &mut Group, lanes: usize) -> bool {
        while from.n > 0 && self.n < lanes {
            if self.n == 0 {
                self.shortest = from.shortest;
            }
            self.longest = from.longest;
            from.n -= 1;
            self.push(from.off[from.n], from.len[from.n], from.item[from.n]);
        }
        self.n == lanes
    }
}

// SAFETY (all blocks): the caller vouches for S.
impl Source<'_> {
    #[inline(always)]
    unsafe fn process<S: Simd, const FRESH: bool>(
        self,
        group: &mut Group,
        first: usize,
        shared: &mut Shared,
        wide: bool,
    ) -> u64 {
        let Source { plan, text, before } = self;
        let input = Input { plan, text, group, first, before };
        unsafe { S::enter(Process::<S, FRESH> { input, shared, wide, s: PhantomData }) }
    }

    /// Processes and empties a group of fresh items.
    #[inline(always)]
    unsafe fn fresh<S: Simd>(self, g: &mut Group, matching: &mut Bins, shared: &mut Shared) {
        unsafe {
            if shared.work.density < enough(self.plan.pattern.len()) {
                let Source { plan, text, before } = self;
                let input = Input { plan, text, group: g, first: 0, before };
                let found = S::enter(Sift { input, s: PhantomData::<S> });
                shared.work.saw(S::LANES * S::WAYS, found);
                self.regroup::<S>(g, found, matching, shared);
            } else {
                for first in (0..g.n).step_by(S::LANES) {
                    let found = self.process::<S, true>(g, first, shared, false);
                    self.regroup::<S>(g, found << first, matching, shared);
                }
            }
        }
        g.n = 0;
    }

    /// Collects the lanes in `found` in the bins of matching items.
    #[inline(always)]
    unsafe fn regroup<S: Simd>(
        self,
        from: &Group,
        mut found: u64,
        matching: &mut Bins,
        shared: &mut Shared,
    ) {
        while found != 0 {
            let l = found.trailing_zeros() as usize;
            found &= found - 1;
            let g = &mut matching.0[bin(from.len[l])];
            g.push(from.off[l], from.len[l], from.item[l]);
            if g.n == S::LANES {
                unsafe { self.process::<S, false>(g, 0, shared, false) };
                g.n = 0;
            }
        }
    }

    #[inline(always)]
    unsafe fn rows<S: Simd>(self, rows: &mut Vec<Row>, shared: &mut Shared, wide: bool) {
        rows.sort_unstable_by_key(|r| r.len);
        for r in rows.chunks(S::LANES) {
            let mut g = Group::EMPTY;
            let mut before = Line([r[r.len() - 1].before; 64]);
            for (l, r) in r.iter().enumerate() {
                g.push(r.off, r.len, r.item);
                before.0[l] = r.before;
            }
            (g.shortest, g.longest) = (r[0].len as usize, r[r.len() - 1].len as usize);
            let source = Source { before: &before, ..self };
            unsafe { source.process::<S, false>(&mut g, 0, shared, wide) };
        }
        rows.clear();
    }
}
