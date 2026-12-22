//! Scores items in groups, one item per vector lane.
//!
//! A group's text is transposed, so that a vector holds the same column of
//! every item. A first pass finds out which items contain the pattern as a
//! subsequence; items that do not are dropped, and if they were many, the rest
//! are collected into new groups. The scoring recurrence then runs over the
//! band of cells that can be part of a match.
use crate::plan::{Fold, Plan};
use crate::simd::*;
use fzr_core::kernel::Hit;

/// Most columns a group may have.
pub const MAX_COLUMNS: usize = 8192;
/// The columns that share one bound of the band.
const STEP: usize = 4;

/// Part of an item to be matched.
#[derive(Clone, Copy, Default)]
pub struct Row {
    /// Where it starts in the chunk's text.
    pub off: u32,
    pub len: u32,
    /// The item's position in the chunk.
    pub item: u32,
    /// `Plan::before_class` of the character before it.
    pub before: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

#[derive(Default)]
pub struct Buffers {
    memory: Vec<Line>,
    won: Vec<u64>,
    /// Matching items from groups that had few of them.
    again: Vec<Row>,
    /// Items whose score is too low for 8-bit lanes to be sure of it.
    wide: Vec<Row>,
    pub scores: Vec<u16>,
    pub found: Vec<u64>,
}

/// One vector per column in each array.
#[derive(Clone, Copy)]
struct Columns {
    raw: *mut u8,
    text: *mut u8,
    /// How many pattern characters each item has matched, in order, up to and
    /// including this column.
    state: *mut u8,
    own: *mut u8,
    x: *mut u8,
    y: *mut u8,
    /// The latest row of the recurrence. Column -1 exists as well.
    run: *mut u8,
    won: *mut u64,
    /// Two vectors per column when scores are 16 bits wide.
    score: *mut u8,
}

struct Group {
    rows: [*const u8; MAX_LANES],
    len: [u32; MAX_LANES],
    before: Line,
    /// Length of the shortest and the longest row.
    shortest: usize,
    longest: usize,
    /// The last address from which 16 bytes can be read.
    end: *const u8,
    lanes: u64,
}

impl Buffers {
    pub fn start(&mut self, items: usize) {
        self.scores.resize(items.max(self.scores.len()), 0);
        self.found.clear();
        self.found.resize(items.div_ceil(64), 0);
    }

    pub fn hits(&self, out: &mut Vec<Hit>) {
        out.reserve(self.found.iter().map(|w| w.count_ones() as usize).sum());
        for (w, &bits) in self.found.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(Hit { item: i as u32, score: self.scores[i] });
            }
        }
    }

    fn columns(&mut self, n: usize, lanes: usize) -> Columns {
        // One more column in front for each array, and whole blocks.
        let n = n.next_multiple_of(BLOCK) + 1;
        let lines = (n * lanes).div_ceil(64);
        if self.memory.len() < 9 * lines {
            self.memory.resize(9 * lines, Line([0; 64]));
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
            own: array(3),
            x: array(4),
            y: array(5),
            run: array(6),
            won: self.won.as_mut_ptr().wrapping_add(1),
            score: base.wrapping_add(7 * lines * 64 + 2 * lanes),
        }
    }
}

impl Group {
    /// `rows` holds 1 to `lanes` rows, by increasing length. `text` ends in
    /// PAD bytes that belong to no row.
    #[inline(always)]
    fn new(text: &[u8], rows: &[Row], lanes: usize) -> Group {
        let end = &text[text.len() - 16..];
        let mut g = Group {
            rows: [text.as_ptr(); MAX_LANES],
            len: [0; MAX_LANES],
            before: Line([0; 64]),
            shortest: rows[0].len as usize,
            longest: rows[rows.len() - 1].len as usize,
            end: end.as_ptr(),
            lanes: u64::MAX >> (64 - rows.len()),
        };
        debug_assert!(rows.is_sorted_by_key(|r| r.len));
        for l in 0..lanes {
            // Lanes to spare repeat the last row.
            let r = rows[l.min(rows.len() - 1)];
            g.rows[l] = text[r.off as usize..].as_ptr();
            g.len[l] = r.len;
            g.before.0[l] = r.before as u8;
        }
        g
    }

    /// Transposes the 16 columns from `at`. Those past an item's end are 255.
    #[inline(always)]
    unsafe fn block<S: Simd>(&self, at: usize) -> [S::V; BLOCK] {
        // SAFETY: the caller vouches for S. Rows shorter than `at + 16` by no
        // more than PAD - 16 are read into the padding that follows the text;
        // beyond that, reads are moved to where they stay inside of it.
        unsafe {
            let mut cols = [S::splat(0); BLOCK];
            if at + BLOCK <= self.shortest {
                S::transpose(&self.rows, at, &mut cols);
                return cols;
            }
            if at + BLOCK <= self.shortest + fzr_core::PAD {
                S::transpose(&self.rows, at, &mut cols);
            } else {
                let rows = self.rows.map(|r| r.wrapping_add(at).min(self.end));
                S::transpose(&rows, 0, &mut cols);
            }
            let mut left = Line([0; 64]);
            for l in 0..S::LANES {
                left.0[l] = self.len[l].saturating_sub(at as u32).min(BLOCK as u32) as u8;
            }
            let left = S::load(left.0.as_ptr());
            for (c, col) in cols.iter_mut().enumerate() {
                *col = S::select(S::gt(left, S::splat(c as u8)), *col, S::splat(255));
            }
            cols
        }
    }
}

/// Splats and tables that both passes use.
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
            Lookups {
                classes: (S::table(&p.classes.0), S::table(&p.classes.1)),
                before: S::table(&p.before),
                after: S::table(&p.after),
                bonus: S::table(&p.bonus),
                x: S::table(&p.bonus.map(S::RUN_TABLES.0)),
                y: S::table(&p.bonus.map(S::RUN_TABLES.1)),
            }
        }
    }
    #[inline(always)]
    unsafe fn class(&self, raw: S::V) -> S::V {
        // SAFETY: the caller vouches for S.
        unsafe { S::and(S::lut_low(self.classes.0, raw), S::lut_high(self.classes.1, raw)) }
    }
    #[inline(always)]
    unsafe fn bonus_index(&self, before: S::V, class: S::V) -> S::V {
        // SAFETY: the caller vouches for S.
        unsafe { S::and(before, S::lut(self.after, class)) }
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

/// The pattern character that follows `state` matched ones.
#[inline(always)]
unsafe fn next_char<S: Simd>(tables: &[[u8; 16]], state: S::V) -> S::V {
    // SAFETY: the caller vouches for S.
    unsafe {
        let look = |k: usize| {
            let bias = S::splat(S::INDEX_BIAS.wrapping_sub(16 * k as u8));
            S::lut(S::table(&tables[k]), S::add(state, bias))
        };
        let mut c = look(0);
        for k in 1..tables.len() {
            c = S::select(S::gt(state, S::splat(16 * k as u8 - 1)), look(k), c);
        }
        c
    }
}

/// Fills `raw`, `text` and `state`. Gives the lanes that match.
#[inline(always)]
unsafe fn scan<S: Simd>(p: &Plan, g: &Group, c: &Columns) -> u64 {
    // SAFETY: the caller vouches for S and made `c` for `g.longest` columns.
    unsafe {
        let mut state = S::splat(0);
        for at in (0..g.longest).step_by(BLOCK) {
            let raw = g.block::<S>(at);
            for (i, &raw) in raw.iter().enumerate() {
                S::store(c.raw.add((at + i) * S::LANES), raw);
                S::store(c.text.add((at + i) * S::LANES), folded::<S>(p, raw));
            }
            for j in at..at + BLOCK {
                let t = S::load(c.text.add(j * S::LANES));
                state = S::inc(S::eq(t, next_char::<S>(&p.forward, state)), state);
                S::store(c.state.add(j * S::LANES), state);
            }
        }
        S::bits(S::eq(state, S::splat(p.pattern.len() as u8))) & g.lanes
    }
}

/// The columns `[low, high)` of each row that can be part of a match.
struct Band {
    low: [u16; crate::plan::MAX_PATTERN + 1],
    high: [u16; crate::plan::MAX_PATTERN + 1],
}

/// Finds the band for the items in `lanes`, all of which match, and fills
/// `own`, `x` and `y` where it needs them.
#[inline(always)]
unsafe fn prepare<S: Simd>(p: &Plan, g: &Group, c: &Columns, lanes: S::V) -> Band {
    // SAFETY: the caller vouches for S and made `c` for `g.longest` columns.
    unsafe {
        let m = p.pattern.len();
        let mut band = Band { low: [0; _], high: [0; _] };
        let columns = g.longest.next_multiple_of(BLOCK);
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

        let k = Lookups::<S>::new(p);
        let mut state = S::splat(0);
        let mut left = 0;
        let start = band.low[0] as usize;
        let mut class = k.class(S::load(c.raw.add((columns - 1) * S::LANES)));
        let mut j = columns;
        while j > start {
            for _ in 0..STEP {
                j -= 1;
                let own = class;
                let before = if j == 0 {
                    S::load(g.before.0.as_ptr())
                } else {
                    class = k.class(S::load(c.raw.add((j - 1) * S::LANES)));
                    S::lut(k.before, class)
                };
                let index = k.bonus_index(before, own);
                S::store(c.own.add(j * S::LANES), S::lut(k.bonus, index));
                S::store(c.x.add(j * S::LANES), S::lut(k.x, index));
                S::store(c.y.add(j * S::LANES), S::lut(k.y, index));
                let t = S::load(c.text.add(j * S::LANES));
                state = S::inc(S::eq(t, next_char::<S>(&p.backward, state)), state);
            }
            let most = S::largest(S::and(state, lanes)) as usize;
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
trait Score<S: Simd> {
    type H: Copy;
    unsafe fn zero() -> Self::H;
    unsafe fn load(p: *const u8, j: usize) -> Self::H;
    unsafe fn store(p: *mut u8, j: usize, h: Self::H);
    unsafe fn max(a: Self::H, b: Self::H) -> Self::H;
    /// `h - down + bonus`
    unsafe fn arrive(h: Self::H, down: Option<S::V>, bonus: S::V) -> Self::H;
    unsafe fn settle(eq: S::M, s: Self::H, gap: Self::H) -> (Self::H, S::M, Self::H);
    /// `settle` where the match wins over any gap.
    unsafe fn first(eq: S::M, s: S::V, gap: Self::H) -> (Self::H, Self::H);
    unsafe fn read(h: Self::H, out: &mut [u16; MAX_LANES]);
}

struct Narrow;
// SAFETY (all blocks): the caller vouches for S and the columns.
impl<S: Simd> Score<S> for Narrow {
    type H = S::V;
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
    unsafe fn arrive(h: S::V, down: Option<S::V>, bonus: S::V) -> S::V {
        unsafe {
            let h = if let Some(d) = down { S::subs(h, d) } else { h };
            S::add(h, bonus)
        }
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
            for l in 0..S::LANES {
                out[l] = u16::from(b.0[l]);
            }
        }
    }
}

struct Wide;
// SAFETY (all blocks): the caller vouches for S and the columns.
impl<S: Simd> Score<S> for Wide {
    type H = [S::V; 2];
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
    unsafe fn arrive(h: [S::V; 2], _: Option<S::V>, bonus: S::V) -> [S::V; 2] {
        unsafe { S::add_wide(h, bonus) }
    }
    #[inline(always)]
    unsafe fn settle(eq: S::M, s: [S::V; 2], gap: [S::V; 2]) -> ([S::V; 2], S::M, [S::V; 2]) {
        unsafe { S::settle_wide(eq, s, gap) }
    }
    #[inline(always)]
    unsafe fn first(eq: S::M, s: S::V, gap: [S::V; 2]) -> ([S::V; 2], [S::V; 2]) {
        unsafe {
            // Clears the gap where the match wins, so that `settle` agrees.
            let zero = [S::splat(0); 2];
            let keep = S::add_wide(zero, S::select(eq, S::splat(0), S::splat(255)));
            // Row 0 scores at most 36, so its gaps fit in the low byte.
            let gap = [S::and(gap[0], keep[0]), S::and(gap[1], keep[1])];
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

/// Runs the recurrence and gives each lane's best score, less `base` if H is
/// `Narrow`.
#[inline(always)]
unsafe fn recurrence<S: Simd, H: Score<S>>(
    p: &Plan,
    c: &Columns,
    band: &Band,
    out: &mut [u16; MAX_LANES],
) {
    // SAFETY: the caller vouches for S and filled `c` over the whole band.
    unsafe {
        let m = p.pattern.len();
        let mut best = H::zero();
        // An odd row out goes first, where it costs least.
        let mut row = m % 2;
        if row == 1 {
            let (chr, sixteen) = (S::splat(p.pattern[0]), S::splat(16));
            let mut gap = H::zero();
            for j in band.low[0] as usize..band.high[0] as usize {
                let b = load_bonus::<S>(c, j);
                let eq = S::eq(S::load(c.text.add(j * S::LANES)), chr);
                let s = S::add(b.own, S::sub(b.own, sixteen));
                let (h, next) = H::first(eq, s, gap);
                gap = next;
                H::store(c.score, j, h);
                S::run_store(c.run.add(j * S::LANES), c.won.add(j), S::run_start(eq, b));
            }
        }
        while row < m {
            let narrow = size_of::<H::H>() == size_of::<S::V>();
            let shift = narrow && base(row + 1) > 0;
            best = match (row, shift, row + 2 == m) {
                (0, _, false) => pair::<S, H, true, false, false>(p, c, band, row, best),
                (0, _, true) => pair::<S, H, true, false, true>(p, c, band, row, best),
                (_, false, false) => pair::<S, H, false, false, false>(p, c, band, row, best),
                (_, false, true) => pair::<S, H, false, false, true>(p, c, band, row, best),
                (_, true, false) => pair::<S, H, false, true, false>(p, c, band, row, best),
                (_, true, true) => pair::<S, H, false, true, true>(p, c, band, row, best),
            };
            row += 2;
        }
        H::read(best, out);
    }
}

#[inline(always)]
unsafe fn load_bonus<S: Simd>(c: &Columns, j: usize) -> Bonus<S::V> {
    // SAFETY: the caller vouches for S, and `c` has column j.
    unsafe {
        Bonus {
            own: S::load(c.own.add(j * S::LANES)),
            x: S::load(c.x.add(j * S::LANES)),
            y: S::load(c.y.add(j * S::LANES)),
        }
    }
}

/// Two rows of the recurrence at once, which keeps the first one's results in
/// registers. Updates the arrays in place, unless this is the LAST pair.
///
/// Both rows cover the union of their bands. Cells outside a row's own band
/// may hold stale values, but nothing that counts depends on them: to the
/// left, `state` rules out matches; to the right, no match can follow.
#[inline(always)]
unsafe fn pair<S: Simd, H: Score<S>, const FIRST: bool, const SHIFT: bool, const LAST: bool>(
    p: &Plan,
    c: &Columns,
    band: &Band,
    row: usize,
    mut best: H::H,
) -> H::H {
    // SAFETY: the caller vouches for S and filled `c` over the whole band.
    unsafe {
        let (low, high) = (band.low[row] as usize, band.high[row + 1] as usize);
        let chars = (S::splat(p.pattern[row]), S::splat(p.pattern[row + 1]));
        let rows = (S::splat(row as u8), S::splat(row as u8 + 1));
        let down = |row: usize| {
            SHIFT.then(|| S::splat((base(row) - base(row - 1)) as u8))
        };
        let down = if FIRST { (None, None) } else { (down(row), down(row + 1)) };
        let none = S::run_start(S::eq(S::splat(0), S::splat(1)), load_bonus::<S>(c, low));
        let mut gap = (H::zero(), H::zero());
        // The cells diagonally before the current ones.
        let mut above = (H::zero(), none);
        let mut upper = (H::zero(), none);
        if !FIRST {
            let j = low as isize - 1;
            above = (
                H::load(c.score.offset(-(size_of::<H::H>() as isize)), low),
                S::run_load(c.run.offset(j * S::LANES as isize), c.won.offset(j)),
            );
        }
        for j in low..high {
            let t = S::load(c.text.add(j * S::LANES));
            let state = S::load(c.state.add(j * S::LANES));
            let b = load_bonus::<S>(c, j);

            let eq = S::eq_and_gt(t, chars.1, state, rows.1);
            let s = H::arrive(upper.0, down.1, S::run_bonus(upper.1, b));
            let (h, won, next) = H::settle(eq, s, gap.1);
            let lower = (h, S::run_extend(upper.1, won, b));
            gap.1 = next;

            if FIRST {
                let eq = S::eq(t, chars.0);
                let s = S::add(b.own, S::sub(b.own, S::splat(16)));
                let (h, next) = H::first(eq, s, gap.0);
                upper = (h, S::run_start(eq, b));
                gap.0 = next;
            } else {
                let eq = S::eq_and_gt(t, chars.0, state, rows.0);
                let s = H::arrive(above.0, down.0, S::run_bonus(above.1, b));
                let (h, won, next) = H::settle(eq, s, gap.0);
                upper = (h, S::run_extend(above.1, won, b));
                gap.0 = next;
                above = (H::load(c.score, j), S::run_load(c.run.add(j * S::LANES), c.won.add(j)));
            }

            if LAST {
                best = H::max(best, lower.0);
            } else {
                H::store(c.score, j, lower.0);
                S::run_store(c.run.add(j * S::LANES), c.won.add(j), lower.1);
            }
        }
        best
    }
}

/// Scores `rows`, which are sorted by length. The best scores of patterns of
/// one character come from this simpler pass.
#[inline(always)]
unsafe fn single<S: Simd>(p: &Plan, text: &[u8], rows: &[Row], b: &mut Buffers) {
    // SAFETY: the caller vouches for S.
    unsafe {
        let g = Group::new(text, rows, S::LANES);
        let k = Lookups::<S>::new(p);
        let chr = S::splat(p.pattern[0]);
        // A bonus of 8 or more decides the score, even if a greater follows.
        let decided = S::splat(16 + 8);
        let mut before = S::load(g.before.0.as_ptr());
        let mut best = S::splat(0);
        for at in (0..g.longest).step_by(BLOCK) {
            for raw in g.block::<S>(at) {
                let class = k.class(raw);
                let own = S::lut(k.bonus, k.bonus_index(before, class));
                before = S::lut(k.before, class);
                let eq = S::eq_and_gt(folded::<S>(p, raw), chr, decided, best);
                best = S::max(best, S::keep(eq, own));
            }
            if S::bits(S::gt(decided, best)) & g.lanes == 0 {
                break;
            }
        }
        let mut found = Line([0; 64]);
        S::store(found.0.as_mut_ptr(), best);
        for (r, &best) in rows.iter().zip(&found.0) {
            if best != 0 {
                b.hit(r.item, 2 * u16::from(best) - 16);
            }
        }
    }
}

impl Buffers {
    #[inline(always)]
    fn hit(&mut self, item: u32, score: u16) {
        self.scores[item as usize] = score;
        self.found[item as usize / 64] |= 1 << (item % 64);
    }
}

/// Scores one group. With `FRESH`, a group with few matches passes them on to
/// `b.again` instead.
#[inline(always)]
unsafe fn group<S: Simd, H: Score<S>, const FRESH: bool>(
    p: &Plan,
    text: &[u8],
    rows: &[Row],
    b: &mut Buffers,
) {
    // SAFETY: the caller vouches for S.
    unsafe {
        let g = Group::new(text, rows, S::LANES);
        let c = b.columns(g.longest, S::LANES);
        let mut found = scan::<S>(p, &g, &c);
        if found == 0 {
            return;
        }
        if FRESH && found.count_ones() as usize * 4 < S::LANES * 3 {
            while found != 0 {
                b.again.push(rows[found.trailing_zeros() as usize]);
                found &= found - 1;
            }
            return;
        }
        let mut lanes = Line([0; 64]);
        for l in 0..S::LANES {
            lanes.0[l] = if found >> l & 1 == 1 { 255 } else { 0 };
        }
        let band = prepare::<S>(p, &g, &c, S::load(lanes.0.as_ptr()));
        let mut scores = [0; MAX_LANES];
        recurrence::<S, H>(p, &c, &band, &mut scores);
        let narrow = size_of::<H::H>() == size_of::<S::V>();
        let base = if narrow { base(p.pattern.len() - 1) as u16 } else { 0 };
        while found != 0 {
            let l = found.trailing_zeros() as usize;
            found &= found - 1;
            if base > 0 && scores[l] <= UNSURE {
                b.wide.push(rows[l]);
            } else {
                b.hit(rows[l].item, base + scores[l]);
            }
        }
    }
}

/// Scores `rows`, sorted by length, none longer than `MAX_COLUMNS`. The
/// results go to `b.scores` and `b.found`.
///
/// # Safety
/// The CPU must have the instruction set S stands for.
#[inline(always)]
pub unsafe fn score<S: Simd>(p: &Plan, text: &[u8], rows: &[Row], b: &mut Buffers) {
    // SAFETY: passed on to the caller.
    unsafe {
        if p.pattern.len() == 1 {
            rows.chunks(S::LANES).for_each(|r| single::<S>(p, text, r, b));
            return;
        }
        for r in rows.chunks(S::LANES) {
            group::<S, Narrow, true>(p, text, r, b);
        }
        let again = std::mem::take(&mut b.again);
        for r in again.chunks(S::LANES) {
            group::<S, Narrow, false>(p, text, r, b);
        }
        b.again = again;
        b.again.clear();
        let mut wide = std::mem::take(&mut b.wide);
        wide.sort_unstable_by_key(|r| r.len);
        for r in wide.chunks(S::LANES) {
            group::<S, Wide, false>(p, text, r, b);
        }
        b.wide = wide;
        b.wide.clear();
    }
}
