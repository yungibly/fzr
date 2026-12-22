//! The vector operations the engine is written in. One byte lane is one item.
//!
//! Every method is `unsafe` for one shared reason: the CPU must support the
//! instruction set of the implementing type. [`crate::Isa::available`]
//! establishes that before any engine function is entered.

/// Lanes in the widest vector.
pub const MAX_LANES: usize = 64;
/// Columns that are transposed at a time.
pub const BLOCK: usize = 16;

/// What the bonus at a column does to a run of consecutive matches. All
/// bonuses are stored with `SCORE_MATCH` added.
#[derive(Clone, Copy)]
pub struct Bonus<V> {
    /// The bonus of the character itself.
    pub own: V,
    /// Two columns derived from `own` by [`Simd::RUN_TABLES`].
    pub x: V,
    pub y: V,
}

pub trait Simd: Copy + 'static {
    const LANES: usize;
    /// One byte per lane.
    type V: Copy;
    /// One truth value per lane.
    type M: Copy;
    /// The bonus that a run of consecutive matches ending in a cell passes on
    /// to the next match, or none if the cell is not a match.
    type Run: Copy;

    /// Added to an index `0..=16` so that `lut` gives 0 for 16.
    const INDEX_BIAS: u8;
    /// How `Bonus::x` and `Bonus::y` follow from `Bonus::own`.
    const RUN_TABLES: (fn(u8) -> u8, fn(u8) -> u8);

    unsafe fn splat(b: u8) -> Self::V;
    /// `p` is aligned to `LANES` bytes.
    unsafe fn load(p: *const u8) -> Self::V;
    /// `p` is aligned to `LANES` bytes.
    unsafe fn store(p: *mut u8, v: Self::V);
    /// A 16-entry table for `lut`.
    unsafe fn table(t: &[u8; 16]) -> Self::V;
    /// `table[i]` for `i < 16` and 0 for `i >= 128`, `INDEX_BIAS` aside.
    unsafe fn lut(table: Self::V, i: Self::V) -> Self::V;
    /// `table[i % 16]` for `i < 128`; unspecified for others.
    unsafe fn lut_low(table: Self::V, i: Self::V) -> Self::V;
    /// `table[i / 8]` for `i < 128`; unspecified for others.
    unsafe fn lut_high(table: Self::V, i: Self::V) -> Self::V;
    /// ASCII upper case to lower case; bytes from 128 stay as they are.
    unsafe fn lowercase(v: Self::V) -> Self::V;

    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn subs(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;

    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    /// `a == b && c > d`, where `c` and `d` are below 128.
    unsafe fn eq_and_gt(a: Self::V, b: Self::V, c: Self::V, d: Self::V) -> Self::M;
    /// `a > b`, both below 128.
    unsafe fn gt(a: Self::V, b: Self::V) -> Self::M;
    /// Lane-wise `m ? a : b`.
    unsafe fn select(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// Lane-wise `m ? a : 0`.
    unsafe fn keep(m: Self::M, a: Self::V) -> Self::V;
    /// Adds one in the lanes of `m`.
    unsafe fn inc(m: Self::M, a: Self::V) -> Self::V;
    /// Bit i is lane i.
    unsafe fn bits(m: Self::M) -> u64;
    unsafe fn largest(v: Self::V) -> u8;

    /// Chooses between a match worth `s` in the lanes of `eq` and leaving the
    /// character unmatched for a score of `gap`; ties go to the match. Gives
    /// the cell's score, where the match won, and the next column's `gap`.
    unsafe fn settle(eq: Self::M, s: Self::V, gap: Self::V) -> (Self::V, Self::M, Self::V);
    /// `settle` for 16-bit scores, in an order of lanes of its own.
    unsafe fn settle_wide(
        eq: Self::M,
        s: [Self::V; 2],
        gap: [Self::V; 2],
    ) -> ([Self::V; 2], Self::M, [Self::V; 2]);
    /// 16-bit `h` plus zero-extended `b`.
    unsafe fn add_wide(h: [Self::V; 2], b: Self::V) -> [Self::V; 2];
    unsafe fn max_wide(a: [Self::V; 2], b: [Self::V; 2]) -> [Self::V; 2];
    /// Writes 16-bit lanes in the order of the byte lanes.
    unsafe fn read_wide(h: [Self::V; 2], out: &mut [u16; MAX_LANES]);

    /// The run after the first pattern character matched in lanes `m`.
    unsafe fn run_start(m: Self::M, b: Bonus<Self::V>) -> Self::Run;
    /// The bonus of a match that extends `run`.
    unsafe fn run_bonus(run: Self::Run, b: Bonus<Self::V>) -> Self::V;
    /// The run after a match extended `run` in the lanes of `won`.
    unsafe fn run_extend(run: Self::Run, won: Self::M, b: Bonus<Self::V>) -> Self::Run;
    unsafe fn run_load(p: *const u8, m: *const u64) -> Self::Run;
    unsafe fn run_store(p: *mut u8, m: *mut u64, r: Self::Run);

    /// Transposes 16 bytes from each of `LANES` rows: `out[c]` holds byte
    /// `at + c` of every row. All of those bytes must be readable.
    unsafe fn transpose(rows: &[*const u8; MAX_LANES], at: usize, out: &mut [Self::V; BLOCK]);

    /// Bit i is set if `sigs[i]` has all bits of `want`.
    #[inline(always)]
    unsafe fn supersets(sigs: &[u64; 64], want: u64) -> u64 {
        let mut r = 0;
        for (i, s) in sigs.iter().enumerate() {
            r |= u64::from(want & !s == 0) << i;
        }
        r
    }
}

// A run's bonus is `max(4, first bonus)`, where a bonus of 8 or more that
// exceeds the first one restarts the run. Extending run `e` at a column with
// bonus `b` therefore gives `max(e, b)` unless b is 7, which only counts when
// it starts the run. In the functions below b has SCORE_MATCH (16) added.

/// The run that starts at this column.
pub fn run_from(b: u8) -> u8 {
    b.max(16 + 4)
}
/// The bonus if it can restart a run, else 0.
pub fn run_restart(b: u8) -> u8 {
    if b >= 16 + 8 { b } else { 0 }
}
/// A key such that `EXTEND[max(run, key) % 16]` is the extended run, where no
/// run is 0.
pub fn run_key(b: u8) -> u8 {
    match b {
        16 => 17,
        23 => 18,
        _ => b,
    }
}
pub const EXTEND: [u8; 16] = [0, 20, 23, 0, 20, 0, 0, 23, 24, 25, 26, 0, 0, 0, 0, 0];
