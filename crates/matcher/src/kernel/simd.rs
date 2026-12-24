//! The vector operations the engine is written in. One byte lane is one item.
//!
//! Every method is `unsafe` for one shared reason: the CPU must support the
//! instruction set of the implementing type. [`super::Isa::available`]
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
    /// Two columns chosen by [`Simd::run_columns`].
    pub x: V,
    pub y: V,
}

/// Work to be compiled for one instruction set.
pub trait Task {
    type Out;
    /// Must be `inline(always)`, or it is compiled for the baseline.
    ///
    /// # Safety
    /// The CPU must have the instruction set.
    unsafe fn run(self) -> Self::Out;
}

pub trait Simd: Copy + 'static {
    const LANES: usize;
    /// How many groups are tested side by side for the pattern. Each step of
    /// that test waits for the one before. More than one group helps if that
    /// leaves much of the CPU idle.
    const WAYS: usize;
    /// How many rows of the recurrence fit in registers at once.
    const ROWS: usize;
    /// Whether `M == 3..=4` benefits from the compact `gap`-only state (fewer
    /// live vectors on 16-register x86-64 ISAs).
    #[cfg(target_arch = "x86_64")]
    const COMPACT_SMALL: bool = false;
    /// One byte per lane.
    type V: Copy;
    /// One truth value per lane.
    type M: Copy;
    /// The bonus that a run of consecutive matches ending in a cell passes on
    /// to the next match, or none if the cell is not a match.
    type Run: Copy;

    /// Added to an index `0..=16` so that `lut` gives 0 for 16.
    const INDEX_BIAS: u8;
    /// What `Bonus::x` and `Bonus::y` hold.
    fn run_columns(t: &RunTables) -> [&[u8; 16]; 2];

    /// Runs `t` in a function of its own that may use the instruction set.
    unsafe fn enter<T: Task>(t: T) -> T::Out;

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
    /// `a == b` in the lanes of `m`.
    unsafe fn eq_in(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    unsafe fn either(a: Self::M, b: Self::M) -> Self::M;
    /// `a == b && c > d`, where `c` and `d` are below 128.
    unsafe fn eq_and_gt(a: Self::V, b: Self::V, c: Self::V, d: Self::V) -> Self::M;
    /// `a > b`, both below 128.
    unsafe fn gt(a: Self::V, b: Self::V) -> Self::M;
    /// Lane-wise `m ? a : b`.
    unsafe fn select(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// Lane-wise `m ? a : 0`.
    unsafe fn keep(m: Self::M, a: Self::V) -> Self::V;
    /// The value 1, in a way the compiler cannot see: with a known 1 it finds
    /// a slower way to do `inc_equal`.
    #[inline(always)]
    unsafe fn one() -> Self::V {
        unsafe { Self::splat(std::hint::black_box(1)) }
    }
    /// Adds `one` to `a` where `b == c`.
    unsafe fn inc_equal(a: Self::V, b: Self::V, c: Self::V, one: Self::V) -> Self::V;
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

    /// 16 bytes from `text + rows[i]`, which must be readable, then as many
    /// from `text + rows[i + 16]` and so on until the vector is full.
    unsafe fn row(text: *const u8, rows: &[u32], i: usize) -> Self::V;
    /// Interleaves the lower and the upper halves of each 16 bytes.
    unsafe fn interleave(a: Self::V, b: Self::V) -> (Self::V, Self::V);

    /// Transposes 16 bytes from each of `LANES` rows: vector c holds byte
    /// `rows[l] + c` from `text` in lane l. All of those must be readable.
    #[inline(always)]
    unsafe fn transpose(text: *const u8, rows: &[u32]) -> [Self::V; BLOCK] {
        let rows = &rows[..Self::LANES];
        unsafe {
            let a = [
                Self::row(text, rows, 0),
                Self::row(text, rows, 1),
                Self::row(text, rows, 2),
                Self::row(text, rows, 3),
                Self::row(text, rows, 4),
                Self::row(text, rows, 5),
                Self::row(text, rows, 6),
                Self::row(text, rows, 7),
                Self::row(text, rows, 8),
                Self::row(text, rows, 9),
                Self::row(text, rows, 10),
                Self::row(text, rows, 11),
                Self::row(text, rows, 12),
                Self::row(text, rows, 13),
                Self::row(text, rows, 14),
                Self::row(text, rows, 15),
            ];
            Self::shuffle_once(Self::shuffle_once(Self::shuffle_once(Self::shuffle_once(a))))
        }
    }
    /// A quarter of a transposition. Written out, because a loop over the
    /// array would send every vector through memory.
    #[inline(always)]
    unsafe fn shuffle_once(a: [Self::V; BLOCK]) -> [Self::V; BLOCK] {
        unsafe {
            let (b0, b1) = Self::interleave(a[0], a[8]);
            let (b2, b3) = Self::interleave(a[1], a[9]);
            let (b4, b5) = Self::interleave(a[2], a[10]);
            let (b6, b7) = Self::interleave(a[3], a[11]);
            let (b8, b9) = Self::interleave(a[4], a[12]);
            let (b10, b11) = Self::interleave(a[5], a[13]);
            let (b12, b13) = Self::interleave(a[6], a[14]);
            let (b14, b15) = Self::interleave(a[7], a[15]);
            [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15]
        }
    }

    /// Asks for the cache line at `p`, which need not be a valid address.
    unsafe fn prefetch(p: *const u8);
    /// Bit i is set if `v[i]` is not 0.
    #[inline(always)]
    unsafe fn nonzero(v: &[u16; 64]) -> u64 {
        v.iter().rev().fold(0, |r, &x| r << 1 | u64::from(x != 0))
    }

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
// exceeds the first one restarts the run. No run is 0. Extending run `e` at a
// column with bonus `b` therefore gives `max(e, b)` unless b is 7, which only
// counts when it starts the run. All of these are stored with SCORE_MATCH (16)
// added.

/// Columns that say what a bonus does to a run, by the same index as the
/// bonuses they were made from.
pub struct RunTables {
    /// The run that starts here.
    from: [u8; 16],
    /// The bonus if it can restart a run, else 0.
    restart: [u8; 16],
    /// A key such that `EXTEND[max(run, key) % 16]` is the extended run.
    #[cfg(target_arch = "x86_64")]
    key: [u8; 16],
}

impl RunTables {
    pub fn new(bonus: &[u8; 16]) -> RunTables {
        RunTables {
            from: bonus.map(|b| b.max(16 + 4)),
            restart: bonus.map(|b| if b >= 16 + 8 { b } else { 0 }),
            #[cfg(target_arch = "x86_64")]
            key: bonus.map(|b| match b {
                16 => 17,
                23 => 18,
                _ => b,
            }),
        }
    }
    /// For `extended = if run == 0 { x } else { max(run, y) }`.
    #[inline(always)]
    pub fn by_choice(&self) -> [&[u8; 16]; 2] {
        [&self.from, &self.restart]
    }
    /// For `extended = EXTEND[max(run, x) % 16]`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub fn by_lookup(&self) -> [&[u8; 16]; 2] {
        [&self.key, &self.key]
    }
}
#[cfg(target_arch = "x86_64")]
pub const EXTEND: [u8; 16] = [0, 20, 23, 0, 20, 0, 0, 23, 24, 25, 26, 0, 0, 0, 0, 0];
