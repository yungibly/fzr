//! Patterns of 2 to 8 characters: a whole chunk at a time.
//!
//! First the text is boiled down to its *events*: the bytes that are pattern
//! characters, plus the first byte of every item. For short patterns that is
//! a fraction of the text. Then the lanes of a vector walk as many stretches
//! of the event list side by side, each through its own items, so that no
//! item waits for another and no vector element is idle.
use crate::plan::Plan;
use crate::simd::Simd;
use fzr_core::{ItemSpan, PAD};
use std::ops::Range;

pub const MAX_ROWS: usize = 8;
/// Items longer than this get no usable score: distances between events are
/// kept in a byte.
pub const MAX_LEN: usize = 254;

/// The distance that marks the first event of an item. Longer than any real
/// one, it also makes every score left from the item before fall to zero.
const START: u8 = 255;
/// The code of an event that is no pattern character.
const NONE: u8 = 8 << 4;

/// Bytes to load as vectors.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Aligned<const N: usize>(pub [u8; N]);

/// A vector of `N` bytes, one for each lane, and sets of lanes. As for
/// [`Simd`], the CPU must have the instructions.
pub trait Lanes: Simd {
    const N: usize;
    type V: Copy;
    type M: Copy;
    unsafe fn splat(b: u8) -> Self::V;
    unsafe fn load(p: *const u8) -> Self::V;
    unsafe fn store(p: *mut u8, v: Self::V);
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    /// Stops at 0.
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn high_nibble(a: Self::V) -> Self::V;
    unsafe fn none() -> Self::M;
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::M;
    /// Where `bit`, a single one, is set.
    unsafe fn has(a: Self::V, bit: Self::V) -> Self::M;
    unsafe fn both(a: Self::M, b: Self::M) -> Self::M;
    /// `m && a >= b`
    unsafe fn ge(m: Self::M, a: Self::V, b: Self::V) -> Self::M;
    /// `m ? 0 : v`
    unsafe fn unless(m: Self::M, v: Self::V) -> Self::V;
    /// `m ? a : b`
    unsafe fn pick(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// `m ? max(a, b) : c`
    unsafe fn pick_max(m: Self::M, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// `table[i]` for `i` below 16; the table repeats every 16 bytes.
    unsafe fn look_up(table: &Aligned<64>, i: Self::V) -> Self::V;
    /// `out[c * N + l] = p[from[l] + c]` for `c` below `N`.
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>);

    /// Appends the events of `text` to `buf`; see `scan`.
    unsafe fn events(t: &Tables, text: &[u8], buf: &mut Buffers) -> usize;
}

/// Lookup tables for one pattern. An event's code is a character number (8
/// for none) times 16, plus the rank of its bonus.
pub struct Tables {
    pub m: usize,
    /// Bit `c` is set in both `low[b & 15]` and `high[b >> 4]` if `b` is
    /// character `c`, and never otherwise.
    pub low: Aligned<64>,
    pub high: Aligned<64>,
    /// `grid[row[a] + b]` is the code of `b` after `a`.
    pub row: [u16; 256],
    pub grid: Box<[u8; 8 * 256]>,
    /// The same in two steps: character number times 16, plus class; class
    /// before times eight; and the rank of the bonus for both classes.
    pub now: Aligned<128>,
    pub before: Aligned<128>,
    pub rank: Aligned<64>,
    /// The row of what is assumed before an item.
    initial_row: usize,
    /// By character number: the rows it is in, as bits.
    rows: Aligned<64>,
    /// By bonus rank: the bonus plus various constants, see `walk`.
    first: Aligned<64>,
    fresh: Aligned<64>,
    near: Aligned<64>,
    far: Aligned<64>,
    renew: Aligned<64>,
}

fn repeat(f: impl Fn(usize) -> u8) -> Aligned<64> {
    Aligned(std::array::from_fn(|i| f(i % 16)))
}

impl Tables {
    pub fn new(plan: &Plan) -> Option<Tables> {
        let m = plan.rows.len();
        if !(2..=MAX_ROWS).contains(&m) {
            return None;
        }
        // Which character each byte is.
        let mut number = [8u8; 256];
        for (c, s) in plan.chars.iter().enumerate() {
            number[s.0[0] as usize] = c as u8;
            if c < plan.letters {
                number[s.0[0] as usize - 0x20] = c as u8;
            }
        }
        let nibbles = |key: fn(usize) -> usize| {
            repeat(|n| (0..256).filter(|&b| key(b) == n).fold(0, |a, b| a | ((1u16 << number[b]) & 255) as u8))
        };
        const BONUS: [u8; 5] = [0, 7, 8, 9, 10];
        let class = &plan.pattern.tables.class;
        let rank = |before: u8, now: u8| {
            let b = plan.pair[(before * 8 + now) as usize];
            BONUS.iter().position(|&x| x == b).unwrap() as u8
        };
        let grid = (0..8 * 256).map(|i| {
            let (before, b) = ((i / 256) as u8, i % 256);
            if number[b] == 8 || before == 7 { NONE } else { number[b] * 16 + rank(before, class[b]) }
        });
        let by_bonus = |f: fn(u8) -> u8| repeat(|r| BONUS.get(r).map_or(0, |&b| f(b)));
        Some(Tables {
            m,
            low: nibbles(|b| b & 15),
            high: nibbles(|b| b >> 4),
            row: class.map(|c| c as u16 * 256),
            grid: grid.collect::<Box<[u8]>>().try_into().unwrap(),
            now: Aligned(std::array::from_fn(|b| number[b] * 16 + if number[b] == 8 { 0 } else { class[b] })),
            before: Aligned(std::array::from_fn(|b| class[b] * 8)),
            rank: Aligned(std::array::from_fn(|i| if i % 8 == 7 || i >= 56 { 0 } else { rank(i as u8 / 8, i as u8 % 8) })),
            initial_row: plan.pattern.tables.initial as usize * 256,
            rows: repeat(|c| (0..m).fold(0, |a, i| a | ((plan.rows[i] as usize == c) as u8) << i)),
            first: by_bonus(|b| 15 + 2 * b),
            far: by_bonus(|b| 15 + b),
            near: by_bonus(|b| 17 + b),
            fresh: by_bonus(|b| 17 + b.max(4)),
            renew: by_bonus(|b| 17 + if b == 7 { 0 } else { b }),
        })
    }
}

#[derive(Default)]
pub struct Buffers {
    /// Bit set of the text positions where items start.
    pub starts: Vec<u64>,
    /// Bit set of the positions inside items that are too long; empty if
    /// there are none.
    pub skip: Vec<u64>,
    /// For each block of 64 bytes of text, its events as a bit set and the
    /// number of events before it.
    pub blocks: Vec<(u64, u32)>,
    /// The code of each event, its distance from the one before, and (from
    /// element 1 on, and only until `dist` is known) its position.
    pub code: Vec<u8>,
    pub dist: Vec<u8>,
    pub place: Vec<u8>,
    /// Bytes of the events and before them, if `code` is made from them.
    pub bytes: [Vec<u8>; 2],
    /// The first event of each item, and the number of events.
    first: Vec<u32>,
    /// The best score of each lane before each step.
    best: Vec<u8>,
}

/// Scores all items of up to `MAX_LEN` bytes into `scores`, 0 for no match.
/// Gives up if other bytes between the items get in the way.
///
/// # Safety
/// The CPU must support `S`. The items must lie in `text` in ascending order,
/// with `PAD` bytes after the last, and `scores` must have an entry for each.
#[inline(always)]
pub unsafe fn run<S: Lanes>(t: &Tables, text: &[u8], items: &[ItemSpan], buf: &mut Buffers, scores: &mut [u16]) -> bool {
    if !starts(t, text, items, buf) {
        return false;
    }
    // SAFETY: passed on.
    unsafe {
        scan::<S>(t, text, items, buf);
        match t.m {
            2 => walk::<S, 2>(t, items, buf, scores),
            3 => walk::<S, 3>(t, items, buf, scores),
            4 => walk::<S, 4>(t, items, buf, scores),
            5 => walk::<S, 5>(t, items, buf, scores),
            6 => walk::<S, 6>(t, items, buf, scores),
            7 => walk::<S, 7>(t, items, buf, scores),
            _ => walk::<S, 8>(t, items, buf, scores),
        }
    }
    true
}

#[inline(always)]
fn starts(t: &Tables, text: &[u8], items: &[ItemSpan], buf: &mut Buffers) -> bool {
    let words = text.len() / 64 + 1;
    buf.starts.clear();
    buf.starts.resize(words, 0);
    buf.skip.clear();
    let (mut end, mut odd, mut long) = (0, false, false);
    for s in items {
        buf.starts[s.off as usize / 64] |= ((s.len != 0) as u64) << (s.off % 64);
        // Bytes between items are fine if they cannot match.
        if s.off != end {
            odd |= text[end as usize..s.off as usize].iter().any(|&b| t.grid[b as usize] != NONE);
        }
        long |= s.len as usize > MAX_LEN;
        end = s.off + s.len;
    }
    if long {
        buf.skip.resize(words, 0);
        for s in items.iter().filter(|s| s.len as usize > MAX_LEN) {
            for p in s.off..s.off + s.len {
                buf.skip[p as usize / 64] |= 1 << (p % 64);
            }
        }
    }
    !odd
}

/// Finds the events: fills in `code`, `dist` and `first`.
#[inline(always)]
unsafe fn scan<S: Lanes>(t: &Tables, text: &[u8], items: &[ItemSpan], buf: &mut Buffers) {
    let blocks = (text.len() - PAD).div_ceil(64);
    // Room for whole vectors at the end.
    let [bytes, before] = &mut buf.bytes;
    for v in [&mut buf.code, &mut buf.dist, &mut buf.place, bytes, before] {
        v.resize(v.len().max(blocks * 64 + 128), 0);
    }
    buf.blocks.clear();
    buf.blocks.reserve(blocks + 1);
    // SAFETY: the vectors have room for as many events as there are bytes,
    // and positions of items are within the text.
    unsafe {
        let n = S::events(t, text, buf);
        buf.blocks.as_mut_ptr().add(blocks).write((0, n as u32));
        buf.blocks.set_len(blocks + 1);
        let mut e = 0;
        while e < n {
            let p = buf.place.as_ptr().add(e);
            for k in 0..64 {
                *buf.dist.as_mut_ptr().add(e + k) = (*p.add(k + 1)).wrapping_sub(*p.add(k));
            }
            e += 64;
        }
        buf.first.resize(items.len() + 1, 0);
        for (s, first) in items.iter().zip(&mut buf.first) {
            let (set, before) = *buf.blocks.get_unchecked(s.off as usize / 64);
            *first = before + (set & !(!0 << (s.off % 64))).count_ones();
            // What `events` took for the byte before it is another item's.
            let now = *text.get_unchecked(s.off as usize) as usize;
            *buf.code.get_unchecked_mut(*first as usize) = *t.grid.get_unchecked(t.initial_row + now);
            *buf.dist.get_unchecked_mut(*first as usize) = START;
        }
        buf.first[items.len()] = n as u32;
        buf.dist[n] = START;
    }
}

/// `events` for CPUs that cannot compact a vector.
///
/// # Safety
/// As for [`run`].
#[inline(always)]
pub unsafe fn events_by_bit<S: Lanes>(t: &Tables, text: &[u8], buf: &mut Buffers, members: impl Fn(*const u8) -> u64) -> usize {
    let mut n = 0;
    // SAFETY: `scan` made room for all events and blocks; the byte before an
    // item is only read if there is one.
    unsafe {
        let (code, place) = (buf.code.as_mut_ptr(), buf.place.as_mut_ptr().add(1));
        for b in 0..(text.len() - PAD).div_ceil(64) {
            let p = text.as_ptr().add(b * 64);
            S::prefetch(p.wrapping_add(1024));
            let mut set = members(p);
            if let Some(skip) = buf.skip.get(b) {
                set &= !skip;
            }
            set |= *buf.starts.get_unchecked(b);
            buf.blocks.as_mut_ptr().add(b).write((set, n as u32));
            let count = set.count_ones() as usize;
            let mut k = 0;
            while k < count {
                // Doing a few too many is cheaper than a mispredicted branch.
                for k in k..k + 8 {
                    let j = set.trailing_zeros() as usize & 63;
                    set &= set.wrapping_sub(1);
                    let before = if b + j == 0 { 0 } else { *p.wrapping_add(j).wrapping_sub(1) };
                    let row = t.row[before as usize] as usize;
                    *code.add(n + k) = *t.grid.get_unchecked(row + *p.add(j) as usize);
                    *place.add(n + k) = (b * 64 + j) as u8;
                }
                k += 8;
            }
            n += count;
        }
    }
    n
}

/// Runs fzf's recurrence over the events, `S::N` stretches at a time.
///
/// Only events have cells in fzf's matrix that matter, and in between a score
/// falls by one per position. What each row keeps is `z`, one less than the
/// score where its character last matched, minus the distance since: the
/// score with a gap open, for the next row to add to. In the position right
/// after a match, that is two short of the score itself; `near` has these
/// two more than `far`. The bonus of the run that ends at the last event is
/// in `run`, plus the same constant as `near`.
#[inline(always)]
unsafe fn walk<S: Lanes, const M: usize>(t: &Tables, items: &[ItemSpan], buf: &mut Buffers, scores: &mut [u16]) {
    let n = *buf.first.last().unwrap() as usize;
    // Each lane takes the items that start in its share of the events.
    let mut from = [0; 64];
    let mut lots: [Range<usize>; 64] = [const { 0..0 }; 64];
    let mut columns = 0;
    let mut start = 0;
    for l in 0..S::N {
        let limit = ((l + 1) * n / S::N) as u32;
        let end = if l + 1 == S::N { items.len() } else { start + buf.first[start..items.len()].partition_point(|&f| f < limit) };
        lots[l] = start..end;
        from[l] = buf.first[start] as usize;
        columns = columns.max(buf.first[end] as usize - from[l]);
        start = end;
    }
    // Lanes that are done read on, through events of the next one.
    let size = n + 1 + columns + 64;
    buf.code.resize(buf.code.len().max(size), 0);
    buf.dist.resize(buf.dist.len().max(size), 0);
    buf.code[n..size].fill(NONE);
    buf.dist[n..size].fill(START);
    buf.best.resize(buf.best.len().max((columns + 1) * S::N), 0);
    // SAFETY: a lane starts at `n` at most, so it reads less than
    // `columns + 64` elements behind that. `best` has a row per column.
    unsafe {
        let zero = S::splat(0);
        let one = S::splat(1);
        let (mut z, mut run, mut taken) = ([zero; M], [zero; M], [S::none(); M]);
        let (mut reached, mut best) = (zero, zero);
        let mut codes = Aligned([0; 4096]);
        let mut dists = Aligned([0; 4096]);
        for column in 0..=columns {
            let c = column % S::N;
            if c == 0 {
                S::transpose(buf.code.as_ptr().add(column), &from, &mut codes);
                S::transpose(buf.dist.as_ptr().add(column), &from, &mut dists);
            }
            let code = S::load(codes.0.as_ptr().add(c * S::N));
            let d = S::load(dists.0.as_ptr().add(c * S::N));
            S::store(buf.best.as_mut_ptr().add(column * S::N), best);
            let start = S::eq(d, S::splat(START));
            best = S::unless(start, best);
            reached = S::unless(start, reached);

            let adjacent = S::eq(d, one);
            let bonus = S::and(code, S::splat(15));
            let first = S::look_up(&t.first, bonus);
            let fresh = S::look_up(&t.fresh, bonus);
            let near = S::look_up(&t.near, bonus);
            let far = S::look_up(&t.far, bonus);
            let renew = S::look_up(&t.renew, bonus);
            // A row can match once the row before has.
            let rows = S::look_up(&t.rows, S::high_nibble(code));
            let active = S::and(S::or(S::add(reached, reached), one), rows);
            reached = S::or(reached, active);

            let mut left = S::sub(z[M - 1], d);
            for i in (1..M).rev() {
                let here = S::has(active, S::splat(1 << i));
                let up = S::sub(z[i - 1], d);
                let follows = S::both(taken[i - 1], adjacent);
                let new = S::add(up, S::pick_max(follows, near, run[i - 1], far));
                if i == M - 1 {
                    best = S::pick_max(here, best, new, best);
                } else {
                    // A match counts even if it is as good as the gap or one
                    // less, and then starts a gap of its own.
                    let take = S::ge(here, new, S::sub(left, S::splat(2)));
                    z[i] = S::pick(take, new, left);
                    run[i] = S::pick_max(follows, renew, run[i - 1], fresh);
                    taken[i] = take;
                }
                left = up;
            }
            // The first row takes every match, however good the gap.
            let here = S::has(active, one);
            z[0] = S::pick(here, first, left);
            run[0] = fresh;
            taken[0] = here;
        }
        for l in 0..S::N {
            for i in lots[l].clone() {
                let end = *buf.first.get_unchecked(i + 1) as usize - from[l];
                let best = *buf.best.get_unchecked(end * S::N + l) as u16;
                let some = best != 0 && items.get_unchecked(i).len != 0;
                *scores.get_unchecked_mut(i) = if some { best + 1 } else { 0 };
            }
        }
    }
}
