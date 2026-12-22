//! Scores items by fzf's recurrence, many side by side.
//!
//! First the text is boiled down to its *events*: the bytes that are pattern
//! characters, plus the first byte of every item. Only these have cells in
//! fzf's matrix that matter, and usually they are a fraction of the text. Then
//! the lanes of a vector walk as many stretches of the event list side by
//! side, each through its own items, so that no item waits for another and no
//! lane is idle.
use crate::layout::{Items, Layout};
use crate::plan::Plan;
use crate::simd::Simd;
use std::ops::Range;

/// Longest pattern handled here, and most different characters in it.
pub const MAX_ROWS: usize = 16;
const MAX_CHARS: usize = 15;
/// Up to this many rows, all scores fit into a byte. That is also the most
/// `whole` can do.
pub const MAX_ROWS_WHOLE: usize = 8;
/// Longest item: distances between events are kept in a byte.
pub const MAX_LEN: usize = 254;

/// The distance that marks the first event of an item. Longer than any real
/// one, it also makes every score left from the item before fall to zero.
const START: u8 = 255;
/// Marks a byte that is no pattern character.
pub const NO_CHAR: u8 = 255;

/// Bytes to load as vectors.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Aligned<const N: usize>(pub [u8; N]);

/// Lookup tables for one pattern. An event's code is a character number (or
/// the next free one for none) times 16, plus the rank of its bonus.
pub struct Tables {
    m: usize,
    /// The number of each character, or `NO_CHAR`.
    pub number: [u8; 256],
    /// The code for none.
    none: u8,
    /// For patterns of up to 8 characters: `low[b & 15] & high[b >> 4]` is not
    /// 0 if `b` is one of them.
    pub low: Aligned<64>,
    pub high: Aligned<64>,
    /// `grid[row[a] + b]` is the code of `b` after `a`, and `initial_row` the
    /// row for the first byte of an item.
    pub row: [u16; 256],
    pub initial_row: usize,
    pub grid: Box<[u8; 8 * 256]>,
    /// The same in two steps: character number times 16, plus class; class
    /// before times eight; and the rank of the bonus for both classes.
    pub now: Aligned<128>,
    pub before: Aligned<128>,
    pub rank: Aligned<64>,
    /// A byte to assume before items.
    pub initial: u8,
    /// By character number: the rows it is in, as bits, the first 8 and the
    /// next.
    rows: [Aligned<64>; 2],
    /// By bonus rank: the bonus plus various constants, see `walk`.
    first: Aligned<64>,
    fresh: Aligned<64>,
    near: Aligned<64>,
    far: Aligned<64>,
    renew: Aligned<64>,
    /// What scores in each row are short of, to fit into a byte.
    base: [u16; MAX_ROWS],
}

fn repeat(f: impl Fn(usize) -> u8) -> Aligned<64> {
    Aligned(std::array::from_fn(|i| f(i % 16)))
}

impl Tables {
    /// None if the pattern is too long.
    pub fn new(plan: &Plan) -> Option<Tables> {
        let m = plan.rows.len();
        if m > MAX_ROWS || plan.chars.len() > MAX_CHARS {
            return None;
        }
        let mut number = [NO_CHAR; 256];
        for (c, s) in plan.chars.iter().enumerate() {
            number[s.0[0] as usize] = c as u8;
            if c < plan.letters {
                number[s.0[0] as usize - 0x20] = c as u8;
            }
        }
        let none = (plan.chars.len() as u8) << 4;
        let nibbles = |key: fn(usize) -> usize| {
            let bits = |b: usize| if number[b] < 8 { 1 << number[b] } else { 0 };
            repeat(|n| (0..256).filter(|&b| key(b) == n).fold(0, |a, b| a | bits(b)))
        };
        const BONUS: [u8; 5] = [0, 7, 8, 9, 10];
        let class = &plan.pattern.tables.class;
        let rank = |before: usize, now: u8| {
            let b = plan.pair[before * 8 + now as usize];
            BONUS.iter().position(|&x| x == b).unwrap() as u8
        };
        let initial = plan.pattern.tables.initial;
        let grid = (0..8 * 256).map(|i| match (i / 256, i % 256) {
            (7, _) => none,
            (_, b) if number[b] == NO_CHAR => none,
            (before, b) => number[b] * 16 + rank(before, class[b]),
        });
        let now = |b: usize| if number[b] == NO_CHAR { none + 7 } else { number[b] * 16 + class[b] };
        let by_bonus = |f: fn(u8) -> u8| repeat(|r| BONUS.get(r).map_or(0, |&b| f(b)));
        let rows = |r: Range<usize>| repeat(|c| r.clone().fold(0, |a, i| a | ((plan.rows.get(i) == Some(&(c as u8))) as u8) << (i % 8)));
        Some(Tables {
            m,
            number,
            none,
            low: nibbles(|b| b & 15),
            high: nibbles(|b| b >> 4),
            row: class.map(|c| c as u16 * 256),
            initial_row: initial as usize * 256,
            grid: grid.collect::<Box<[u8]>>().try_into().unwrap(),
            now: Aligned(std::array::from_fn(now)),
            before: Aligned(std::array::from_fn(|b| class[b] * 8)),
            rank: Aligned(std::array::from_fn(|i| if i % 8 == 7 || i >= 56 { 0 } else { rank(i / 8, i as u8 % 8) })),
            initial: (0..128).find(|&b| class[b as usize] == initial).unwrap(),
            rows: [rows(0..8), rows(8..16)],
            first: by_bonus(|b| 15 + 2 * b),
            far: by_bonus(|b| 15 + b),
            near: by_bonus(|b| 17 + b),
            fresh: by_bonus(|b| 17 + b.max(4)),
            renew: by_bonus(|b| 17 + if b == 7 { 0 } else { b }),
            base: std::array::from_fn(|i| if m <= MAX_ROWS_WHOLE { 0 } else { BASE(i) }),
        })
    }
}

/// A row's scores are 36 + 26 per row before it, at most. One less, and no
/// more than 27 more, must fit into a byte.
#[allow(non_snake_case)]
const fn BASE(i: usize) -> u16 {
    (35 + 26 * i as u16).saturating_sub(228)
}
/// Results up to this may be the outcome of falling short of `BASE`.
const DOUBT: u8 = 24;

#[derive(Default)]
pub struct Buffers {
    /// The code of each event, its distance from the one before, and (from
    /// element 1 on, and only until `dist` is known) its position.
    code: Vec<u8>,
    dist: Vec<u8>,
    place: Vec<u8>,
    /// Bytes of the events and before them, if `code` is made from them.
    byte: Vec<u8>,
    before: Vec<u8>,
    /// The number of events.
    n: usize,
    /// For each block of 64 bytes of text, its events as a bit set and the
    /// number of events before it.
    blocks: Vec<(u64, u32)>,
    /// The first event of each item, and the number of events.
    first: Vec<u32>,
    /// The best score of each lane before each step.
    best: Vec<u8>,
    /// The best score of each item, 0 for none.
    result: Vec<u8>,
    /// The items that `add` was called for.
    added: Vec<u32>,
}

/// Where [`Simd::gather`] puts events.
#[derive(Clone, Copy)]
pub struct Out {
    pub code: *mut u8,
    pub place: *mut u8,
    pub byte: *mut u8,
    pub before: *mut u8,
}

impl Buffers {
    /// Makes room for `n` events, plus what the functions here and `Simd`
    /// write too many.
    #[inline(always)]
    fn room(&mut self, n: usize) -> Out {
        if self.code.len() < n + 192 {
            for v in [&mut self.code, &mut self.dist, &mut self.place, &mut self.byte, &mut self.before] {
                v.resize((n + 192).next_power_of_two(), 0);
            }
        }
        Out {
            code: self.code.as_mut_ptr(),
            place: self.place[1..].as_mut_ptr(),
            byte: self.byte.as_mut_ptr(),
            before: self.before.as_mut_ptr(),
        }
    }
}

/// Scores all items in the layout into `scores`, and marks matches in
/// `found`; there must be 64 scores for every element of it.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `layout`
/// made of them, for `MAX_LEN`. The pattern must have at most
/// `MAX_ROWS_WHOLE` characters.
#[inline(always)]
pub unsafe fn whole<S: Simd>(
    t: &Tables, items: Items, layout: &Layout, buf: &mut Buffers, scores: &mut [u16], found: &mut [u64],
) {
    let blocks = items.blocks();
    let out = buf.room(blocks * 64);
    buf.blocks.clear();
    buf.blocks.reserve(blocks + 1);
    buf.first.resize(items.spans.len() + 1, 0);
    // SAFETY: there is room for as many events as there are bytes, and the
    // items' positions are within the text.
    unsafe {
        let sets = buf.blocks.as_mut_ptr();
        let (mut n, mut borrow) = (0, false);
        for b in 0..blocks {
            let p = items.text.as_ptr().add(b * 64);
            S::prefetch(p.wrapping_add(1024));
            let (start, end) = (*layout.starts.get_unchecked(b), *layout.ends.get_unchecked(b));
            // The bits from each start to the next end.
            let (d, b1) = end.overflowing_sub(start);
            let (d, b2) = d.overflowing_sub(borrow as u64);
            borrow = b1 | b2;
            let set = S::members(t, p) & (d | end) | start;
            sets.add(b).write((set, n as u32));
            // Nothing is before the first block, item or not.
            S::gather(t, p, set, start | (b == 0) as u64, (b * 64) as u8, out, n);
            n += set.count_ones() as usize;
        }
        sets.add(blocks).write((0, n as u32));
        buf.n = n;
        S::encode(t, n, out);
        distances(buf);
        let (first, dist) = (buf.first.as_mut_ptr(), buf.dist.as_mut_ptr());
        for (i, s) in items.spans.iter().enumerate() {
            let (set, before) = *sets.add(s.off as usize / 64);
            let e = before + (set & !(!0 << (s.off % 64))).count_ones();
            *first.add(i) = e;
            *dist.add(e as usize) = START;
        }
        *first.add(items.spans.len()) = n as u32;
        score::<S>(t, items.spans.len(), buf);
        for (w, (found, scores)) in found.iter_mut().zip(scores.chunks_exact_mut(64)).enumerate() {
            *found = S::widen(buf.result.as_ptr().add(w * 64), scores.as_mut_ptr());
        }
    }
    buf.first.clear();
    buf.n = 0;
    if layout.partial {
        for (i, s) in items.spans.iter().enumerate() {
            let fits = (s.len.wrapping_sub(1) as usize) < MAX_LEN;
            found[i / 64] &= !((!fits as u64) << (i % 64));
        }
    }
}

/// Puts an item, `id`, on the list of those to score. `set` has the positions
/// in the text at `p` that are pattern characters, at least one.
///
/// # Safety
/// The CPU must support `S`, and 64 bytes from `p` on must be readable, or 128
/// if any of the latter half are in the set; and the byte before `p` unless
/// that is where the item starts.
#[inline(always)]
pub unsafe fn add<S: Simd>(t: &Tables, id: u32, p: *const u8, set: u128, buf: &mut Buffers) {
    let out = buf.room(buf.n + 128);
    buf.added.push(id);
    buf.first.push(buf.n as u32);
    for w in 0..2 {
        let part = (set >> (w * 64)) as u64;
        if w == 0 || part != 0 {
            // SAFETY: there is room, and the caller promises the rest.
            unsafe { S::gather(t, p.add(w * 64), part, (w == 0) as u64, w as u8 * 64, out, buf.n) };
            buf.n += part.count_ones() as usize;
        }
    }
}

/// Scores the items on the list, passes each and its score to `each`, and
/// empties the list. The score is none if it takes another algorithm.
///
/// # Safety
/// The CPU must support `S`.
#[inline(always)]
pub unsafe fn finish<S: Simd>(t: &Tables, buf: &mut Buffers, mut each: impl FnMut(u32, Option<u16>)) {
    if !buf.added.is_empty() {
        let out = buf.room(buf.n);
        // SAFETY: all events have been written.
        unsafe { S::encode(t, buf.n, out) };
        // SAFETY: the same.
        unsafe { distances(buf) };
        for &e in &buf.first {
            buf.dist[e as usize] = START;
        }
        buf.first.push(buf.n as u32);
        // SAFETY: the events are complete now.
        unsafe { score::<S>(t, buf.added.len(), buf) };
        let base = t.base[t.m - 1];
        for (&id, &r) in buf.added.iter().zip(&buf.result) {
            each(id, (base == 0 || r > DOUBT).then_some(base + r as u16));
        }
    }
    buf.added.clear();
    buf.first.clear();
    buf.n = 0;
}

/// Fills in `dist` from `place`.
#[inline(always)]
unsafe fn distances(buf: &mut Buffers) {
    let (place, dist) = (buf.place.as_ptr(), buf.dist.as_mut_ptr());
    // SAFETY: there is room for a few more than all events.
    unsafe {
        for e in (0..buf.n).step_by(64) {
            for k in e..e + 64 {
                *dist.add(k) = (*place.add(k + 1)).wrapping_sub(*place.add(k));
            }
        }
        *dist.add(buf.n) = START;
    }
}

/// Computes `result` for `count` items from the events.
#[inline(always)]
unsafe fn score<S: Simd>(t: &Tables, count: usize, buf: &mut Buffers) {
    // SAFETY: passed on.
    unsafe {
        match t.m {
            2 => walk::<S, 2>(t, count, buf),
            3 => walk::<S, 3>(t, count, buf),
            4 => walk::<S, 4>(t, count, buf),
            5 => walk::<S, 5>(t, count, buf),
            6 => walk::<S, 6>(t, count, buf),
            7 => walk::<S, 7>(t, count, buf),
            8 => walk::<S, 8>(t, count, buf),
            _ => walk::<S, 0>(t, count, buf),
        }
    }
}

/// Runs fzf's recurrence over the events, `S::N` stretches at a time. `M` is
/// the number of rows, or 0 for any number above 8.
///
/// Between events a score falls by one per position. What each row keeps is
/// `z`, one less than the score where its character last matched, minus the
/// distance since: the score with a gap open, for the next row to add to. In
/// the position right after a match, that is two short of the score itself;
/// `near` has these two more than `far`. The bonus of the run that ends at the
/// last event is in `run`, plus the same constant as `near`.
#[inline(always)]
unsafe fn walk<S: Simd, const M: usize>(t: &Tables, count: usize, buf: &mut Buffers) {
    let m = if M == 0 { t.m } else { M };
    // SAFETY (of all below): a lane starts at `n` at most, so it reads less
    // than `columns + 64` elements behind that. `best` has a row per column,
    // `first` and `result` an element per item.
    unsafe {
        let n = buf.n;
        let first = &buf.first[..count + 1];
        // Each lane takes the items that start in its share of the events.
        let mut from = [0; 64];
        let mut lots = [const { 0..0 }; 64];
        let mut columns = 0;
        let mut start = 0;
        for l in 0..S::N {
            let limit = ((l + 1) * n / S::N) as u32;
            let end = if l + 1 == S::N { count } else { start + first[start..count].partition_point(|&f| f < limit) };
            lots[l] = start..end;
            from[l] = first[start] as usize;
            columns = columns.max(first[end] as usize - from[l]);
            start = end;
        }
        // Lanes that are done read on, through events of the next one.
        let size = n + 1 + columns + 64;
        buf.code.resize(buf.code.len().max(size), 0);
        buf.dist.resize(buf.dist.len().max(size), 0);
        buf.code[n..size].fill(t.none);
        buf.dist[n..size].fill(START);
        buf.best.resize(buf.best.len().max((columns + 1) * S::N), 0);
        buf.result.resize(buf.result.len().max(count + 64), 0);

        let (code, dist, bests) = (buf.code.as_ptr(), buf.dist.as_ptr(), buf.best.as_mut_ptr());
        let zero = S::splat(0);
        let one = S::splat(1);
        let two = S::splat(2);
        let (mut z, mut run, mut taken) = ([zero; MAX_ROWS], [zero; MAX_ROWS], [S::none(); MAX_ROWS]);
        let (mut reached, mut reached2, mut best) = (zero, zero, zero);
        let mut codes = Aligned([0; 4096]);
        let mut dists = Aligned([0; 4096]);
        for column in 0..=columns {
            let c = column % S::N;
            if c == 0 {
                S::transpose(code.add(column), &from, &mut codes);
                S::transpose(dist.add(column), &from, &mut dists);
            }
            let code = S::load(codes.0.as_ptr().add(c * S::N));
            let d = S::load(dists.0.as_ptr().add(c * S::N));
            S::store(bests.add(column * S::N), best);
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
            let char = S::high_nibble(code);
            let active = S::and(S::or(S::add(reached, reached), one), S::look_up(&t.rows[0], char));
            let mut active2 = zero;
            if M == 0 {
                reached2 = S::unless(start, reached2);
                let carry = S::unless(S::eq(S::max(reached, S::splat(127)), S::splat(127)), one);
                active2 = S::and(S::or(S::add(reached2, reached2), carry), S::look_up(&t.rows[1], char));
                reached2 = S::or(reached2, active2);
            }
            reached = S::or(reached, active);

            let mut left = S::sub(z[m - 1], d);
            for i in (1..m).rev() {
                let here = S::has(if i < 8 { active } else { active2 }, S::splat(1 << (i % 8)));
                let up = S::sub(z[i - 1], d);
                let follows = S::both(taken[i - 1], adjacent);
                let mut new = S::add(up, S::pick_max(follows, near, run[i - 1], far));
                if M == 0 {
                    new = S::sub(new, S::splat((t.base[i] - t.base[i - 1]) as u8));
                }
                if i == m - 1 {
                    // This is where it stops being one less.
                    best = S::pick_max(here, best, S::add(new, one), best);
                } else {
                    // A match counts even if it is as good as the gap or one
                    // less, and then starts a gap of its own.
                    let take = S::ge(here, new, S::sub(left, two));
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
        let first = buf.first.as_ptr();
        let result = buf.result.as_mut_ptr();
        for l in 0..S::N {
            for i in lots[l].clone() {
                let end = *first.add(i + 1) as usize - from[l];
                *result.add(i) = *bests.add(end * S::N + l);
            }
        }
    }
}
