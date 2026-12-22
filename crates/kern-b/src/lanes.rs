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
use crate::simd::{Aligned, Sets, Simd, repeat};
use std::hint::select_unpredictable;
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
const NO_CHAR: u8 = 255;

/// Lookup tables for one pattern. An event's code is a character number (or
/// the next free one for none) times 16, plus the rank of its bonus.
pub struct Tables {
    m: usize,
    /// The code for none.
    none: u8,
    chars: Sets<1>,
    /// The first and last character of the pattern, and whether they also
    /// match their upper case forms.
    edges: [(u8, bool); 2],
    /// What makes up a code, by character: its number times 16, plus its class;
    /// the class of the one before, times eight; and the rank of the bonus for
    /// both classes.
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
}

impl Tables {
    /// None if the pattern is too long.
    pub fn new(plan: &Plan) -> Option<Tables> {
        let m = plan.rows.len();
        if m > MAX_ROWS || plan.chars.len() > MAX_CHARS {
            return None;
        }
        let mut number = [NO_CHAR; 256];
        for (c, &b) in plan.chars.iter().enumerate() {
            number[b as usize] = c as u8;
            if plan.folds(b) {
                number[b.to_ascii_uppercase() as usize] = c as u8;
            }
        }
        let none = (plan.chars.len() as u8) << 4;
        const BONUS: [u8; 5] = [0, 7, 8, 9, 10];
        let class = &plan.pattern.tables.class;
        let rank = |before: usize, now: u8| {
            let b = plan.pair[before * 8 + now as usize];
            BONUS.iter().position(|&x| x == b).unwrap() as u8
        };
        let initial = plan.pattern.tables.initial;
        let now =
            |b: usize| if number[b] == NO_CHAR { none + 7 } else { number[b] * 16 + class[b] };
        let by_bonus = |f: fn(u8) -> u8| repeat(|r| BONUS.get(r).map_or(0, |&b| f(b)));
        let rows = |r: Range<usize>| {
            repeat(|c| {
                r.clone()
                    .fold(0, |a, i| a | ((plan.rows.get(i) == Some(&(c as u8))) as u8) << (i % 8))
            })
        };
        Some(Tables {
            m,
            none,
            chars: Sets::new(|_, b| number[b as usize] != NO_CHAR),
            edges: [0, m - 1].map(|i| (plan.pattern.bytes[i], plan.folds(plan.pattern.bytes[i]))),
            now: Aligned(std::array::from_fn(now)),
            before: Aligned(std::array::from_fn(|b| class[b] * 8)),
            rank: Aligned(std::array::from_fn(|i| {
                if i % 8 == 7 || i >= 56 { 0 } else { rank(i / 8, i as u8 % 8) }
            })),
            initial: (0..128).find(|&b| class[b as usize] == initial).unwrap(),
            rows: [rows(0..8), rows(8..16)],
            first: by_bonus(|b| 15 + 2 * b),
            far: by_bonus(|b| 15 + b),
            near: by_bonus(|b| 17 + b),
            fresh: by_bonus(|b| 17 + b.max(4)),
            renew: by_bonus(|b| 17 + if b == 7 { 0 } else { b }),
        })
    }
}

/// A row's scores are 36 + 26 per row before it, at most. One less, and no
/// more than 27 more, must fit into a byte.
#[allow(non_snake_case)]
const fn BASE(i: usize) -> u16 {
    (35 + 26 * i as u16).saturating_sub(228)
}
const _: () = assert!(BASE(MAX_ROWS_WHOLE - 1) == 0);
/// Results up to this may be the outcome of falling short of `BASE`.
const DOUBT: u8 = 24;

#[derive(Default)]
pub struct Buffers {
    /// The code of each event, its distance from the one before, and (from
    /// element 1 on, and only until `dist` is known) its position.
    code: Vec<u8>,
    dist: Vec<u8>,
    place: Vec<u8>,
    /// The events' bytes and those before them, which `code` is made of.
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
    /// write too many. Keeps the ones there are.
    #[inline(always)]
    fn room(&mut self, n: usize) -> Out {
        if self.code.len() < n + 192 {
            for v in
                [&mut self.code, &mut self.dist, &mut self.place, &mut self.byte, &mut self.before]
            {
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
    t: &Tables,
    items: Items,
    layout: &Layout,
    buf: &mut Buffers,
    scores: &mut [u16],
    found: &mut [u64],
) {
    let blocks = items.blocks();
    let out = buf.room(blocks * 64);
    buf.blocks.clear();
    buf.blocks.reserve(blocks + 1);
    buf.first.resize(items.spans.len() + 1, 0);
    let head = items.head(t.initial);
    // SAFETY: there is room for as many events as there are bytes, and the
    // items' positions are within the text.
    unsafe {
        let sets = buf.blocks.as_mut_ptr();
        let starts = layout.starts.as_ptr();
        let ends = layout.ends.as_ptr();
        let (mut n, mut borrow) = (0, false);
        for b in 0..blocks {
            let p = items.text.as_ptr().add(b * 64);
            S::prefetch(p.wrapping_add(1024));
            let p = if b == 0 { head.as_ptr().add(1) } else { p };
            let (start, end) = (*starts.add(b), *ends.add(b));
            // The bits from each start to the next end.
            let (d, b1) = end.overflowing_sub(start);
            let (d, b2) = d.overflowing_sub(borrow as u64);
            borrow = b1 | b2;
            let set = S::within(p, &t.chars)[0] & (d | end) | start;
            sets.add(b).write((set, n as u32));
            n = S::gather(p, set, (b * 64) as u8, out, n);
        }
        sets.add(blocks).write((0, n as u32));
        buf.n = n;
        distances(buf);
        let (first, dist) = (buf.first.as_mut_ptr(), buf.dist.as_mut_ptr());
        for (i, s) in items.spans.iter().enumerate() {
            let (set, before) = *sets.add(s.off as usize / 64);
            let e = before + (set & !(!0 << (s.off % 64))).count_ones();
            *first.add(i) = e;
            *dist.add(e as usize) = START;
            *out.before.add(e as usize) = t.initial;
        }
        S::encode(t, n, out);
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

/// Puts an item that matches on the list of those to score.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `id` be
/// the index of one with 1 to `MAX_LEN` bytes.
#[inline(always)]
pub unsafe fn add<S: Simd>(t: &Tables, items: Items, id: u32, buf: &mut Buffers) {
    let out = buf.room(buf.n + 256);
    buf.added.push(id);
    buf.first.push(buf.n as u32);
    // SAFETY: there is room, and each block starts within the item.
    unsafe {
        let span = *items.spans.get_unchecked(id as usize);
        let (p, len) = (items.text.as_ptr().add(span.off as usize), span.len as usize);
        let words = len.div_ceil(64);
        let mut sets = [0; 4];
        let mut open = 0;
        let mut last = 0;
        for w in 0..words {
            let q = p.add(w * 64);
            let there = if w + 1 == words { !0 >> (words * 64 - len) } else { !0 };
            let first = S::find(q, t.edges[0].0, t.edges[0].1);
            // Before the first row's first occurrence nothing counts,
            open |= first | first.wrapping_neg();
            sets[w] = S::within(q, &t.chars)[0] & open & there;
            open = if open != 0 { !0 } else { 0 };
            let ends = S::find(q, t.edges[1].0, t.edges[1].1) & there;
            last = if ends != 0 { w * 64 + 63 - ends.leading_zeros() as usize } else { last };
        }
        // `gather` needs a byte before each block. If the item's first one
        // is an event, it is not what is in the text.
        let head;
        let start = if span.off > 0 {
            p
        } else {
            head = items.head(t.initial);
            head.as_ptr().add(1)
        };
        // and nothing behind the last row's last one.
        for w in 0..=last / 64 {
            let set = sets[w] & if w == last / 64 { !0 >> (63 - last % 64) } else { !0 };
            let q = if w == 0 { start } else { p.add(w * 64) };
            let n = buf.n;
            buf.n = S::gather(q, set, w as u8 * 64, out, n);
            if w == 0 {
                let before = out.before.add(n);
                *before = select_unpredictable(set & 1 == 1, t.initial, *before);
            }
        }
    }
}

/// Scores the items on the list, passes each and its score to `each`, and
/// empties the list. The score is none if it takes another algorithm.
///
/// # Safety
/// The CPU must support `S`.
#[inline(always)]
pub unsafe fn finish<S: Simd>(
    t: &Tables,
    buf: &mut Buffers,
    mut each: impl FnMut(u32, Option<u16>),
) {
    if !buf.added.is_empty() {
        let out = buf.room(buf.n);
        // SAFETY: all events have been written.
        unsafe { distances(buf) };
        for &e in &buf.first {
            buf.dist[e as usize] = START;
        }
        // SAFETY: the same.
        unsafe { S::encode(t, buf.n, out) };
        buf.first.push(buf.n as u32);
        // SAFETY: the events are complete now.
        unsafe { score::<S>(t, buf.added.len(), buf) };
        let base = BASE(t.m - 1);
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
            9 => walk::<S, 9>(t, count, buf),
            10 => walk::<S, 10>(t, count, buf),
            11 => walk::<S, 11>(t, count, buf),
            12 => walk::<S, 12>(t, count, buf),
            13 => walk::<S, 13>(t, count, buf),
            14 => walk::<S, 14>(t, count, buf),
            15 => walk::<S, 15>(t, count, buf),
            16 => walk::<S, 16>(t, count, buf),
            _ => unreachable!(),
        }
    }
}

/// Runs fzf's recurrence over the events, `S::N` stretches at a time. `M` is
/// the number of rows.
///
/// Between events a score falls by one per position. What each row keeps is
/// `z`, one less than the score where its character last matched, minus the
/// distance since: the score with a gap open, for the next row to add to. In
/// the position right after a match, that is two short of the score itself;
/// `near` has these two more than `far`. The bonus of the run that ends at the
/// last event is in `run`, plus the same constant as `near`.
// Without optimization, variables do not share stack space, and those of all
// instances in one function would be too much for a thread.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
unsafe fn walk<S: Simd, const M: usize>(t: &Tables, count: usize, buf: &mut Buffers) {
    // SAFETY (of all below): a lane starts at `n` at most, so it reads less
    // than `columns + 64` elements behind that. `best` has a row per column,
    // `first` and `result` an element per item.
    unsafe {
        let n = buf.n;
        let lots = Lots::new::<S>(&buf.first[..count + 1]);
        let columns = lots.columns;
        // Lanes that are done read on, through events of the next one.
        let size = n + 1 + columns + 64;
        buf.room(size);
        buf.code[n..size].fill(t.none);
        buf.dist[n..size].fill(START);
        buf.best.resize(buf.best.len().max((columns + 1) * S::N), 0);
        buf.result.resize(buf.result.len().max(count + 64), 0);

        let (code, dist, bests) = (buf.code.as_ptr(), buf.dist.as_ptr(), buf.best.as_mut_ptr());
        let zero = S::splat(0);
        let one = S::splat(1);
        let two = S::splat(2);
        let (mut z, mut run, mut taken) =
            ([zero; MAX_ROWS], [zero; MAX_ROWS], [S::none(); MAX_ROWS]);
        let (mut reached, mut reached2, mut best) = (zero, zero, zero);
        let mut codes = Aligned([0; 4096]);
        let mut dists = Aligned([0; 4096]);
        for column in 0..=columns {
            let c = column % S::N;
            if c == 0 {
                S::transpose(code.add(column), &lots.from, &mut codes);
                S::transpose(dist.add(column), &lots.from, &mut dists);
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
            if M > 8 {
                reached2 = S::unless(start, reached2);
                let carry = S::unless(S::eq(S::max(reached, S::splat(127)), S::splat(127)), one);
                active2 =
                    S::and(S::or(S::add(reached2, reached2), carry), S::look_up(&t.rows[1], char));
                reached2 = S::or(reached2, active2);
            }
            reached = S::or(reached, active);

            // What row i gets from the one before at a match.
            macro_rules! step {
                ($i:expr) => {{
                    let up = S::sub(z[$i - 1], d);
                    let follows = S::both(taken[$i - 1], adjacent);
                    let new = S::add(up, S::pick_max(follows, near, run[$i - 1], far));
                    let new = if $i < 8 {
                        new
                    } else {
                        S::sub(new, S::splat((BASE($i) - BASE($i - 1)) as u8))
                    };
                    (up, follows, new)
                }};
            }
            macro_rules! here {
                ($i:expr) => {
                    S::has(if $i < 8 { active } else { active2 }, S::splat(1 << ($i % 8)))
                };
            }
            // The last row need not be kept. This is where the score stops
            // being one less.
            let (mut left, _, new) = step!(M - 1);
            best = S::pick_max(here!(M - 1), best, S::add(new, one), best);
            // A match counts even if it is as good as the gap or one less, and
            // then starts a gap of its own.
            macro_rules! row {
                ($i:expr) => {
                    let (up, follows, new) = step!($i);
                    let take = S::ge(here!($i), new, S::sub(left, two));
                    z[$i] = S::pick(take, new, left);
                    run[$i] = S::pick_max(follows, renew, run[$i - 1], fresh);
                    taken[$i] = take;
                    left = up;
                };
            }
            // Spelled out, lest the compiler make a loop of it.
            macro_rules! rows {
                ($($i:literal)*) => { $(if $i < M - 1 { row!($i); })* };
            }
            rows!(14 13 12 11 10 9 8 7 6 5 4 3 2 1);
            // The first row takes every match, however good the gap.
            let here = S::has(active, one);
            z[0] = S::pick(here, first, left);
            run[0] = fresh;
            taken[0] = here;
        }
        let first = buf.first.as_ptr();
        let result = buf.result.as_mut_ptr();
        for l in 0..S::N {
            for i in lots.items(l) {
                let end = *first.add(i + 1) as usize - lots.from[l] as usize;
                *result.add(i) = *bests.add(end * S::N + l);
            }
        }
    }
}

/// How items are dealt out to lanes.
struct Lots {
    /// Where each lane begins to read.
    from: [u32; 64],
    /// The first item of each lane, and of the next one.
    first: [usize; 65],
    /// How much the busiest lane has to read.
    columns: usize,
}

impl Lots {
    /// For items that start at the given places, in ascending order, with the
    /// end of the last one behind.
    #[inline(always)]
    fn new<S: Simd>(starts: &[u32]) -> Lots {
        let count = starts.len() - 1;
        let n = starts[count] as usize;
        let mut lots = Lots { from: [0; 64], first: [0; 65], columns: 0 };
        let mut start = 0;
        for l in 0..S::N {
            let limit = ((l + 1) * n / S::N) as u32;
            let more = starts[start..count].partition_point(|&s| s < limit);
            let end = if l + 1 == S::N { count } else { start + more };
            lots.from[l] = starts[start];
            lots.columns = lots.columns.max(starts[end] as usize - starts[start] as usize);
            start = end;
            lots.first[l + 1] = end;
        }
        lots
    }
    #[inline(always)]
    fn items(&self, l: usize) -> Range<usize> {
        self.first[l]..self.first[l + 1]
    }
}
