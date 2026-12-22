//! Finds the items that match, many side by side.
//!
//! Items of similar length get a lane each, and their text is transposed: a
//! vector then holds the same column of all of them. Each lane counts how much
//! of the pattern its item has up to there.
use crate::layout::Items;
use crate::plan::Plan;
use crate::simd::{Aligned, Simd};

/// Longest item handled here.
pub const MAX_LEN: usize = 254;
/// Columns transposed at a time. Items are sorted by how many times that they
/// are long.
const STEP: usize = 16;
const BINS: usize = MAX_LEN.div_ceil(STEP);
/// The most items that are ever done at once.
const MOST: usize = 128;

pub struct Tables {
    /// The character to look for after so many have been found, and then one
    /// that does not occur.
    need: Aligned<64>,
    rows: usize,
    fold: Fold,
}

#[derive(Clone, Copy, PartialEq)]
enum Fold {
    No,
    /// To lower case by setting a bit. That changes other bytes too, but makes
    /// no letters of them, so it will do if the pattern is all letters.
    Letters,
    Yes,
}

impl Tables {
    /// Looks for no more than the first `max` characters.
    pub fn new(plan: &Plan, max: usize) -> Tables {
        let p = &plan.pattern;
        let rows = p.bytes.len().min(max).min(63);
        let need = |i: usize| if i < rows { p.bytes[i] } else { 255 };
        let fold = match p.case_sensitive {
            true => Fold::No,
            false if p.bytes.iter().all(|b| b.is_ascii_lowercase()) => Fold::Letters,
            false => Fold::Yes,
        };
        Tables { need: Aligned(std::array::from_fn(need)), rows, fold }
    }
}

/// The items of one length, waiting for a group to be complete.
#[derive(Clone, Copy)]
struct Bin {
    ids: [u32; MOST],
    n: usize,
}

pub struct Buffers {
    bins: Box<[Bin; BINS]>,
}

impl Default for Buffers {
    fn default() -> Self {
        Buffers { bins: Box::new([Bin { ids: [0; MOST], n: 0 }; BINS]) }
    }
}

/// Appends those of `wanted` that match to `hits`, in any order. Those that
/// are too long go to `long` unseen.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `wanted`
/// yield valid indices.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    t: &Tables,
    items: Items,
    wanted: impl Iterator<Item = u32>,
    buf: &mut Buffers,
    hits: &mut Vec<u32>,
    long: &mut Vec<u32>,
) {
    // SAFETY: passed on.
    unsafe {
        match t.fold {
            Fold::No => sort::<S, 0>(t, items, wanted, buf, hits, long),
            Fold::Letters => sort::<S, 1>(t, items, wanted, buf, hits, long),
            Fold::Yes => sort::<S, 2>(t, items, wanted, buf, hits, long),
        }
    }
}

/// Puts items in bins, and has groups worked on as soon as they are complete.
#[inline(always)]
unsafe fn sort<S: Simd, const FOLD: u8>(
    t: &Tables,
    items: Items,
    wanted: impl Iterator<Item = u32>,
    buf: &mut Buffers,
    hits: &mut Vec<u32>,
    long: &mut Vec<u32>,
) {
    let size = S::N * S::WAYS;
    for i in wanted {
        // SAFETY: the index is valid.
        let span = unsafe { *items.spans.get_unchecked(i as usize) };
        let last = (span.len as usize).wrapping_sub(1);
        if last >= MAX_LEN {
            if span.len > 0 {
                long.push(i);
            }
            continue;
        }
        let p = items.text.as_ptr().wrapping_add(span.off as usize);
        S::prefetch(p);
        S::prefetch(p.wrapping_add(last));
        // SAFETY: `last` is below `MAX_LEN`, and `n` below `size`.
        unsafe {
            let bin = buf.bins.get_unchecked_mut(last / STEP);
            *bin.ids.get_unchecked_mut(bin.n) = i;
            bin.n += 1;
            if bin.n == size {
                bin.n = 0;
                group::<S, FOLD>(t, items, &bin.ids[..size], hits);
            }
        }
    }
    // What is left shares groups with items of about the same length.
    let mut ids = [0; MOST];
    let mut n = 0;
    for bin in buf.bins.iter_mut() {
        for &i in &bin.ids[..std::mem::take(&mut bin.n)] {
            ids[n] = i;
            n += 1;
            if n == size {
                n = 0;
                // SAFETY: passed on.
                unsafe { group::<S, FOLD>(t, items, &ids[..size], hits) };
            }
        }
    }
    if n > 0 {
        // SAFETY: passed on.
        unsafe { group::<S, FOLD>(t, items, &ids[..n], hits) };
    }
}

/// Appends those that match of up to `S::N * S::WAYS` items of 1 to `MAX_LEN`
/// bytes. `FOLD` is `t.fold` as a number.
#[inline(always)]
unsafe fn group<S: Simd, const FOLD: u8>(
    t: &Tables,
    items: Items,
    ids: &[u32],
    hits: &mut Vec<u32>,
) {
    const { assert!(S::N * S::WAYS <= MOST && MOST / 16 <= 8) };
    let mut from = [0; MOST];
    let mut len = Aligned([0; MOST]);
    let (mut shortest, mut longest) = (MAX_LEN, 0);
    for (l, &i) in ids.iter().enumerate() {
        // SAFETY: the caller promises valid indices.
        let span = unsafe { *items.spans.get_unchecked(i as usize) };
        from[l] = span.off;
        len.0[l] = span.len as u8;
        shortest = shortest.min(span.len as usize);
        longest = longest.max(span.len as usize);
    }
    let text = items.text.as_ptr();
    // SAFETY: reading `STEP` bytes behind an item's end hits the text or its
    // pad. Where columns are further behind, the text's last ones are read
    // instead; they do not count anyway.
    unsafe {
        let mut found = [S::splat(0); 8];
        let mut columns = [[S::splat(0); STEP]; 8];
        for at in (0..longest).step_by(STEP) {
            let inside = at + STEP <= shortest;
            if inside {
                for w in 0..S::WAYS {
                    columns[w] = S::columns(text.add(at), from.as_ptr().add(w * S::N));
                }
            } else {
                let most = items.text.len() - STEP;
                let mut now = [0; MOST];
                for l in 0..S::N * S::WAYS {
                    now[l] = (from[l] as usize + at).min(most) as u32;
                }
                for w in 0..S::WAYS {
                    columns[w] = S::columns(text, now.as_ptr().add(w * S::N));
                }
            }
            for c in 0..STEP {
                for w in 0..S::WAYS {
                    let v = columns[w][c];
                    let v = match FOLD {
                        0 => v,
                        1 => S::or(v, S::splat(0x20)),
                        _ => S::lower(v),
                    };
                    let mut is = S::eq(v, S::nth(&t.need, found[w]));
                    if !inside {
                        is = S::ge(
                            is,
                            S::load(len.0.as_ptr().add(w * S::N)),
                            S::splat((at + c + 1).min(255) as u8),
                        );
                    }
                    found[w] = S::count(is, found[w]);
                }
            }
        }
        hits.reserve(ids.len());
        let mut n = hits.len();
        for w in 0..S::WAYS {
            let mut set = S::lanes(S::eq(found[w], S::splat(t.rows as u8)));
            while set != 0 {
                let l = w * S::N + set.trailing_zeros() as usize;
                set &= set - 1;
                // Lanes to spare are the last ones.
                if l < ids.len() {
                    hits.as_mut_ptr().add(n).write(*ids.get_unchecked(l));
                    n += 1;
                }
            }
        }
        hits.set_len(n);
    }
}
