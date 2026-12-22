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
    /// All characters are letters. Making any others lower case then does no
    /// harm, unless it makes letters of them.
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

#[derive(Default)]
pub struct Buffers {
    /// The items by length, with room for all of them in each bin.
    bins: Vec<u32>,
}

/// Appends those of `wanted` that match to `hits`, in any order. Those that
/// are too long go to `long` unseen.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `wanted`
/// yield valid indices, not more than `count`.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    t: &Tables, items: Items, wanted: impl Iterator<Item = u32>, count: usize, buf: &mut Buffers,
    hits: &mut Vec<u32>, long: &mut Vec<u32>,
) {
    if buf.bins.len() < BINS * count {
        buf.bins.resize(BINS * count, 0);
    }
    let bins = buf.bins.as_mut_ptr();
    let mut used = [0; BINS];
    for i in wanted {
        // SAFETY: the index is valid, and no bin gets more than `count`.
        unsafe {
            let span = *items.spans.get_unchecked(i as usize);
            let last = (span.len as usize).wrapping_sub(1);
            if last >= MAX_LEN {
                if span.len > 0 {
                    long.push(i);
                }
                continue;
            }
            let p = items.text.as_ptr().add(span.off as usize);
            S::prefetch(p);
            S::prefetch(p.add(last));
            let n = used.get_unchecked_mut(last / STEP);
            bins.add(last / STEP * count + *n).write(i);
            *n += 1;
        }
    }
    // SAFETY: this moves each bin down to where the ones before it end, and
    // the items there are valid.
    unsafe {
        let mut n = 0;
        for (b, &used) in used.iter().enumerate() {
            std::ptr::copy(bins.add(b * count), bins.add(n), used);
            n += used;
        }
        hits.reserve(n);
        for ids in std::slice::from_raw_parts(bins, n).chunks(S::N * S::WAYS) {
            match t.fold {
                Fold::No => group::<S, 0>(t, items, ids, hits),
                Fold::Letters => group::<S, 1>(t, items, ids, hits),
                Fold::Yes => group::<S, 2>(t, items, ids, hits),
            }
        }
    }
}

/// Does the same for up to `S::N * S::WAYS` items of 1 to `MAX_LEN` bytes.
#[inline(always)]
unsafe fn group<S: Simd, const FOLD: u8>(t: &Tables, items: Items, ids: &[u32], hits: &mut Vec<u32>) {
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
                        is = S::ge(is, S::load(len.0.as_ptr().add(w * S::N)), S::splat((at + c + 1).min(255) as u8));
                    }
                    found[w] = S::count(is, found[w]);
                }
            }
        }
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
