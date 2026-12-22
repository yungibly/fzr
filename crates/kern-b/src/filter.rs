//! Finds the items that match, many side by side.
//!
//! The items in question are copied next to each other. Then the lanes of a
//! vector walk as many stretches of that text side by side, each counting how
//! much of the pattern its item has so far.
use crate::layout::Items;
use crate::plan::Plan;
use crate::simd::{Aligned, Simd};

/// Longest item handled here, so that no lane has much more to do than others.
pub const MAX_LEN: usize = 254;

/// Marks the first byte of an item in the copy.
const START: u8 = 0x80;

pub struct Tables {
    /// The character to look for after so many have been found, and then one
    /// that does not occur.
    need: Aligned<64>,
    rows: usize,
    folds: bool,
}

impl Tables {
    /// Looks for no more than the first `max` characters.
    pub fn new(plan: &Plan, max: usize) -> Tables {
        let p = &plan.pattern;
        let rows = p.bytes.len().min(max).min(63);
        let need = |i: usize| if i < rows { p.bytes[i] } else { 255 };
        Tables { need: Aligned(std::array::from_fn(need)), rows, folds: !p.case_sensitive }
    }
}

#[derive(Default)]
pub struct Buffers {
    /// The copied items, and where in `text` each starts, and the last ends.
    ids: Vec<u32>,
    starts: Vec<u32>,
    text: Vec<u8>,
    /// Before each step, which lanes have found everything.
    done: Vec<u8>,
}

/// Appends those of `wanted` that match to `hits`, in order. Those that are
/// too long go to `long` unseen.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `wanted`
/// yield valid indices, not more than `count`.
#[inline(always)]
pub unsafe fn run<S: Simd>(
    t: &Tables, items: Items, wanted: impl Iterator<Item = u32>, count: usize, buf: &mut Buffers,
    hits: &mut Vec<u32>, long: &mut Vec<u32>,
) {
    let room = items.text.len() + MAX_LEN + 128;
    if buf.text.len() < room {
        buf.text.resize(room, 0);
    }
    buf.ids.clear();
    buf.starts.clear();
    buf.ids.reserve(count + 1);
    buf.starts.reserve(count + 1);
    let (ids, starts) = (buf.ids.as_mut_ptr(), buf.starts.as_mut_ptr());
    let to = buf.text.as_mut_ptr();
    let (mut k, mut n) = (0, 0);
    // SAFETY: items take no more room in the copy than in the text, plus 128
    // bytes for what is written too much. What is read lies in the text or its
    // pad, as the comments say.
    unsafe {
        for i in wanted {
            let span = *items.spans.get_unchecked(i as usize);
            let len = span.len as usize;
            let p = items.text.as_ptr().add(span.off as usize);
            S::prefetch(p.wrapping_add(512));
            if len > MAX_LEN {
                long.push(i);
                continue;
            }
            // Most items take one or two blocks, and that is hard to predict.
            let sure = if span.off as usize + 128 <= items.text.len() { 2 } else { 0 };
            for w in 0..sure {
                S::copy(p.add(w * 64), t.folds, to.add(n + w * 64));
            }
            // These start within the item.
            for w in sure..len.div_ceil(64) {
                S::copy(p.add(w * 64), t.folds, to.add(n + w * 64));
            }
            *to.add(n) |= START;
            ids.add(k).write(i);
            starts.add(k).write(n as u32);
            k += (len != 0) as usize;
            n += len;
        }
        starts.add(k).write(n as u32);
        buf.ids.set_len(k);
        buf.starts.set_len(k + 1);
        hits.reserve(k + 1);

        // Each lane takes the items that start in its share of the text.
        let lots = Lots::new::<S>(&buf.starts);
        // Lanes that are done read on.
        let room = n + lots.columns + 64;
        if buf.text.len() < room {
            buf.text.resize(room, 0);
        }
        let text = buf.text.as_ptr();
        let size = (lots.columns + 1) * S::KEPT;
        if buf.done.len() < size + 64 {
            buf.done.resize(size + 64, 0);
        }
        let done = buf.done.as_mut_ptr();
        let rows = S::splat(t.rows as u8);
        let mut found = S::splat(0);
        let mut tile = Aligned([0; 4096]);
        for column in 0..=lots.columns {
            let c = column % S::N;
            if c == 0 {
                S::transpose(text.add(column), &lots.from, &mut tile);
            }
            let byte = S::load(tile.0.as_ptr().add(c * S::N));
            S::keep(S::eq(found, rows), done.add(column * S::KEPT));
            found = S::unless(S::has(byte, S::splat(START)), found);
            let need = S::nth(&t.need, found);
            found = S::count(S::eq(S::and(byte, S::splat(!START)), need), found);
        }
        let out = hits.as_mut_ptr();
        let mut h = hits.len();
        for l in 0..S::N {
            for k in lots.items(l) {
                let end = *buf.starts.get_unchecked(k + 1) as usize - lots.from[l];
                out.add(h).write(*buf.ids.get_unchecked(k));
                h += S::kept(done.add(end * S::KEPT), l) as usize;
            }
        }
        hits.set_len(h);
    }
}

/// How items are dealt out to lanes.
pub struct Lots {
    /// Where each lane begins to read.
    pub from: [usize; 64],
    /// The first item of each lane, and of the next one.
    first: [usize; 65],
    /// How much the busiest lane has to read.
    pub columns: usize,
}

impl Lots {
    /// For items that start at the given places, in ascending order, with the
    /// end of the last one behind.
    #[inline(always)]
    pub fn new<S: Simd>(starts: &[u32]) -> Lots {
        let count = starts.len() - 1;
        let n = starts[count] as usize;
        let mut lots = Lots { from: [0; 64], first: [0; 65], columns: 0 };
        let mut start = 0;
        for l in 0..S::N {
            let limit = ((l + 1) * n / S::N) as u32;
            let more = starts[start..count].partition_point(|&s| s < limit);
            let end = if l + 1 == S::N { count } else { start + more };
            lots.from[l] = starts[start] as usize;
            lots.columns = lots.columns.max(starts[end] as usize - starts[start] as usize);
            start = end;
            lots.first[l + 1] = end;
        }
        lots
    }
    #[inline(always)]
    pub fn items(&self, l: usize) -> std::ops::Range<usize> {
        self.first[l]..self.first[l + 1]
    }
}
