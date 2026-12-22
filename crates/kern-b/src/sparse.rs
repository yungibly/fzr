//! Finds the items that match by looking at each on its own, as bit sets of
//! the positions where each pattern character occurs.
use crate::layout::Items;
use crate::plan::Plan;
use crate::simd::{BATCH, Simd};

#[derive(Default)]
pub struct Buffers {
    /// Occurrence sets of one batch, by character, word and item.
    sets: Vec<[u64; BATCH]>,
}

/// Longest item handled here.
pub const MAX_LEN: usize = 128;

/// Calls `hit` for each item in `list` that matches, with the set of
/// positions where a pattern character occurs that may be part of a match.
/// The items must have between 1 and `64 * W` bytes.
///
/// # Safety
/// The CPU must support `S`, `items` must be as described there, and `list`
/// made of valid indices.
#[inline(always)]
pub unsafe fn run<S: Simd, const W: usize>(
    plan: &Plan, items: Items, list: &[u32], buf: &mut Buffers, mut hit: impl FnMut(u32, u128),
) {
    let chars = plan.chars.len();
    buf.sets.resize(chars * W, [0; BATCH]);
    let sets = buf.sets.as_mut_ptr();
    let start = |i: u32| {
        // SAFETY: a valid index of an item, which lies in the text.
        unsafe { items.text.as_ptr().add(items.spans.get_unchecked(i as usize).off as usize) }
    };
    for (n, batch) in list.chunks(BATCH).enumerate() {
        for &i in list.get(n * BATCH + 32..).unwrap_or(&[]).iter().take(BATCH) {
            S::prefetch(start(i));
            S::prefetch(start(i).wrapping_add(64));
        }
        let mut lens = [0; BATCH];
        for (k, &i) in batch.iter().enumerate() {
            lens[k] = items.spans[i as usize].len as u64;
            for w in 0..W {
                // SAFETY: with `PAD` more bytes behind the text, 64 are
                // readable from any item's end on. `sets` has the size needed.
                unsafe {
                    let out = sets.add(w).cast::<u64>().add(k);
                    S::find(start(i).add(w * 64), &plan.chars, plan.letters, out, W * BATCH);
                }
            }
        }
        // SAFETY: the rows are numbers of characters, all of which have sets.
        let mut found = unsafe { S::follow::<W>(&plan.rows, &buf.sets, &lens) };
        while found != 0 {
            let k = found.trailing_zeros() as usize;
            found &= found - 1;
            let len = lens[k] as usize;
            // SAFETY: as above.
            let set = |c: usize, w: usize| unsafe { (*sets.add(c * W + w))[k] };
            // From the first row's first occurrence to the last row's last.
            macro_rules! band {
                ($t:ty, |$c:ident| $set:expr) => {{
                    let set = |$c: usize| -> $t { $set };
                    let all = (0..chars).fold(0, |a, c| a | set(c));
                    let first = set(plan.rows[0] as usize);
                    let last = set(plan.rows[plan.rows.len() - 1] as usize) & (!0 >> (<$t>::BITS as usize - len));
                    all & (first | first.wrapping_neg()) & (!0 >> last.leading_zeros())
                }};
            }
            let all = if W == 1 {
                band!(u64, |c| set(c, 0)) as u128
            } else {
                band!(u128, |c| set(c, 0) as u128 | (set(c, W - 1) as u128) << 64)
            };
            hit(batch[k], all);
        }
    }
}
