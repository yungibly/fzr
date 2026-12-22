//! From chunks to batches: picks the items worth a look, reduces them to the
//! characters that occur in the pattern, and sorts them into batches of
//! similar size.
use crate::lanes::{Batch, Bias, FULL_ROWS, place};
use crate::plan::Plan;
use crate::sparse::Rows;
use fzr_core::chunk::ItemSpan;
use fzr_core::kernel::Hit;
use fzr_core::{Chunk, PAD};

/// The characters of some text that occur in the pattern, back to back.
#[derive(Default)]
pub struct Stream {
    pub cur: Vec<u8>,
    pub prev: Vec<u8>,
    pub pos: Vec<u8>,
    /// For each block of 64 bytes, which of them are in the stream, and how
    /// many come before it. Entry 0 is an empty block before the first.
    hits: Vec<u64>,
    rank: Vec<u32>,
}

pub trait Front {
    /// Appends the characters among `text[at..at + 64]` that occur in the
    /// pattern and are selected by `mask` to `s` at `n`, and returns which
    /// they are. May write up to 64 bytes there in any case.
    ///
    /// # Safety
    /// The 64 bytes must be readable, and `s` have room for 64 more.
    unsafe fn block(&self, text: *const u8, at: usize, mask: u64, s: &mut Stream, n: usize)
    -> u64;
}

/// Most columns of an item in a batch; the rest is left to `Rows`.
const MAX_COLS: usize = 128;
/// The batches: the most columns an item in each may have.
const WIDTHS: [u8; 9] = [8, 12, 16, 24, 32, 48, 64, 96, 128];
/// The first batch wide enough for a number of columns.
static BATCH_OF: [u8; MAX_COLS + 1] = {
    let mut t = [0; MAX_COLS + 1];
    let (mut n, mut b) = (0, 0);
    while n <= MAX_COLS {
        if n > WIDTHS[b] as usize {
            b += 1;
        }
        t[n] = b as u8;
        n += 1;
    }
    t
};
/// Longest item for batches: its characters' positions differ in the low byte.
const MAX_LEN: usize = 256;

pub struct Scratch {
    stream: Stream,
    batches: [Batch; WIDTHS.len()],
    /// Score of each item of the chunk, 0 if it does not match.
    scores: Vec<u16>,
    /// Matches with a score of 0, which only fzf's V1 algorithm gives.
    zeros: Vec<u32>,
    pub rows: Rows,
}
impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            stream: Stream::default(),
            batches: WIDTHS.map(|w| Batch::new((w as usize).div_ceil(16))),
            scores: Vec::new(),
            zeros: Vec::new(),
            rows: Rows::default(),
        }
    }
}

/// Bits of the items to look at, among the 64 of group `g`.
fn selected(chunk: &Chunk, candidates: Option<&[u64]>, g: usize, mut bits: u64) -> u64 {
    bits &= !chunk.meta().non_ascii[g];
    if let Some(c) = candidates {
        bits &= c[g];
    }
    if chunk.dead_count() > 0 {
        let mut left = bits;
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            left &= left - 1;
            bits &= !((chunk.is_dead(g * 64 + i) as u64) << i);
        }
    }
    bits
}

/// What the vector code of one CPU and pattern provides.
pub trait Kernel: Front {
    const N: usize;
    fn with_signature(&self, sigs: &[u64], sig: u64) -> u64;
    unsafe fn score(&self, b: &Batch, out: &mut [u8; 64]) -> u64;
}

/// How many of a group's items must be selected for its text to be reduced
/// as a whole rather than item by item.
const DENSE: u32 = 32;

#[inline(always)]
pub unsafe fn run<K: Kernel>(
    k: &K,
    p: &Plan,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    scratch: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    let (items, sigs) = (chunk.items(), &chunk.meta().sig[..]);
    let text = chunk.raw();
    debug_assert!(items.iter().all(|s| (s.off + s.len) as usize + PAD <= text.len()));
    let m = p.pattern.len();
    let max_len = MAX_LEN.min(p.max_v2_len);
    scratch.scores.clear();
    scratch.scores.resize(items.len(), 0);
    scratch.zeros.clear();
    let mut ends = [(0u32, 0u32); 64];
    for (g, (items, sigs)) in items.chunks(64).zip(sigs.chunks(64)).enumerate() {
        let mut bits = selected(chunk, candidates, g, k.with_signature(sigs, p.sig));
        if bits == 0 {
            continue;
        }
        let mut left = bits;
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            left &= left - 1;
            if items[i].len as usize > max_len {
                bits &= !(1 << i);
                slow(p, text, items[i], g * 64 + i, scratch);
            }
        }
        if bits == 0 {
            continue;
        }
        let (a, b) = (bits.trailing_zeros() as usize, 63 - bits.leading_zeros() as usize);
        let from = items[a].off as usize;
        let to = (items[b].off + items[b].len) as usize;
        let st = &mut scratch.stream;
        if bits.count_ones() >= DENSE && to - from <= 64 * 512 {
            unsafe {
                let blocks = (to - from).div_ceil(64);
                st.reserve(blocks * 64 + 64, blocks + 2);
                let mut n = 0;
                *st.hits.as_mut_ptr() = 0;
                *st.rank.as_mut_ptr() = 0;
                for b in 0..blocks {
                    let h = k.block(text.as_ptr(), from + 64 * b, !0, st, n);
                    *st.hits.as_mut_ptr().add(b + 1) = h;
                    *st.rank.as_mut_ptr().add(b + 1) = n as u32;
                    n += h.count_ones() as usize;
                }
                let rank = |q: usize| {
                    let h = *st.hits.as_ptr().add(q / 64);
                    *st.rank.as_ptr().add(q / 64) + (h << (63 - q % 64)).count_ones()
                };
                let mut left = bits;
                while left != 0 {
                    let i = left.trailing_zeros() as usize;
                    left &= left - 1;
                    let s = *items.get_unchecked(i);
                    // Counting from 64 bytes before `from`, the last
                    // character before the item, and the item's last.
                    let q = s.off as usize - from + 63;
                    ends[i] = (rank(q), rank(q + s.len as usize));
                }
            }
        } else {
            unsafe {
                let total: usize = 64 * bits.count_ones() as usize * MAX_LEN.div_ceil(64);
                st.reserve(total + 64, 0);
                let mut n = 0;
                let mut left = bits;
                while left != 0 {
                    let i = left.trailing_zeros() as usize;
                    left &= left - 1;
                    let s = *items.get_unchecked(i);
                    let start = n;
                    let mut done = 0;
                    while done < s.len as usize {
                        let rest = s.len as usize - done;
                        let mask = if rest >= 64 { !0 } else { (1 << rest) - 1 };
                        let h = k.block(text.as_ptr(), s.off as usize + done, mask, st, n);
                        n += h.count_ones() as usize;
                        done += 64;
                    }
                    ends[i] = (start as u32, n as u32);
                }
            }
        }
        let mut left = bits;
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            left &= left - 1;
            let (start, end) = ends[i];
            let n = (end - start) as usize;
            if n < m {
                continue;
            }
            let id = g * 64 + i;
            if n > MAX_COLS {
                slow(p, text, items[i], id, scratch);
                continue;
            }
            let st = &scratch.stream;
            let b = &mut scratch.batches[BATCH_OF[n] as usize];
            let lane = b.fill;
            let at = place(lane, K::N);
            unsafe {
                for (pi, plane) in b.planes.iter_mut().enumerate() {
                    let copy = |from: &Vec<u8>, to: &mut [u8; 1024]| {
                        std::ptr::copy_nonoverlapping(
                            from.as_ptr().add(start as usize + 16 * pi),
                            to.as_mut_ptr().add(at),
                            16,
                        )
                    };
                    copy(&st.cur, &mut plane.cur);
                    copy(&st.pos, &mut plane.pos);
                }
            }
            b.cols[lane] = n as u8;
            b.off[lane] = items[i].off as u8;
            b.item[lane] = id as u32;
            b.fill += 1;
            if b.fill == K::N {
                unsafe { finish(k, p, text, chunk.items(), BATCH_OF[n] as usize, scratch) };
            }
        }
    }
    for b in 0..WIDTHS.len() {
        if scratch.batches[b].fill > 0 {
            unsafe { finish(k, p, text, chunk.items(), b, scratch) };
        }
    }
    emit(scratch, out);
}

/// Scores a batch and empties it.
#[inline(always)]
unsafe fn finish<K: Kernel>(
    k: &K,
    p: &Plan,
    text: &[u8],
    items: &[ItemSpan],
    b: usize,
    scratch: &mut Scratch,
) {
    let b = &mut scratch.batches[b];
    b.cols[b.fill..].fill(0);
    let mut best = [0; 64];
    let found = unsafe { k.score(b, &mut best) };
    let n = std::mem::take(&mut b.fill);
    let m = p.pattern.len();
    if m <= FULL_ROWS {
        for i in 0..n {
            scratch.scores[b.item[i] as usize] = best[i] as u16;
        }
    } else {
        let bias = Bias::new(m);
        let mut left = found;
        while left != 0 {
            let i = left.trailing_zeros() as usize;
            left &= left - 1;
            let id = b.item[i] as usize;
            scratch.scores[id] = if best[i] > bias.doubt {
                best[i] as u16 + bias.base
            } else {
                let s = items[id];
                let t = &text[s.off as usize..][..s.len as usize];
                scratch.rows.score(p, t).unwrap_or(0)
            };
        }
    }
}

#[cold]
fn slow(p: &Plan, text: &[u8], s: ItemSpan, id: usize, scratch: &mut Scratch) {
    let t = &text[s.off as usize..][..s.len as usize];
    match scratch.rows.score(p, t) {
        Some(0) => scratch.zeros.push(id as u32),
        Some(s) => scratch.scores[id] = s,
        None => {}
    }
}

/// Appends the chunk's matches in order.
fn emit(scratch: &mut Scratch, out: &mut Vec<Hit>) {
    let scores = &scratch.scores[..];
    out.reserve(scores.len());
    let first = out.len();
    let to = out.spare_capacity_mut();
    let mut n = 0;
    for (i, &score) in scores.iter().enumerate() {
        // SAFETY: `n <= i`, and there is room for `scores.len()` hits.
        unsafe { to.get_unchecked_mut(n) }.write(Hit { item: i as u32, score });
        n += (score != 0) as usize;
    }
    // SAFETY: the first `n` have been written.
    unsafe { out.set_len(first + n) };
    if !scratch.zeros.is_empty() {
        out.extend(scratch.zeros.iter().map(|&item| Hit { item, score: 0 }));
        out[first..].sort_unstable_by_key(|h| h.item);
    }
}

impl Stream {
    fn reserve(&mut self, bytes: usize, blocks: usize) {
        for v in [&mut self.cur, &mut self.prev, &mut self.pos] {
            v.clear();
            v.reserve(bytes);
        }
        self.hits.clear();
        self.hits.reserve(blocks);
        self.rank.clear();
        self.rank.reserve(blocks);
    }
}
