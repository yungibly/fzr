//! From chunks to batches: picks the items worth a look, reduces them to the
//! characters that occur in the pattern, and sorts them into batches of
//! similar width.
use crate::lanes::{Batch, Bias, Columns, MAX_COLS, place};
use crate::plan::Plan;
use crate::sparse::Rows;
use fzr_core::chunk::ItemSpan;
use fzr_core::kernel::Hit;
use fzr_core::{Chunk, PAD};

/// The characters of some text that occur in the pattern, back to back.
#[derive(Default)]
pub struct Stream {
    pub cur: Vec<u8>,
    pub pos: Vec<u8>,
    pub prev: Vec<u8>,
    /// For each block of 64 bytes, which of them are in the stream, and how
    /// many come before it. Entry 0 is an empty block before the first.
    pub hits: Vec<u64>,
    pub rank: Vec<u32>,
}

impl Stream {
    /// Makes room for the characters of `blocks` blocks, and all of the junk
    /// that may be written behind them or read by `Scratch::add`.
    fn reserve(&mut self, blocks: usize) {
        let bytes = 64 * blocks + 64 + MAX_COLS;
        if self.cur.len() < bytes {
            for v in [&mut self.cur, &mut self.prev, &mut self.pos] {
                v.resize(bytes, 0);
            }
            self.hits.resize(blocks + 1, 0);
            self.rank.resize(blocks + 1, 0);
        }
    }
}

pub trait Front {
    /// Fills `s` from `count` blocks of text, the first at `from`. Positions
    /// count from there.
    ///
    /// # Safety
    /// The CPU must have what the type needs, the blocks must be readable, and
    /// `s` have room for them.
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream);
    /// Puts what `text[at..at + 64]` adds to the stream at `n`, but only the
    /// characters selected by `mask`, and returns how many. Positions count
    /// from `pos`, a multiple of 64.
    ///
    /// # Safety
    /// As above.
    unsafe fn block(
        &self,
        at: (*const u8, usize),
        pos: u8,
        mask: u64,
        s: &mut Stream,
        n: usize,
    ) -> usize;
}

/// What the vector code of one CPU and pattern provides.
pub trait Engine: Front {
    /// Lanes of a batch.
    const N: usize;
    unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64;
    /// Finds the lanes that match, if `score` does not do so itself.
    unsafe fn matching(&self, b: &Batch, t: &mut Columns) -> Option<u64>;
    /// Writes the lanes' scores, or 0 for no match; see [`Bias`].
    unsafe fn score(&self, b: &Batch, t: &mut Columns, out: &mut [u8; 64]);
}

/// The batches: the most columns an item in each may have.
const WIDTHS: [u8; 9] = [8, 12, 16, 24, 32, 48, 64, 96, MAX_COLS as u8];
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
    /// The same for items that are known to match.
    matching: [Batch; WIDTHS.len()],
    columns: Box<Columns>,
    out: Scores,
    pub rows: Rows,
}
#[derive(Default)]
struct Scores {
    /// Score of each item of the chunk, 0 if it does not match.
    scores: Vec<u16>,
    /// Matches with a score of 0, which only fzf's V1 algorithm gives.
    zeros: Vec<u32>,
}
impl Default for Scratch {
    fn default() -> Self {
        // `add` always writes two planes.
        let batches = || WIDTHS.map(|w| Batch::new((w as usize).div_ceil(16).max(2)));
        Scratch {
            stream: Stream::default(),
            batches: batches(),
            matching: batches(),
            columns: Box::default(),
            out: Scores::default(),
            rows: Rows::default(),
        }
    }
}

/// One call's arguments.
struct Job<'a, E> {
    e: &'a E,
    p: &'a Plan,
    text: &'a [u8],
    items: &'a [ItemSpan],
}

/// Positions of the bits set.
#[inline(always)]
fn ones(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (i < 64).then_some(i)
    })
}

/// Among the items of group `g` set in `bits`, those the caller wants.
#[inline(always)]
fn wanted(chunk: &Chunk, candidates: Option<&[u64]>, g: usize, mut bits: u64) -> u64 {
    bits &= !chunk.meta().non_ascii[g];
    if let Some(c) = candidates {
        bits &= c[g];
    }
    if chunk.dead_count() > 0 {
        for i in ones(bits) {
            bits &= !((chunk.is_dead(g * 64 + i) as u64) << i);
        }
    }
    bits
}

/// How many of a group's items must be wanted for its text to be reduced as a
/// whole rather than item by item.
const DENSE: u32 = 32;
/// Most text to reduce as a whole. Keeps the stream in the L1 cache unless
/// most characters occur in the pattern.
const DENSE_TEXT: usize = 32 << 10;

/// `FuzzyKernel::run`.
///
/// # Safety
/// The CPU must have what `E` needs.
#[inline(always)]
pub unsafe fn run<E: Engine>(
    e: &E,
    p: &Plan,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    s: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    let job = &Job { e, p, text: chunk.raw(), items: chunk.items() };
    let n = job.items.len();
    let sigs = &chunk.meta().sig[..];
    assert!(sigs.len() == n && n < u32::MAX as usize);
    let max_len = MAX_LEN.min(p.max_v2_len);
    s.out.scores.clear();
    s.out.scores.resize(n, 0);
    s.out.zeros.clear();
    for (g, sigs) in sigs.chunks(64).enumerate() {
        // SAFETY: passed on.
        let mut bits = wanted(chunk, candidates, g, unsafe { e.with_signature(sigs, p.sig) });
        for i in ones(bits) {
            if job.items[64 * g + i].len as usize > max_len {
                bits &= !(1 << i);
                s.slow(job, 64 * g + i);
            }
        }
        // SAFETY: only bits of items are set, and `max_len <= MAX_LEN`.
        unsafe { s.group(job, 64 * g, bits) };
    }
    for b in 0..WIDTHS.len() {
        // SAFETY: passed on.
        unsafe { s.finish(job, b) };
    }
    for b in 0..WIDTHS.len() {
        // SAFETY: passed on.
        unsafe { s.finish_matching(job, b) };
    }
    s.out.emit(out);
}

/// `FuzzyKernel::run` without vector code.
pub fn run_scalar(
    p: &Plan,
    chunk: &Chunk,
    candidates: Option<&[u64]>,
    s: &mut Scratch,
    out: &mut Vec<Hit>,
) {
    for (g, sigs) in chunk.meta().sig.chunks(64).enumerate() {
        let has = |bits, (i, sig): (usize, &u64)| bits | ((sig & p.sig == p.sig) as u64) << i;
        let bits = sigs.iter().enumerate().fold(0, has);
        for i in ones(wanted(chunk, candidates, g, bits)) {
            let item = 64 * g + i;
            if let Some(score) = s.rows.score(p, chunk.text(item)) {
                out.push(Hit { item: item as u32, score });
            }
        }
    }
}

impl Scratch {
    /// Sorts the items set in `bits`, counted from item `base`, into batches.
    ///
    /// # Safety
    /// Those items must exist and be no longer than `MAX_LEN`.
    #[inline(always)]
    unsafe fn group<E: Engine>(&mut self, job: &Job<E>, base: usize, bits: u64) {
        if bits == 0 {
            return;
        }
        // SAFETY: the item exists.
        let item = |i: usize| unsafe { *job.items.get_unchecked(base + i) };
        let last = item(63 - bits.leading_zeros() as usize);
        let text = job.text.as_ptr();
        let mut from = item(bits.trailing_zeros() as usize).off as usize;
        let to = (last.off + last.len) as usize;
        // Loads of whole cache lines, unless that would be before the text.
        from -= Some((text as usize + from) % 64).filter(|&skew| skew <= from).unwrap_or(0);
        if bits.count_ones() >= DENSE && to - from <= DENSE_TEXT {
            let blocks = (to - from).div_ceil(64);
            self.stream.reserve(blocks);
            // SAFETY: each block starts before the end of an item, behind
            // which `PAD` bytes are readable.
            unsafe { job.e.blocks(text, from, blocks, &mut self.stream) };
            let (hits, rank) = (self.stream.hits.as_ptr(), self.stream.rank.as_ptr());
            // How much of the stream comes before and at position `q - 64`.
            // SAFETY: `q` lies in one of the blocks, or the one before.
            let rank = |q: usize| unsafe {
                *rank.add(q / 64) + (*hits.add(q / 64) << (63 - q % 64)).count_ones()
            };
            for i in ones(bits) {
                let s = item(i);
                let before = s.off as usize - from + 63;
                let (a, b) = (rank(before), rank(before + s.len as usize));
                // SAFETY: that part of the stream has been written.
                unsafe { self.add(job, base + i, (before as u8).wrapping_sub(63), a as usize, (b - a) as usize) };
            }
        } else {
            self.stream.reserve(bits.count_ones() as usize * MAX_LEN.div_ceil(64));
            let (mut n, mut ends) = (0, [0; 65]);
            for (k, i) in ones(bits).enumerate() {
                let s = item(i);
                let mut done = 0;
                while done < s.len as usize {
                    let mask = !0 >> 64usize.saturating_sub(s.len as usize - done);
                    let at = (text, s.off as usize + done);
                    // SAFETY: the block starts inside of the item, behind
                    // which `PAD` bytes are readable.
                    n += unsafe { job.e.block(at, done as u8, mask, &mut self.stream, n) };
                    done += 64;
                }
                ends[k + 1] = n;
            }
            for (k, i) in ones(bits).enumerate() {
                // SAFETY: that part of the stream has been written.
                unsafe { self.add(job, base + i, 0, ends[k], ends[k + 1] - ends[k]) };
            }
        }
    }

    /// Puts an item with `n` characters from `start` on in the stream into a
    /// batch. A first character would have the position `off`.
    ///
    /// # Safety
    /// That part of the stream must have been written, and have been
    /// allocated by `Stream::reserve`.
    #[inline(always)]
    unsafe fn add<E: Engine>(
        &mut self,
        job: &Job<E>,
        id: usize,
        off: u8,
        start: usize,
        n: usize,
    ) {
        if n < job.p.pattern.len() {
            return;
        }
        if n > MAX_COLS {
            return self.slow(job, id);
        }
        // SAFETY: `n` is in range, and so are the table's entries.
        let (w, b) = unsafe {
            let w = *BATCH_OF.get_unchecked(n) as usize;
            (w, self.batches.get_unchecked_mut(w))
        };
        let lane = b.fill;
        let to = place(lane, E::N);
        let st = &self.stream;
        let planes = b.planes.as_mut_ptr();
        // Copies junk if there are fewer than 16 or 32.
        let copy = |plane: usize| {
            // SAFETY: the stream has `MAX_COLS` more bytes than it can fill,
            // the batch has the planes for `n` columns and at least two, and
            // `lane < E::N` as full batches are emptied.
            unsafe {
                let p = planes.add(plane);
                let put = |s: &Vec<u8>, t: *mut [u8; 1024]| {
                    let s = s.as_ptr().add(start + 16 * plane);
                    std::ptr::copy_nonoverlapping(s, t.cast::<u8>().add(to), 16);
                };
                put(&st.cur, &raw mut (*p).cur);
                put(&st.pos, &raw mut (*p).pos);
                put(&st.prev, &raw mut (*p).prev);
            }
        };
        copy(0);
        copy(1);
        if n > 32 {
            for plane in 2..n.div_ceil(16) {
                copy(plane);
            }
        }
        // SAFETY: `lane < E::N <= 64`.
        unsafe {
            *b.cols.get_unchecked_mut(lane) = n as u8;
            *b.off.get_unchecked_mut(lane) = off;
            *b.item.get_unchecked_mut(lane) = id as u32;
        }
        b.fill += 1;
        if b.fill == E::N {
            // SAFETY: passed on.
            unsafe { self.finish(job, w) };
        }
    }

    /// Scores a batch and empties it, or if few of its items match, moves
    /// those to another batch.
    #[inline(always)]
    unsafe fn finish<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let b = &mut self.batches[w];
        if b.fill == 0 {
            return;
        }
        b.cols[b.fill..].fill(0);
        // SAFETY: passed on.
        let found = unsafe { job.e.matching(b, &mut self.columns) };
        let Some(found) = found.filter(|f| f.count_ones() as usize != b.fill) else {
            // SAFETY: passed on.
            unsafe { score(job, b, &mut self.columns, &mut self.out, &mut self.rows) };
            b.fill = 0;
            return;
        };
        for lane in ones(found) {
            let b = &self.batches[w];
            let to = &mut self.matching[w];
            match E::N {
                64 => to.push_lane::<64>(b, lane),
                32 => to.push_lane::<32>(b, lane),
                _ => to.push_lane::<16>(b, lane),
            }
            if to.fill == E::N {
                // SAFETY: passed on.
                unsafe { self.finish_matching(job, w) };
            }
        }
        self.batches[w].fill = 0;
    }

    #[inline(always)]
    unsafe fn finish_matching<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let b = &mut self.matching[w];
        if b.fill > 0 {
            b.cols[b.fill..].fill(0);
            // SAFETY: passed on.
            unsafe {
                job.e.matching(b, &mut self.columns);
                score(job, b, &mut self.columns, &mut self.out, &mut self.rows);
            }
            b.fill = 0;
        }
    }

    #[cold]
    fn slow<E>(&mut self, job: &Job<E>, id: usize) {
        self.out.slow(job, &mut self.rows, id);
    }
}

#[inline(always)]
unsafe fn score<E: Engine>(
    job: &Job<E>,
    b: &Batch,
    columns: &mut Columns,
    out: &mut Scores,
    rows: &mut Rows,
) {
    let mut best = [0; 64];
    // SAFETY: passed on.
    unsafe { job.e.score(b, columns, &mut best) };
    let Bias { base, doubt } = Bias::new(job.p.pattern.len());
    if base == 0 {
        for (&id, &score) in b.item[..b.fill].iter().zip(&best) {
            out.scores[id as usize] = score as u16;
        }
    } else {
        for (&id, &score) in b.item[..b.fill].iter().zip(&best) {
            if score > doubt {
                out.scores[id as usize] = score as u16 + base;
            } else {
                out.slow(job, rows, id as usize);
            }
        }
    }
}

impl Scores {
    #[cold]
    fn slow<E>(&mut self, job: &Job<E>, rows: &mut Rows, id: usize) {
        let s = job.items[id];
        match rows.score(job.p, &job.text[s.off as usize..][..s.len as usize]) {
            Some(0) => self.zeros.push(id as u32),
            Some(s) => self.scores[id] = s,
            None => {}
        }
    }

    /// Appends the chunk's matches in order.
    #[inline(always)]
    fn emit(&mut self, out: &mut Vec<Hit>) {
        out.reserve(self.scores.len());
        let first = out.len();
        let to = out.spare_capacity_mut();
        let mut n = 0;
        for (i, &score) in self.scores.iter().enumerate() {
            // SAFETY: `n <= i`, and there is room for `scores.len()` hits.
            unsafe { to.get_unchecked_mut(n) }.write(Hit { item: i as u32, score });
            n += (score != 0) as usize;
        }
        // SAFETY: the first `n` have been written.
        unsafe { out.set_len(first + n) };
        if !self.zeros.is_empty() {
            out.extend(self.zeros.iter().map(|&item| Hit { item, score: 0 }));
            out[first..].sort_unstable_by_key(|h| h.item);
        }
    }
}

const _: () = assert!(PAD >= 64);
