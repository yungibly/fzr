//! From chunks to batches: picks the items worth a look, reduces them to the
//! characters that occur in the pattern, and sorts them into batches of
//! similar width.
use crate::lanes::{Batch, Bias, Columns, MAX_COLS, MAX_PARTS, ROW, SHORT_ROWS, Tag};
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
    /// The last entry is an empty block.
    pub blocks: Vec<Block>,
    /// For `Front::blocks`: something for each character, from entry 1 on.
    pub entries: Vec<[u64; 8]>,
}
/// 64 bytes of text: which of them are in the stream, and how much of the
/// stream comes before.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Block {
    pub hits: u64,
    pub rank: u64,
}

impl Stream {
    /// Makes room for the characters of `blocks` blocks, and all of the junk
    /// that may be written behind them or read by `Scratch::add`.
    #[inline(always)]
    pub fn reserve(&mut self, blocks: usize) {
        if self.blocks.len() <= blocks {
            self.grow(blocks);
        }
    }
    #[cold]
    fn grow(&mut self, blocks: usize) {
        for v in [&mut self.cur, &mut self.prev, &mut self.pos] {
            v.resize(64 * blocks + 64 + MAX_COLS, 0);
        }
        self.blocks.resize(blocks + 1, Block::default());
        self.entries.resize(blocks + 1, [0; 8]);
    }
}

pub trait Front {
    /// Fills `s` from `count` blocks of text, the first at `from`. Positions
    /// count from there. Of the first character, what comes before may be
    /// taken for anything.
    ///
    /// # Safety
    /// The CPU must have what the type needs, the blocks must be readable, and
    /// `s` have room for them.
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream);
    /// Puts what `text[from..from + len]` adds to the stream at `n`, and
    /// returns how many characters. Reads `blocks` blocks, or more if there
    /// are more. The rest is as above.
    unsafe fn item(
        &self,
        text: *const u8,
        from: usize,
        len: usize,
        blocks: usize,
        s: &mut Stream,
        n: usize,
    ) -> usize;
}

/// How far ahead of the text in use to fetch more, in bytes. The hardware does
/// so only up to the end of a page.
pub const AHEAD: usize = 4096;

/// The first `n` of 64 bits, or all of them.
#[inline(always)]
pub fn mask(n: usize) -> u64 {
    1u64.checked_shl(n as u32).unwrap_or(0).wrapping_sub(1)
}

/// What the vector code of one CPU and pattern provides.
pub trait Engine: Front {
    /// Lanes of a batch.
    const N: usize;
    /// Whether batches need `prev`.
    const PREV: bool;
    unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64;
    /// Finds the lanes that match.
    unsafe fn matching(&self, b: &Batch, t: &mut Columns) -> u64;
    /// Writes the lanes' scores, or 0 for no match; see [`Bias`]. For patterns
    /// longer than `SHORT_ROWS` all lanes must match and `matching` have been
    /// called just before.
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
    /// One for each of `WIDTHS`.
    batches: Vec<Batch>,
    /// The same for items that are known to match.
    matching: Vec<Batch>,
    /// Batches still to be scored without looking for matches first.
    unfiltered: u32,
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
        let batches = || WIDTHS.iter().map(|_| Batch::new()).collect();
        Scratch {
            stream: Stream::default(),
            batches: batches(),
            matching: batches(),
            unfiltered: 0,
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

/// After a batch in which most items match, how many to score as they are.
const UNFILTERED: u32 = 15;

/// `x`, but the compiler does not know.
#[inline(always)]
fn opaque(mut x: u64) -> u64 {
    // SAFETY: no instructions.
    unsafe { std::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags)) };
    x
}

/// Position of the last bit set.
#[inline(always)]
fn last_of(bits: u64) -> usize {
    63 - bits.leading_zeros() as usize
}

/// How many times `size` is enough for most of `count` things that take `sum`
/// together. Doing always that much is faster than a loop that ends early, as
/// the CPU guesses its end wrong for every other item.
#[inline(always)]
fn typical(sum: usize, count: usize, size: usize) -> usize {
    (sum + sum / 4) / (count * size) + 1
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
    s.unfiltered = 0;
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
    unsafe fn group<E: Engine>(&mut self, job: &Job<E>, mut base: usize, mut bits: u64) {
        if bits == 0 {
            return;
        }
        // Counted from the first item instead.
        base += bits.trailing_zeros() as usize;
        bits >>= bits.trailing_zeros();
        // SAFETY: the item exists.
        let item = |i: usize| unsafe { *job.items.get_unchecked(base + i) };
        let last = item(last_of(bits));
        let text = job.text.as_ptr();
        let mut from = item(0).off as usize;
        let to = (last.off + last.len) as usize;
        // Loads of whole cache lines, unless that would be before the text.
        from -= Some((text as usize + from) % 64).filter(|&skew| skew <= from).unwrap_or(0);
        if bits.count_ones() >= DENSE && to - from <= DENSE_TEXT {
            let blocks = (to - from).div_ceil(64);
            self.stream.reserve(blocks);
            // SAFETY: each block starts before the end of an item, behind
            // which `PAD` bytes are readable.
            unsafe { job.e.blocks(text, from, blocks, &mut self.stream) };
            let items = &job.items[base..][..last_of(bits) + 1];
            // SAFETY: `from` and `to` were chosen for that.
            let (starts, ends) = unsafe { self.ranks(items, from) };
            let parts = typical(ends[items.len() - 1] as usize, items.len(), ROW).min(MAX_PARTS);
            for i in ones(bits) {
                let at = (item(i).off as usize - from) as u8;
                // SAFETY: `i < 64`.
                let (a, b) = unsafe { (*starts.get_unchecked(i), *ends.get_unchecked(i)) };
                // SAFETY: that part of the stream has been written.
                unsafe { self.add(job, base + i, at, a as usize, (b - a) as usize, parts) };
            }
        } else {
            let count = bits.count_ones() as usize;
            self.stream.reserve(count * MAX_LEN.div_ceil(64));
            let blocks = typical(to - from, last_of(bits) + 1, 64).min(MAX_LEN / 64);
            let (mut n, mut ends) = (0, [0; 65]);
            for (k, i) in ones(bits).enumerate() {
                let s = item(i);
                let (from, len) = (s.off as usize, s.len as usize);
                let blocks = if from + 64 * blocks <= job.text.len() { blocks } else { 1 };
                // SAFETY: `text` ends with `PAD` readable bytes, so blocks that
                // start inside of the item may be read. So may the others, as
                // just checked.
                n += unsafe { job.e.item(text, from, len, blocks, &mut self.stream, n) };
                ends[k + 1] = n;
            }
            let parts = typical(n, count, ROW).min(MAX_PARTS);
            for (k, i) in ones(bits).enumerate() {
                // SAFETY: that part of the stream has been written.
                unsafe { self.add(job, base + i, 0, ends[k], ends[k + 1] - ends[k], parts) };
            }
        }
    }

    /// How much of the stream comes before each item, and before the end of
    /// it. The stream starts with character `from` of the chunk.
    ///
    /// # Safety
    /// The items must lie in the blocks of the stream.
    #[inline(always)]
    unsafe fn ranks(&self, items: &[ItemSpan], from: usize) -> ([u32; 64], [u32; 64]) {
        let blocks = self.stream.blocks.as_ptr();
        // What comes before position `q`, and whether `q` is in the stream.
        let rank = |q: usize| {
            // SAFETY: `q` lies in one of the blocks, or right behind the last.
            let b = unsafe { *blocks.add(q / 64) };
            // Keeps the compiler from vectorizing this with loads from many
            // addresses, which are slow.
            let hits = opaque(b.hits);
            let before = hits & !(!0 << (q % 64));
            (b.rank as u32 + before.count_ones(), hits >> (q % 64) & 1 == 1)
        };
        let (mut starts, mut ends) = ([0; 64], [0; 64]);
        // Items mostly follow each other, or have one byte in between that is
        // not in the pattern. An item then starts where the last one ended.
        let mut most = 0;
        for i in 1..items.len() {
            most = most.max(items[i].off.wrapping_sub(items[i - 1].off + items[i - 1].len));
        }
        let mut between = false;
        let mut n = rank(items[0].off as usize - from).0;
        for (i, s) in items.iter().take(64).enumerate() {
            starts[i] = n;
            let hit;
            (n, hit) = rank((s.off + s.len) as usize - from);
            between |= hit;
            ends[i] = n;
        }
        if most > 1 || most == 1 && between {
            for (i, s) in items.iter().take(64).enumerate() {
                starts[i] = rank(s.off as usize - from).0;
            }
        }
        (starts, ends)
    }

    /// Puts an item with `n` characters from `start` on in the stream into a
    /// batch. A first character would have the position `off`. Copies at least
    /// `parts` times `ROW` characters.
    ///
    /// # Safety
    /// That part of the stream must have been written, and have been
    /// allocated by `Stream::reserve`. A batch must have room for `parts`.
    #[inline(always)]
    unsafe fn add<E: Engine>(
        &mut self,
        job: &Job<E>,
        id: usize,
        off: u8,
        start: usize,
        n: usize,
        parts: usize,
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
        let st = &self.stream;
        // SAFETY: `lane < E::N` as full batches are emptied, and there are 64
        // rows for every 32 columns. The stream has `MAX_COLS` more bytes than
        // it can fill; what is copied beyond `n` is junk.
        unsafe {
            b.tags.get_unchecked_mut(lane).clone_from(&Tag::new(id, n, off));
            let mut part = 0;
            loop {
                let (from, to) = (start + ROW * part, 64 * part + lane);
                let row = b.rows.as_mut_ptr().add(to);
                let copy = |from: *const u8, to: *mut [u8; ROW]| {
                    to.cast::<u8>().copy_from_nonoverlapping(from, ROW)
                };
                copy(st.cur.as_ptr().add(from), &raw mut (*row).cur);
                copy(st.pos.as_ptr().add(from), &raw mut (*row).pos);
                if E::PREV {
                    copy(st.prev.as_ptr().add(from), b.prev.as_mut_ptr().add(to));
                }
                part += 1;
                if ROW * part >= n && part >= parts {
                    break;
                }
            }
        }
        b.fill += 1;
        if b.fill == E::N {
            // SAFETY: passed on.
            unsafe { self.finish(job, w) };
        }
    }

    /// Empties a batch: scores all of it, or if few of its items match, moves
    /// those to another batch first.
    #[inline(always)]
    unsafe fn finish<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let b = &mut self.batches[w];
        let rows = job.p.pattern.len();
        if b.fill == 0 {
            return;
        }
        let mut all = rows == 1 || self.unfiltered > 0;
        let mut found = 0;
        if all {
            self.unfiltered = self.unfiltered.saturating_sub(1);
        } else {
            // SAFETY: passed on.
            found = unsafe { job.e.matching(b, &mut self.columns) };
            let count = found.count_ones() as usize;
            all = count == b.fill;
            if rows <= SHORT_ROWS && count * 8 > b.fill * 5 {
                all = true;
                self.unfiltered = UNFILTERED;
            }
        }
        if all {
            // SAFETY: passed on.
            unsafe { score(job, b, &mut self.columns, &mut self.out, &mut self.rows) };
        } else {
            for lane in ones(found) {
                let b = &self.batches[w];
                let to = &mut self.matching[w];
                if E::PREV {
                    to.push_lane::<true>(b, lane)
                } else {
                    to.push_lane::<false>(b, lane)
                }
                if to.fill == E::N {
                    // SAFETY: passed on.
                    unsafe { self.finish_matching(job, w) };
                }
            }
        }
        self.batches[w].fill = 0;
    }

    /// Scores and empties a batch of `matching`.
    #[inline(always)]
    unsafe fn finish_matching<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let b = &mut self.matching[w];
        if b.fill > 0 {
            // SAFETY: passed on.
            unsafe {
                if job.p.pattern.len() > SHORT_ROWS {
                    job.e.matching(b, &mut self.columns);
                }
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
        for (tag, &score) in b.tags[..b.fill].iter().zip(&best) {
            out.scores[tag.item()] = score as u16;
        }
    } else {
        for (tag, &score) in b.tags[..b.fill].iter().zip(&best) {
            if score > doubt {
                out.scores[tag.item()] = score as u16 + base;
            } else {
                out.slow(job, rows, tag.item());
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
