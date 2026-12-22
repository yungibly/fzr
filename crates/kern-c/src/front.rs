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
    /// One or two bytes for each, as the decoder wants.
    pub cur: Vec<u8>,
    /// Their positions, of which only the lower byte.
    pub pos: Vec<u8>,
    /// The last entry is an empty block.
    pub blocks: Vec<Block>,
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
        self.pos.resize(64 * blocks + 64 + MAX_COLS, 0);
        self.cur.resize(2 * self.pos.len(), 0);
        self.blocks.resize(blocks + 1, Block::default());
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
    /// See `Decode::PAIRS`.
    const PAIRS: bool;
    unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64;
    /// Finds the lanes that match.
    unsafe fn matching(&self, b: &Batch, t: &mut Columns) -> u64;
    /// Writes the lanes' scores, or 0 for no match; see [`Bias`]. For patterns
    /// longer than `SHORT_ROWS` all lanes must match and `matching` have been
    /// called just before.
    unsafe fn score(&self, b: &Batch, t: &mut Columns, out: &mut [u8; 64]);
    /// `Scratch::finish`, as a function of its own.
    unsafe fn finish(&self, job: &Job<Self>, s: &mut Scratch, batch: usize)
    where
        Self: Sized;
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
pub struct Job<'a, E> {
    e: &'a E,
    p: &'a Plan,
    text: &'a [u8],
    items: &'a [ItemSpan],
    /// Of the items that go into batches.
    max_len: usize,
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
    let max_len = MAX_LEN.min(p.max_v2_len);
    let job = &Job { e, p, text: chunk.raw(), items: chunk.items(), max_len };
    let n = job.items.len();
    let sigs = &chunk.meta().sig[..];
    assert!(sigs.len() == n && n < u32::MAX as usize);
    s.out.scores.clear();
    s.out.scores.resize(n, 0);
    s.out.zeros.clear();
    s.unfiltered = 0;
    for (g, sigs) in sigs.chunks(64).enumerate() {
        // SAFETY: passed on.
        let bits = wanted(chunk, candidates, g, unsafe { e.with_signature(sigs, p.sig) });
        if bits != 0 {
            // SAFETY: only bits of items are set.
            unsafe { s.group(job, 64 * g, bits) };
        }
    }
    for b in 0..WIDTHS.len() {
        // SAFETY: passed on.
        unsafe { e.finish(job, s, b) };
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

/// How the items of a group lie in the text.
struct Layout {
    /// The longest.
    len: u32,
    /// The least and most bytes between two.
    gaps: (u32, u32),
}
impl Layout {
    #[inline(always)]
    fn new(items: &[ItemSpan]) -> Layout {
        let (mut len, mut least, mut most) = (0, u32::MAX, 0);
        for s in items {
            len = s.len.max(len);
        }
        for (a, b) in items.iter().zip(&items[1..]) {
            let gap = b.off.wrapping_sub(a.off + a.len);
            least = gap.min(least);
            most = gap.max(most);
        }
        Layout { len, gaps: (least, most) }
    }
}

impl Scratch {
    /// Sorts the items set in `bits`, counted from item `base`, into batches.
    ///
    /// # Safety
    /// There must be such items.
    #[inline(always)]
    unsafe fn group<E: Engine>(&mut self, job: &Job<E>, base: usize, mut bits: u64) {
        // Counted from the first item instead.
        let base = base + bits.trailing_zeros() as usize;
        bits >>= bits.trailing_zeros();
        let mut items = &job.items[base..][..last_of(bits) + 1];
        let mut layout = Layout::new(items);
        if layout.len as usize > job.max_len {
            for i in ones(bits) {
                if items[i].len as usize > job.max_len {
                    bits &= !(1 << i);
                    self.slow(job, base + i);
                }
            }
            if bits == 0 {
                return;
            }
            items = &items[..last_of(bits) + 1];
            // Where an item was left out, others do not follow each other.
            layout.gaps = (0, u32::MAX);
        }
        let text = job.text.as_ptr();
        let (first, last) = (items[0], items[items.len() - 1]);
        let to = (last.off + last.len) as usize;
        // Loads of whole cache lines, unless that would be before the text.
        let skew = (text as usize + first.off as usize) % 64;
        let from = first.off as usize - if skew <= first.off as usize { skew } else { 0 };
        if bits.count_ones() >= DENSE && to - from <= DENSE_TEXT {
            let blocks = (to - from).div_ceil(64);
            self.stream.reserve(blocks);
            // SAFETY: each block starts before the end of an item, behind
            // which `PAD` bytes are readable. The items are in the blocks.
            unsafe {
                job.e.blocks(text, from, blocks, &mut self.stream);
                match layout.gaps {
                    (_, 0) => self.dense::<_, 0>(job, items, from, base, bits),
                    (1, 1) => self.dense::<_, 1>(job, items, from, base, bits),
                    _ => self.dense::<_, 2>(job, items, from, base, bits),
                }
            }
        } else {
            // SAFETY: passed on.
            unsafe { self.sparse(job, base, bits, (to - from) / items.len()) };
        }
    }

    /// Puts items into batches, given the stream for the text from `from` on.
    /// `GAP` is the number of bytes between items, or 2 if that varies.
    ///
    /// # Safety
    /// The items must lie in the blocks of the stream. If not wanted, they
    /// may be of any length.
    #[inline(always)]
    unsafe fn dense<E: Engine, const GAP: u64>(
        &mut self,
        job: &Job<E>,
        items: &[ItemSpan],
        from: usize,
        base: usize,
        mut bits: u64,
    ) {
        // How much of the stream comes before position `q`, and which of the
        // characters from there on are in it.
        let blocks = self.stream.blocks.as_ptr();
        let rank = |q: usize| {
            // SAFETY: `q` lies in one of the blocks, or right behind the last.
            let b = unsafe { *blocks.add(q / 64) };
            let before = b.hits & !(!0 << (q % 64));
            (b.rank as usize + before.count_ones() as usize, b.hits >> (q % 64))
        };
        let end = items[items.len() - 1];
        let all = rank((end.off + end.len) as usize - from).0;
        let parts = typical(all, items.len(), ROW).min(MAX_PARTS);
        let m = job.p.pattern.len();
        let mut start = rank(items[0].off as usize - from).0;
        for (i, s) in items.iter().enumerate() {
            let at = s.off as usize - from;
            if GAP == 2 {
                start = rank(at).0;
            }
            let (end, next) = rank(at + s.len as usize);
            let n = end - start;
            // Items that are not wanted go into a batch too, but the next one
            // replaces them. That takes less time than a wrong guess.
            let keep = bits & 1 == 1 && n >= m;
            bits >>= 1;
            if n <= MAX_COLS {
                // SAFETY: that part of the stream has been written.
                unsafe { self.add(job, base + i, at as u8, start, n, parts, keep) };
            } else if keep {
                self.slow(job, base + i);
            }
            // If the byte in between is in the stream, it is skipped.
            start = end + (next & GAP & 1) as usize;
        }
    }

    /// Puts the items set in `bits` into batches one by one. `len` is their
    /// typical length.
    ///
    /// # Safety
    /// The items must exist and be no longer than `MAX_LEN`.
    #[inline(always)]
    unsafe fn sparse<E: Engine>(&mut self, job: &Job<E>, base: usize, bits: u64, len: usize) {
        let count = bits.count_ones() as usize;
        self.stream.reserve(count * MAX_LEN / 64);
        let blocks = typical(len, 1, 64).min(MAX_LEN / 64);
        let (mut n, mut ends) = (0, [0; 65]);
        for (k, i) in ones(bits).enumerate() {
            // SAFETY: the item exists.
            let s = unsafe { job.items.get_unchecked(base + i) };
            let (from, len) = (s.off as usize, s.len as usize);
            let blocks = if from + 64 * blocks <= job.text.len() { blocks } else { 1 };
            // SAFETY: `text` ends with `PAD` readable bytes, so blocks that
            // start inside of the item may be read. So may the others, as
            // just checked.
            n += unsafe {
                job.e.item(job.text.as_ptr(), from, len, blocks, &mut self.stream, n)
            };
            ends[k + 1] = n;
        }
        let parts = typical(n, count, ROW).min(MAX_PARTS);
        let m = job.p.pattern.len();
        for (k, i) in ones(bits).enumerate() {
            let n = ends[k + 1] - ends[k];
            if n <= MAX_COLS {
                // SAFETY: that part of the stream has been written.
                unsafe { self.add(job, base + i, 0, ends[k], n, parts, n >= m) };
            } else {
                self.slow(job, base + i);
            }
        }
    }

    /// Puts an item with `n` characters from `start` on in the stream into a
    /// batch. A first character would have the position `off`. Copies at least
    /// `parts` times `ROW` characters. Unless `keep` is set, the item will be
    /// replaced by the next one.
    ///
    /// # Safety
    /// That part of the stream must have been written, and have been
    /// allocated by `Stream::reserve`; `n` be at most `MAX_COLS` and `parts`
    /// at most `MAX_PARTS`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add<E: Engine>(
        &mut self,
        job: &Job<E>,
        id: usize,
        off: u8,
        start: usize,
        n: usize,
        parts: usize,
        keep: bool,
    ) {
        let st = &self.stream;
        // SAFETY: `n` is in range, and so are the table's entries. A batch has
        // `fill < E::N`, as full ones are emptied. The stream has `MAX_COLS`
        // more bytes than it can fill; what is copied beyond `n` is junk.
        unsafe {
            let w = *BATCH_OF.get_unchecked(n) as usize;
            let b = self.batches.get_unchecked_mut(w);
            let lane = b.fill;
            *b.tags.get_unchecked_mut(lane) = Tag::new(id, n, off);
            let mut part = 0;
            loop {
                let (from, to) = (start + ROW * part, 64 * part + lane);
                let row = b.rows.get_unchecked_mut(to);
                row.pos = st.pos.as_ptr().add(from).cast::<[u8; ROW]>().read();
                if E::PAIRS {
                    let cur = st.cur.as_ptr().add(2 * from).cast::<[u8; ROW]>();
                    row.cur = cur.read();
                    *b.more.get_unchecked_mut(to) = cur.add(1).read();
                } else {
                    row.cur = st.cur.as_ptr().add(from).cast::<[u8; ROW]>().read();
                }
                part += 1;
                if ROW * part >= n && part >= parts {
                    break;
                }
            }
            b.fill = lane + keep as usize;
            if b.fill == E::N {
                job.e.finish(job, self, w);
            }
        }
    }

    /// Empties a batch: scores all of it, or if few of its items match, moves
    /// those to another batch first.
    ///
    /// # Safety
    /// The CPU must have what `E` needs.
    #[inline(always)]
    pub unsafe fn finish<E: Engine>(&mut self, job: &Job<E>, w: usize) {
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
                if E::PAIRS {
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
