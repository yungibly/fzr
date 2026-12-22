//! From chunks to batches: picks the items worth a look, reduces them to the
//! characters that occur in the pattern, and sorts them into batches of
//! similar width.
use crate::lanes::{Batch, Bias, Columns, FULL_ROWS, MAX_COLS, SHORT_ROWS, Text, shape};
use crate::plan::Plan;
use crate::single::Blocks;
use crate::sparse::Rows;
use fzr_core::chunk::ItemSpan;
use fzr_core::kernel::Hit;
use fzr_core::{Chunk, PAD};

/// The characters of a chunk that occur in the pattern, back to back.
#[derive(Default)]
pub struct Stream {
    /// See `Text::cur`. Has room for two bytes each.
    pub cur: Vec<u8>,
    /// See `Text::pos`.
    pub pos: Vec<u8>,
    pub len: usize,
    /// Of the blocks that `Front::blocks` was called for last, and an empty one
    /// after them: which of their characters are in the stream,
    pub hits: Vec<u64>,
    /// and how much of it comes before.
    pub ranks: Vec<u32>,
}

impl Stream {
    /// Makes room for the characters of `blocks` more blocks, for the junk that
    /// may be written behind them, and for reading as many as `Batch` says.
    #[inline(always)]
    pub fn reserve(&mut self, blocks: usize) {
        let most = self.len + 64 * blocks + 64 + 2 * MAX_COLS;
        if self.pos.len() < most || self.hits.len() < blocks + AFTER {
            self.grow(blocks, most);
        }
    }
    #[cold]
    fn grow(&mut self, blocks: usize, most: usize) {
        if self.pos.len() < most {
            self.pos.resize(most.next_power_of_two(), 0);
            self.cur.resize(2 * self.pos.len(), 0);
        }
        if self.hits.len() < blocks + AFTER {
            self.hits.resize((blocks + AFTER).next_power_of_two(), 0);
            self.ranks.resize(self.hits.len(), 0);
        }
    }
    fn text(&self) -> Text {
        Text { cur: self.cur.as_ptr(), pos: self.pos.as_ptr() }
    }
    /// How much of the stream comes before the character at `at`, and which of
    /// the characters from there on are in it.
    ///
    /// # Safety
    /// `at` must be in one of the blocks, or right behind the last.
    #[inline(always)]
    pub unsafe fn rank(&self, at: usize) -> (usize, u64) {
        // SAFETY: passed on.
        let (hits, rank) =
            unsafe { (*self.hits.get_unchecked(at / 64), *self.ranks.get_unchecked(at / 64)) };
        let before = hits & !(!0 << (at % 64));
        ((rank + before.count_ones()) as usize, hits >> (at % 64))
    }
}
/// How many more blocks than there are can be read from `Stream::hits`.
const AFTER: usize = 17;

pub trait Front {
    /// Appends what `count` blocks of text have to `s`; the first is at `from`.
    /// Positions count from there. Of the first character, what comes before
    /// may be taken for anything.
    ///
    /// # Safety
    /// The CPU must have what the type needs, the blocks must be readable, and
    /// `s` have room for them.
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream);
    /// Appends what `text[from..from + len]` has to `s`. Reads `blocks` blocks,
    /// or more if there are more. The rest is as above.
    unsafe fn item(&self, text: *const u8, from: usize, len: usize, blocks: usize, s: &mut Stream);
    /// Appends the wanted items that have enough characters to `list`, which
    /// must have room for 64 and 16 more. Returns whether some may have more
    /// than `MAX_COLS`.
    ///
    /// # Safety
    /// The items must lie in the blocks `s` was made from last.
    #[inline(always)]
    unsafe fn list(&self, g: &Group, s: &Stream, list: &mut List) -> bool {
        // SAFETY: passed on.
        unsafe { list_one_by_one(g, s, list) }
    }
}

/// Up to 64 items in a row, and the blocks of the stream they are in.
pub struct Group<'a> {
    pub items: &'a [ItemSpan],
    /// Index of the first in the chunk.
    pub base: usize,
    /// Those that are wanted. The others may be longer than `MAX_LEN`.
    pub bits: u64,
    /// Where the first block is in the text.
    pub from: usize,
    /// See `Layout`.
    pub gap: u32,
    /// Length of the pattern.
    pub rows: usize,
}

/// Items for batches. The arrays are filled up to `len`; what is behind has no
/// meaning.
pub struct List {
    pub len: usize,
    /// Indices in the chunk.
    pub ids: [u32; LIST],
    /// See `Batch`.
    pub shapes: [u32; LIST],
    pub starts: [u32; LIST],
}
/// One batch not yet full, a group, and room for junk.
const LIST: usize = 63 + 64 + 17;
impl List {
    /// Writes an item to place `n`: its index, its `shape`, and with which
    /// character of the stream it starts.
    ///
    /// # Safety
    /// There must be such a place.
    #[inline(always)]
    unsafe fn put(&mut self, n: usize, id: usize, shape: u32, start: usize) {
        // SAFETY: passed on.
        unsafe {
            *self.ids.get_unchecked_mut(n) = id as u32;
            *self.shapes.get_unchecked_mut(n) = shape;
            *self.starts.get_unchecked_mut(n) = start as u32;
        }
    }
    /// The first 64 from `at` on, and their indices. `fill` are in use.
    fn batch(&self, at: usize, fill: usize) -> (Batch<'_>, &[u32; 64]) {
        let [ids, shapes, starts] =
            [&self.ids, &self.shapes, &self.starts].map(|a| a[at..].first_chunk::<64>().unwrap());
        (Batch { fill, shapes, starts }, ids)
    }
    fn drop_first(&mut self, n: usize) {
        for a in [&mut self.ids, &mut self.shapes, &mut self.starts] {
            a.copy_within(n..n + 64, 0);
        }
        self.len -= n;
    }
}

/// `Front::list` for any CPU.
///
/// # Safety
/// As there.
#[inline(always)]
pub unsafe fn list_one_by_one(g: &Group, s: &Stream, list: &mut List) -> bool {
    // SAFETY: passed on.
    unsafe {
        match g.gap {
            0 => list_with_gap::<0>(g, s, list),
            1 => list_with_gap::<1>(g, s, list),
            _ => list_with_gap::<2>(g, s, list),
        }
    }
}
#[inline(always)]
unsafe fn list_with_gap<const GAP: u64>(g: &Group, s: &Stream, list: &mut List) -> bool {
    let (mut most, mut bits, mut len) = (0, g.bits, list.len);
    // SAFETY: the items are in the stream's blocks, and `list` has room.
    unsafe {
        let mut start = s.rank(g.items[0].off as usize - g.from).0;
        for (i, item) in g.items.iter().enumerate() {
            let at = item.off as usize - g.from;
            if GAP == 2 {
                start = s.rank(at).0;
            }
            let (end, next) = s.rank(at + item.len as usize);
            let n = end - start;
            // Items that are not wanted are written too, but the next one
            // replaces them. That takes less time than a wrong guess.
            let keep = bits as usize & (n >= g.rows) as usize & 1;
            bits >>= 1;
            most = n.max(most);
            list.put(len, g.base + i, shape(n, at & 255), start);
            len += keep;
            // If the byte in between is in the stream, it is skipped.
            start = end + (next & GAP & 1) as usize;
        }
    }
    list.len = len;
    most > MAX_COLS
}

/// See `Engine::hits`.
pub const ROOM: usize = 8;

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
    /// Longest pattern whose items are not worth sorting by width. No more than
    /// `FULL_ROWS`.
    const ORDERED_ROWS: usize;
    /// Shortest pattern to look for in the items as they are before reducing
    /// the ones that match. Up to `SHORT_ROWS` only as long as few do.
    const SIFT_ROWS: usize;
    unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64;
    /// Fetches the text of an item that will be needed soon.
    unsafe fn prefetch(&self, text: *const u8);
    /// See `lanes::sift`.
    unsafe fn sift(&self, text: *const u8, b: Batch) -> u64;
    /// Finds the lanes that match.
    unsafe fn matching(&self, text: Text, b: Batch, t: &mut Columns) -> u64;
    /// Writes the lanes' scores, or 0 for no match; see [`Bias`]. For patterns
    /// longer than `SHORT_ROWS` all lanes must match and `matching` have been
    /// called just before.
    unsafe fn score(&self, text: Text, b: Batch, t: &mut Columns, out: &mut [u8; 64]);
    /// Writes a hit for each score but 0 to `to` and returns how many. The
    /// first score is that of item `base`. There must be room for one hit per
    /// score and `ROOM` more.
    unsafe fn hits(&self, scores: &[u16], base: usize, to: *mut Hit) -> usize;
    /// The same for the first `n` items of a batch. The other scores must be 0.
    unsafe fn hits_of(&self, scores: &[u8; 64], ids: &[u32; 64], n: usize, to: *mut Hit) -> usize;
    /// `Scratch::finish` and `Scratch::finish_list`, as functions of their own.
    unsafe fn finish(&self, job: &Job<Self>, s: &mut Scratch, batch: usize)
    where
        Self: Sized;
    unsafe fn finish_list(&self, job: &Job<Self>, s: &mut Scratch, at: usize, n: usize)
    where
        Self: Sized;
}

/// `Engine::hits` for any CPU.
///
/// # Safety
/// As there.
#[inline(always)]
pub unsafe fn hits(scores: &[u16], base: usize, to: *mut Hit) -> usize {
    let mut n = 0;
    for (i, &score) in scores.iter().enumerate() {
        // SAFETY: `n <= i`.
        unsafe { to.add(n).write(Hit { item: (base + i) as u32, score }) };
        n += (score != 0) as usize;
    }
    n
}

/// `Engine::hits_of` for any CPU.
///
/// # Safety
/// As there.
#[inline(always)]
pub unsafe fn hits_of(scores: &[u8; 64], ids: &[u32; 64], n: usize, to: *mut Hit) -> usize {
    let mut len = 0;
    for (&item, &score) in ids[..n].iter().zip(scores) {
        // SAFETY: `len` is at most the number of items seen.
        unsafe { to.add(len).write(Hit { item, score: score as u16 }) };
        len += (score != 0) as usize;
    }
    len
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
/// Longest item for batches: its length and all positions fit into a byte.
const MAX_LEN: usize = 255;

/// The batches of items that have not been reduced: the longest in each. Items
/// are read up to there, so no two may be more than `PAD` apart.
const LENGTHS: [usize; WIDTHS.len()] = [32, 48, 64, 80, 96, 112, 128, 192, 256];
/// The first of these for `16 * i + 1` to `16 * i + 16` characters.
static LENGTH_OF: [u8; 16] = {
    let mut t = [0; 16];
    let (mut i, mut b) = (0, 0);
    while i < 16 {
        if 16 * (i + 1) > LENGTHS[b] {
            b += 1;
        }
        t[i] = b as u8;
        i += 1;
    }
    t
};

/// Items on their way to a batch, sorted by width. Those of batch `w` start at
/// `w * n`, where `n` is the number of lanes.
struct Batches {
    /// Where the next item of each batch goes.
    next: [u32; WIDTHS.len()],
    ids: [u32; 64 * WIDTHS.len()],
    shapes: [u32; 64 * WIDTHS.len()],
    starts: [u32; 64 * WIDTHS.len()],
}
impl Batches {
    fn new() -> Batches {
        const N: usize = 64 * WIDTHS.len();
        Batches { next: [0; WIDTHS.len()], ids: [0; N], shapes: [0; N], starts: [0; N] }
    }
    /// Adds an item. Returns whether the batch is full and must be emptied now.
    ///
    /// # Safety
    /// `w` must be the number of a batch.
    #[inline(always)]
    unsafe fn put(&mut self, n: usize, w: usize, id: u32, shape: u32, start: u32) -> bool {
        // SAFETY: `w` is in range, and `next` between `w * n` and its end,
        // as full batches are emptied.
        unsafe {
            let next = self.next.get_unchecked_mut(w);
            let at = *next as usize;
            *next += 1;
            *self.ids.get_unchecked_mut(at) = id;
            *self.shapes.get_unchecked_mut(at) = shape;
            *self.starts.get_unchecked_mut(at) = start;
            (at + 1) % n == 0
        }
    }
    fn clear(&mut self, n: usize, w: usize) {
        self.next[w] = (w * n) as u32;
    }
    /// Adds the items of a batch to the next wider one if they fit in, as long
    /// as they start no later than `last`. Returns whether they did.
    fn widen(&mut self, n: usize, w: usize, last: usize) -> bool {
        if w + 1 == WIDTHS.len() {
            return false;
        }
        let (from, to) = (w * n..self.next[w] as usize, self.next[w + 1] as usize);
        let fits = from.len() + to <= (w + 2) * n;
        if !fits || self.starts[from.clone()].iter().any(|&at| at as usize > last) {
            return false;
        }
        for a in [&mut self.ids, &mut self.shapes, &mut self.starts] {
            a.copy_within(from.clone(), to);
        }
        self.next[w + 1] += from.len() as u32;
        self.clear(n, w);
        true
    }
    /// The items of a batch and their indices in the chunk.
    fn get(&self, n: usize, w: usize) -> (Batch<'_>, &[u32; 64]) {
        let [ids, shapes, starts] = [&self.ids, &self.shapes, &self.starts]
            .map(|a| a[w * n..].first_chunk::<64>().unwrap());
        (Batch { fill: self.next[w] as usize - w * n, shapes, starts }, ids)
    }
}

pub struct Scratch {
    stream: Stream,
    list: List,
    /// Items that have not been reduced, by `LENGTHS`.
    unsifted: Batches,
    batches: Batches,
    /// Items that are known to match.
    matching: Batches,
    /// Whether to look for matches in the items as they are.
    sifting: bool,
    /// Batches still to be scored without looking for matches first.
    unfiltered: u32,
    columns: Box<Columns>,
    out: Scores,
    /// For patterns of one character.
    pub blocks: Blocks,
    pub rows: Rows,
}
#[derive(Default)]
struct Scores {
    /// Score of each item of the chunk, 0 if it does not match. Not in use for
    /// short patterns, whose hits are found in order.
    scores: Vec<u16>,
    /// The caller's, until `run` returns.
    hits: Vec<Hit>,
    /// Hits that must still be sorted in: those that `scores` cannot hold.
    /// Only fzf's V1 algorithm gives a match a score of 0.
    extra: Vec<Hit>,
}
impl Default for Scratch {
    fn default() -> Self {
        let z = [0; LIST];
        Scratch {
            stream: Stream::default(),
            list: List { len: 0, ids: z, shapes: z, starts: z },
            unsifted: Batches::new(),
            batches: Batches::new(),
            matching: Batches::new(),
            sifting: false,
            unfiltered: 0,
            columns: Box::default(),
            out: Scores::default(),
            blocks: Blocks::default(),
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
    /// All items go into batches in order.
    ordered: bool,
}

/// Positions of the bits set.
#[inline(always)]
pub fn ones(mut bits: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        (i < 64).then_some(i)
    })
}

/// Among the items of group `g` set in `bits`, those the caller wants.
#[inline(always)]
pub fn wanted(chunk: &Chunk, candidates: Option<&[u64]>, g: usize, mut bits: u64) -> u64 {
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

/// Whether so few of `n` items match that finding these first pays.
#[inline(always)]
fn few(found: u64, n: usize) -> bool {
    found.count_ones() as usize * 8 <= n * 5
}

/// Position of the last bit set.
#[inline(always)]
fn last_of(bits: u64) -> usize {
    63 - bits.leading_zeros() as usize
}

/// How many of a group's items must be wanted for its text to be reduced as a
/// whole rather than item by item.
const DENSE: u32 = 32;
/// Most text to reduce as a whole.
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
    const { assert!(E::ORDERED_ROWS <= FULL_ROWS) };
    let rows = p.pattern.len();
    let job = &Job {
        e,
        p,
        text: chunk.raw(),
        items: chunk.items(),
        max_len: MAX_LEN.min(p.max_v2_len),
        ordered: rows <= E::ORDERED_ROWS,
    };
    let n = job.items.len();
    let sigs = &chunk.meta().sig[..];
    assert!(sigs.len() == n && n < u32::MAX as usize);
    std::mem::swap(out, &mut s.out.hits);
    let before = s.out.hits.len();
    s.out.hits.reserve(n + ROOM);
    s.out.extra.clear();
    if !job.ordered {
        s.out.scores.clear();
        s.out.scores.resize(n, 0);
    }
    s.sifting = rows >= E::SIFT_ROWS;
    s.unfiltered = 0;
    s.stream.len = 0;
    s.list.len = 0;
    for w in 0..WIDTHS.len() {
        s.unsifted.clear(E::N, w);
        s.batches.clear(E::N, w);
        s.matching.clear(E::N, w);
    }
    for (g, sigs) in sigs.chunks(64).enumerate() {
        // SAFETY: passed on.
        let bits = wanted(chunk, candidates, g, unsafe { e.with_signature(sigs, p.sig) });
        if bits != 0 {
            // SAFETY: only bits of items are set.
            unsafe {
                if s.sifting {
                    s.collect(job, 64 * g, bits);
                } else {
                    s.group(job, 64 * g, bits);
                }
            }
        }
    }
    // SAFETY: passed on.
    unsafe {
        if job.ordered {
            e.finish_list(job, s, 0, s.list.len);
        } else {
            for w in 0..WIDTHS.len() {
                // The items will be read up to the length of the longest.
                let next = LENGTHS.get(w + 1).unwrap_or(&0);
                if !s.unsifted.widen(E::N, w, job.text.len().saturating_sub(*next)) {
                    s.sift(job, w);
                }
            }
            for w in 0..WIDTHS.len() {
                if !s.batches.widen(E::N, w, usize::MAX) {
                    e.finish(job, s, w);
                }
            }
            for w in 0..WIDTHS.len() {
                if !s.matching.widen(E::N, w, usize::MAX) {
                    s.finish_matching(job, w);
                }
            }
            s.out.emit(e);
        }
    }
    if !s.out.extra.is_empty() {
        s.out.hits.append(&mut s.out.extra);
        // This kind of sort only merges what is in order already.
        s.out.hits[before..].sort_by_key(|h| h.item);
    }
    std::mem::swap(out, &mut s.out.hits);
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
    /// All are at most `MAX_LEN` long.
    short: bool,
    /// The number of bytes between any two, or 2 if that varies or is more.
    gap: u32,
}
impl Layout {
    #[inline(always)]
    fn new(items: &[ItemSpan]) -> Layout {
        // `len` above `off`
        // SAFETY: that is how an `ItemSpan` lies in memory.
        let word = |i: usize| unsafe {
            u64::from_le(items.as_ptr().add(i).cast::<u64>().read_unaligned())
        };
        let last = items.len() - 1;
        let (mut lens, mut gaps, mut other) = (word(last), 0, 0);
        for i in 0..last {
            // The lower half is where the item ends.
            let end = word(i) + (word(i) >> 32);
            let gap = word(i + 1).wrapping_sub(end);
            lens |= word(i);
            gaps |= gap;
            other |= gap ^ 1;
        }
        let gap = match (gaps as u32, other as u32) {
            (0, _) => 0,
            (_, 0) => 1,
            _ => 2,
        };
        Layout { short: lens >> 32 <= MAX_LEN as u64, gap }
    }
}

impl Scratch {
    /// Puts the items set in `bits`, counted from item `base`, into batches
    /// without reducing them.
    ///
    /// # Safety
    /// The items must exist.
    #[inline(always)]
    unsafe fn collect<E: Engine>(&mut self, job: &Job<E>, base: usize, bits: u64) {
        for i in ones(bits) {
            // SAFETY: the item exists.
            let s = unsafe { *job.items.get_unchecked(base + i) };
            let len = s.len as usize;
            if len <= job.max_len && len > 0 {
                // SAFETY: `len` is at most `MAX_LEN`.
                unsafe {
                    let w = *LENGTH_OF.get_unchecked((len - 1) / 16) as usize;
                    job.e.prefetch(job.text.as_ptr().add(s.off as usize));
                    if self.unsifted.put(E::N, w, (base + i) as u32, len as u32, s.off) {
                        self.sift(job, w);
                    }
                }
            } else if len > 0 {
                self.slow(job, base + i);
            }
        }
    }

    /// Empties a batch of `unsifted`: reduces the items that match and puts
    /// them into other batches.
    ///
    /// # Safety
    /// The CPU must have what `E` needs.
    #[inline(always)]
    unsafe fn sift<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let (b, _) = self.unsifted.get(E::N, w);
        if b.fill == 0 {
            return;
        }
        // SAFETY: each item can be read up to the length of the longest that
        // may be in the batch: either that is less than `PAD` after its end, or
        // `run` has made sure.
        let found = unsafe { job.e.sift(job.text.as_ptr(), b) };
        self.sifting &= job.p.pattern.len() > SHORT_ROWS || few(found, b.fill);
        let blocks = LENGTHS[w].div_ceil(64);
        self.stream.reserve(found.count_ones() as usize * blocks);
        for lane in ones(found) {
            let (_, ids) = self.unsifted.get(E::N, w);
            // SAFETY: the item exists and is no longer than `LENGTHS[w]`.
            unsafe { self.reduce(job, ids[lane] as usize, blocks) };
        }
        self.unsifted.clear(E::N, w);
        // SAFETY: passed on.
        unsafe { self.distribute(job) };
    }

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
        if !layout.short || job.max_len < MAX_LEN {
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
            layout.gap = 2;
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
                let (rows, gap) = (job.p.pattern.len(), layout.gap);
                let g = &Group { items, base, bits, from, gap, rows };
                let first = self.list.len;
                if job.e.list(g, &self.stream, &mut self.list) {
                    self.drop_wide(job, first);
                }
                self.distribute(job);
            }
        } else {
            // SAFETY: passed on.
            unsafe { self.sparse(job, base, bits, (to - from) / items.len()) };
        }
    }

    /// Takes the items out of `list` that have too many characters for a batch,
    /// from place `first` on.
    #[cold]
    fn drop_wide<E>(&mut self, job: &Job<E>, first: usize) {
        let l = &mut self.list;
        let mut n = first;
        for i in first..l.len {
            let (id, shape, start) = (l.ids[i], l.shapes[i], l.starts[i]);
            // Of an item that is wanted, the number fits into the byte.
            if shape as usize & 255 > MAX_COLS {
                self.out.slow(job, &mut self.rows, id as usize);
            } else {
                (l.ids[n], l.shapes[n], l.starts[n]) = (id, shape, start);
                n += 1;
            }
        }
        l.len = n;
    }

    /// Moves the items of `list` to batches by width, or if order matters,
    /// scores them as soon as they fill a batch.
    ///
    /// # Safety
    /// The CPU must have what `E` needs.
    #[inline(always)]
    unsafe fn distribute<E: Engine>(&mut self, job: &Job<E>) {
        let n = self.list.len;
        if job.ordered {
            let mut at = 0;
            while n - at >= E::N {
                // SAFETY: passed on.
                unsafe { job.e.finish_list(job, self, at, E::N) };
                at += E::N;
            }
            if at > 0 {
                self.list.drop_first(at);
            }
            return;
        }
        self.list.len = 0;
        for i in 0..n {
            // SAFETY: `n` is in range, and so are the table's entries.
            unsafe {
                let id = *self.list.ids.get_unchecked(i);
                let shape = *self.list.shapes.get_unchecked(i);
                let start = *self.list.starts.get_unchecked(i);
                let w = *BATCH_OF.get_unchecked(shape as usize & 255) as usize;
                if self.batches.put(E::N, w, id, shape, start) {
                    job.e.finish(job, self, w);
                }
            }
        }
    }

    /// Scores `n` items of `list` from `at` on.
    ///
    /// # Safety
    /// The CPU must have what `E` needs.
    #[inline(always)]
    pub unsafe fn finish_list<E: Engine>(&mut self, job: &Job<E>, at: usize, n: usize) {
        let (b, ids) = self.list.batch(at, n);
        let mut scores = [0; 64];
        let hits = &mut self.out.hits;
        // SAFETY: `run` has made room for as many hits as there are items.
        unsafe {
            job.e.score(self.stream.text(), b, &mut self.columns, &mut scores);
            let more = job.e.hits_of(&scores, ids, n, hits.as_mut_ptr().add(hits.len()));
            hits.set_len(hits.len() + more);
        }
    }

    /// Puts the items set in `bits` into batches one by one. `len` is their
    /// typical length.
    ///
    /// # Safety
    /// The items must exist and be no longer than `MAX_LEN`.
    #[inline(always)]
    unsafe fn sparse<E: Engine>(&mut self, job: &Job<E>, base: usize, bits: u64, len: usize) {
        self.stream.reserve(bits.count_ones() as usize * MAX_LEN.div_ceil(64));
        // For most items enough blocks. Doing always that many is faster than a
        // loop that ends early, as the CPU guesses its end wrong every other
        // time.
        let blocks = ((len + len / 4) / 64 + 1).min(MAX_LEN.div_ceil(64));
        for i in ones(bits) {
            // SAFETY: passed on.
            unsafe { self.reduce(job, base + i, blocks) };
        }
        // SAFETY: passed on.
        unsafe { self.distribute(job) };
    }

    /// Reduces an item and puts it into `list`. `blocks` should be enough for its
    /// length.
    ///
    /// # Safety
    /// The item must exist and be no longer than `MAX_LEN`, and the stream and
    /// `list` have room for it.
    #[inline(always)]
    unsafe fn reduce<E: Engine>(&mut self, job: &Job<E>, id: usize, blocks: usize) {
        // SAFETY: the item exists.
        let s = unsafe { job.items.get_unchecked(id) };
        let (from, len) = (s.off as usize, s.len as usize);
        let blocks = if from + 64 * blocks <= job.text.len() { blocks } else { 1 };
        let start = self.stream.len;
        // SAFETY: `text` ends with `PAD` readable bytes, so blocks that start
        // inside of the item may be read. So may the others, as just checked.
        unsafe { job.e.item(job.text.as_ptr(), from, len, blocks, &mut self.stream) };
        let n = self.stream.len - start;
        if n <= MAX_COLS {
            // SAFETY: passed on.
            unsafe { self.list.put(self.list.len, id, shape(n, 0), start) };
            // If it has too few, the next item will replace it.
            self.list.len += (n >= job.p.pattern.len()) as usize;
        } else {
            self.slow(job, id);
        }
    }

    /// Empties a batch: scores all of it, or if few of its items match, moves
    /// those to another batch first.
    ///
    /// # Safety
    /// The CPU must have what `E` needs.
    #[inline(always)]
    pub unsafe fn finish<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let (b, ids) = self.batches.get(E::N, w);
        let rows = job.p.pattern.len();
        if b.fill == 0 {
            return;
        }
        let text = self.stream.text();
        let mut all = self.unfiltered > 0;
        let mut found = 0;
        if all {
            self.unfiltered = self.unfiltered.saturating_sub(1);
        } else {
            // SAFETY: passed on.
            found = unsafe { job.e.matching(text, b, &mut self.columns) };
            let count = found.count_ones() as usize;
            all = count == b.fill;
            if rows <= SHORT_ROWS && !few(found, b.fill) {
                all = true;
                self.unfiltered = UNFILTERED;
            }
        }
        if all {
            // SAFETY: passed on.
            unsafe { score(job, text, b, ids, &mut self.columns, &mut self.out, &mut self.rows) };
        } else {
            for lane in ones(found) {
                let (b, ids) = self.batches.get(E::N, w);
                let (id, shape, start) = (ids[lane], b.shapes[lane], b.starts[lane]);
                // SAFETY: passed on.
                unsafe {
                    if self.matching.put(E::N, w, id, shape, start) {
                        self.finish_matching(job, w);
                    }
                }
            }
        }
        self.batches.clear(E::N, w);
    }

    /// Scores and empties a batch of `matching`.
    #[inline(always)]
    unsafe fn finish_matching<E: Engine>(&mut self, job: &Job<E>, w: usize) {
        let ((b, ids), text) = (self.matching.get(E::N, w), self.stream.text());
        if b.fill > 0 {
            // SAFETY: passed on.
            unsafe {
                if job.p.pattern.len() > SHORT_ROWS {
                    job.e.matching(text, b, &mut self.columns);
                }
                score(job, text, b, ids, &mut self.columns, &mut self.out, &mut self.rows);
            }
            self.matching.clear(E::N, w);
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
    text: Text,
    b: Batch,
    ids: &[u32; 64],
    columns: &mut Columns,
    out: &mut Scores,
    rows: &mut Rows,
) {
    let mut best = [0; 64];
    // SAFETY: passed on.
    unsafe { job.e.score(text, b, columns, &mut best) };
    let Bias { base, doubt } = Bias::new(job.p.pattern.len());
    if base == 0 {
        for (&id, &score) in ids[..b.fill].iter().zip(&best) {
            out.scores[id as usize] = score as u16;
        }
    } else {
        for (&id, &score) in ids[..b.fill].iter().zip(&best) {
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
            Some(score) if job.ordered || score == 0 => {
                self.extra.push(Hit { item: id as u32, score })
            }
            Some(score) => self.scores[id] = score,
            None => {}
        }
    }

    /// Turns the scores into hits.
    ///
    /// # Safety
    /// The CPU must have what `E` needs, and `hits` room for one hit per item
    /// and `ROOM` more.
    #[inline(always)]
    unsafe fn emit<E: Engine>(&mut self, e: &E) {
        for (g, scores) in self.scores.chunks(64).enumerate() {
            if scores.iter().fold(0, |any, s| any | s) != 0 {
                let n = self.hits.len();
                // SAFETY: passed on.
                unsafe {
                    let more = e.hits(scores, 64 * g, self.hits.as_mut_ptr().add(n));
                    self.hits.set_len(n + more);
                }
            }
        }
    }
}

const _: () = assert!(PAD >= 64);
