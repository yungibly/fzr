//! Reading lines from a file descriptor into a [`Store`].
//!
//! The input is cut into numbered blocks wherever they happen to end. Workers
//! load and split blocks at the same time. A line that ends in one block but
//! started in an earlier one belongs to the later: with files, a worker reads
//! a little of what comes before its block; otherwise the earlier worker leaves
//! the start of the line in [`Tails`]. It goes to free space before the block,
//! so blocks themselves are not copied. [`Output`] appends the finished chunks
//! in block order.
//!
//! Regular files are read with `pread` by all workers. For anything else one
//! thread waits for input; on Linux it moves full pipe buffers to a private
//! pipe with `splice`, which leaves the copying to the workers too.
use crate::ansi;
use crate::buf::{Arena, Part};
use crate::chunk::{Chunk, ChunkBuilder, ItemSpan, Meta, PAD};
use crate::pool::{Cancel, Pool};
use crate::scan::{Summary, find_all, summarize};
use crate::store::Store;
use crate::style::{Color, Span, Style};
use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::io::Errno;
use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::os::fd::BorrowedFd;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub struct IngestOptions {
    /// Ends each line: `b'\n'`, or 0 for `--read0`. A carriage return before
    /// it stays part of the line, as in fzf on Unix.
    pub delimiter: u8,
    /// Strip colours into [`Chunk::colors`].
    pub ansi: bool,
    /// `--with-nth` and friends. The result's trailing white space is dropped,
    /// except where it has a background colour. The item prints as the line
    /// that was read, without its colours if `ansi` is set.
    pub transform: Option<Transform>,
    /// Called with the number of bytes read, from the thread that waits for
    /// input. As long as it does not return, nothing more is read. Without it,
    /// regular files are read in parallel.
    pub pace: Option<Pace>,
}

/// See [`IngestOptions::pace`].
pub type Pace = Arc<dyn Fn(usize) + Send + Sync>;

impl Default for IngestOptions {
    fn default() -> Self {
        IngestOptions { delimiter: b'\n', ansi: false, transform: None, pace: None }
    }
}

impl IngestOptions {
    /// Whether the text of items may differ from what was read.
    fn rewrites(&self) -> bool {
        self.ansi || self.transform.is_some()
    }
}

/// Appends display text for one line; returning false drops the line.
pub type Transform = Arc<dyn Fn(&[u8], &mut Vec<u8>) -> bool + Send + Sync>;

/// How the input is cut up. Tests use tiny blocks.
#[derive(Clone, Copy)]
struct Sizes {
    /// Most bytes in a block, and so about the text of a chunk.
    block: usize,
    /// Space kept free before a block for the start of its first line.
    headroom: usize,
}
const SIZES: Sizes = Sizes { block: 256 << 10, headroom: 1 << 10 };

/// Lines of a slow producer wait at most this long for company.
const FLUSH: Duration = Duration::from_millis(8);
/// The wait after very many partial blocks. Without this, a source that
/// trickles for an hour would leave hundreds of thousands of tiny chunks.
const FLUSH_MAX: Duration = Duration::from_millis(50);

/// Reads `fd` to the end into `store`. Regular files are read in parallel.
/// A slow pipe's lines show up within about 10 ms of arriving, or 50 ms once
/// it has trickled on for minutes. `progress` is called after each append,
/// from any thread.
///
/// Returns early, with `Ok`, when cancelled. After an error, all that was
/// read before it is in the store.
pub fn read_fd(
    fd: BorrowedFd,
    store: &Store,
    opts: &IngestOptions,
    pool: &Pool,
    cancel: &Cancel,
    progress: &(dyn Fn() + Sync),
) -> io::Result<()> {
    read_sized(fd, store, opts, pool, cancel, progress, SIZES)
}

fn read_sized(
    fd: BorrowedFd,
    store: &Store,
    opts: &IngestOptions,
    pool: &Pool,
    cancel: &Cancel,
    progress: &(dyn Fn() + Sync),
    sizes: Sizes,
) -> io::Result<()> {
    let job = Job {
        fd,
        opts,
        cancel,
        sizes,
        tails: Tails::default(),
        output: Output {
            store,
            opts,
            progress,
            state: Mutex::default(),
            spare: Mutex::default(),
            full_part: sizes.headroom + sizes.block + PAD,
        },
        workers: (0..pool.threads()).map(|_| Mutex::new(Worker::new(sizes))).collect(),
        #[cfg(target_os = "linux")]
        pipes: Mutex::default(),
    };
    let blocks = if opts.pace.is_none() { job.read_file(pool) } else { 0 };
    job.read_stream(pool, blocks);
    job.output.result()
}

struct Job<'a> {
    fd: BorrowedFd<'a>,
    opts: &'a IngestOptions,
    cancel: &'a Cancel,
    sizes: Sizes,
    tails: Tails,
    output: Output<'a>,
    workers: Vec<Mutex<Worker>>,
    /// Private pipes that are empty.
    #[cfg(target_os = "linux")]
    pipes: Mutex<Vec<Pipe>>,
}

struct Worker {
    arena: Arena,
    ends: Vec<u32>,
}
impl Worker {
    fn new(sizes: Sizes) -> Self {
        // Fits a block and its tables. Small inputs touch only part of it.
        Worker { arena: Arena::new(sizes.block * 2), ends: Vec::new() }
    }
}

/// Text in memory: `headroom` free bytes, `len` bytes, `PAD` free bytes.
struct Block {
    part: Part,
    len: usize,
    /// Bytes at the end of the headroom that are the start of the first line,
    /// if it is already there.
    head: Option<usize>,
}

/// A block on its way to a worker.
enum Input {
    Memory(Block),
    #[cfg(target_os = "linux")]
    Pipe(Pipe, usize),
}
impl Input {
    fn len(&self) -> usize {
        match self {
            Input::Memory(b) => b.len,
            #[cfg(target_os = "linux")]
            Input::Pipe(_, len) => *len,
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Job<'_> {
    /// Room for a block of `len` bytes. If chunks get text of their own, large
    /// blocks are used again and again.
    fn part(&self, arena: &mut Arena, len: usize) -> Part {
        let Sizes { block, headroom } = self.sizes;
        if self.opts.rewrites() && len >= block / 2 {
            let spare = lock(&self.output.spare).pop();
            return spare.unwrap_or_else(|| arena.part(headroom + block + PAD));
        }
        arena.part(headroom + len + PAD)
    }

    /// Reads what a regular file holds now. Returns the number of blocks.
    fn read_file(&self, pool: &Pool) -> u64 {
        let Ok(stat) = rustix::fs::fstat(self.fd) else { return 0 };
        if !rustix::fs::FileType::from_raw_mode(stat.st_mode).is_file() {
            return 0;
        }
        let Ok(start) = rustix::fs::tell(self.fd) else { return 0 };
        // Zero for files in /proc, whatever they hold.
        let size = (stat.st_size as u64).saturating_sub(start);
        let blocks = size.div_ceil(self.sizes.block as u64);
        pool.run(blocks as usize, |w, b| {
            let _guard = CloseOnPanic(&self.tails);
            if self.cancel.is_cancelled() {
                return self.tails.close();
            }
            let Sizes { block, headroom } = self.sizes;
            let at = b as u64 * block as u64;
            let len = (size - at).min(block as u64) as usize;
            let before = at.min(headroom as u64) as usize;
            let w = &mut *lock(&self.workers[w]);
            let mut part = self.part(&mut w.arena, len);
            let text = &mut part.get::<u8>()[headroom - before..][..before + len];
            let from = start + at - before as u64;
            let mut got = 0;
            let mut end = End::No;
            while got < text.len() {
                match rustix::io::pread(self.fd, &mut text[got..], from + got as u64) {
                    // Somebody has cut the file short.
                    Ok(0) => end = End::Eof,
                    Ok(n) => got += n,
                    Err(Errno::INTR) => {}
                    Err(e) => end = End::Failed(e.into()),
                }
                if !matches!(end, End::No) {
                    break;
                }
            }
            let head = match memchr::memrchr(self.opts.delimiter, &text[..before]) {
                _ if got < before => None,
                Some(i) => Some(before - i - 1),
                None => (before as u64 == at).then_some(before),
            };
            let len = got.saturating_sub(before);
            self.process(w, b as u64, Block { part, len, head }, end);
        });
        // Leave the offset where reading would have: other processes may
        // share it, and `read_stream` looks for more from there.
        let _ = rustix::fs::seek(self.fd, rustix::fs::SeekFrom::Start(start + size));
        blocks
    }

    /// Reads until the end of the input, starting with block number `next`.
    fn read_stream(&self, pool: &Pool, mut next: u64) {
        let mut reader = Reader::new(self);
        pool.scope(|s| {
            let _guard = CloseOnPanic(&self.tails);
            loop {
                if self.cancel.is_cancelled() || self.output.closed() {
                    return self.tails.close();
                }
                let (input, end) = reader.next(self);
                if let Some(pace) = &self.opts.pace {
                    pace(input.len());
                }
                let last = !matches!(end, End::No);
                let block = next;
                next += 1;
                if pool.threads() > 1 && !last && input.len() >= self.sizes.block / 2 {
                    s.spawn(move |w| self.load(w, block, input, end));
                    // Do not let input pile up if the others are slow.
                    while s.waiting() > pool.threads() && s.help() {}
                } else {
                    // `Tails` relies on earlier blocks having been started.
                    while s.help() {}
                    self.load(0, block, input, end);
                }
                if last {
                    break;
                }
            }
        });
    }

    fn load(&self, w: usize, block: u64, input: Input, end: End) {
        let _guard = CloseOnPanic(&self.tails);
        let w = &mut *lock(&self.workers[w]);
        match input {
            Input::Memory(b) => self.process(w, block, b, end),
            #[cfg(target_os = "linux")]
            Input::Pipe(pipe, len) => {
                let mut part = self.part(&mut w.arena, len);
                let text = &mut part.get::<u8>()[self.sizes.headroom..][..len];
                let (len, end) = match pipe.empty_into(text) {
                    Ok(()) => (len, end),
                    Err(e) => (0, End::Failed(e.into())),
                };
                lock(&self.pipes).push(pipe);
                self.process(w, block, Block { part, len, head: None }, end);
            }
        }
    }

    /// Turns a block into a chunk. `end` tells if no block after it counts.
    fn process(&self, w: &mut Worker, block: u64, b: Block, end: End) {
        let headroom = self.sizes.headroom;
        let Block { mut part, len, mut head } = b;
        let text = part.get::<u8>();
        let data = &text[headroom..headroom + len];
        // Where the lines of this chunk end, without the last delimiter.
        let last = match memchr::memrchr(self.opts.delimiter, data) {
            _ if !matches!(end, End::No) => {
                self.tails.leave(block, Vec::new());
                Some(len)
            }
            Some(i) => {
                self.tails.leave(block, data[i + 1..].to_vec());
                Some(i)
            }
            None => None,
        };
        let mut start = Vec::new();
        if head.is_none() || last.is_none() {
            let Some(t) = self.tails.take(block) else { return };
            (start, head) = (t, None);
        }
        // Offsets within a chunk have 32 bits.
        if start.len() + len + PAD >= u32::MAX as usize {
            self.tails.leave(block, Vec::new());
            let e = io::Error::other("a line is longer than 4 GB");
            return self.output.add(block, None, End::Failed(e));
        }
        let Some(last) = last else {
            start.extend_from_slice(data);
            self.tails.leave(block, start);
            return self.output.add(block, None, end);
        };
        let lines = if start.len() <= headroom {
            let from = headroom - head.unwrap_or(start.len());
            text[headroom - start.len()..headroom].copy_from_slice(&start);
            text[headroom + last..][..PAD].fill(0);
            (part, from..headroom + last + PAD)
        } else {
            let mut long = w.arena.part(start.len() + last + PAD);
            let to = long.get::<u8>();
            to[..start.len()].copy_from_slice(&start);
            to[start.len()..][..last].copy_from_slice(&text[headroom..][..last]);
            to[start.len() + last..].fill(0);
            (long, 0..start.len() + last + PAD)
        };
        let built = self.output.build(w, lines, !matches!(end, End::No));
        self.output.add(block, built, end);
    }
}

/// Whether more input follows.
enum End {
    No,
    Eof,
    Failed(io::Error),
}

/// Unfinished lines at the ends of blocks, for the blocks after them.
#[derive(Default)]
struct Tails {
    state: Mutex<TailState>,
    changed: Condvar,
}

#[derive(Default)]
struct TailState {
    left: HashMap<u64, Vec<u8>>,
    waiting: usize,
    /// Set when a worker gives up, so that others do not wait for it.
    closed: bool,
}

impl Tails {
    /// Leaves the start of a line for the block after this one.
    fn leave(&self, block: u64, start: Vec<u8>) {
        let mut g = lock(&self.state);
        g.left.insert(block, start);
        if g.waiting > 0 {
            self.changed.notify_all();
        }
    }
    /// What the block before this one left. Waits until it is loaded; its
    /// worker must have started. `None` if that will not happen any more.
    fn take(&self, block: u64) -> Option<Vec<u8>> {
        let Some(before) = block.checked_sub(1) else { return Some(Vec::new()) };
        let mut g = lock(&self.state);
        loop {
            if g.closed {
                return None;
            }
            if let Some(t) = g.left.remove(&before) {
                return Some(t);
            }
            g.waiting += 1;
            g = self.changed.wait(g).unwrap_or_else(|e| e.into_inner());
            g.waiting -= 1;
        }
    }
    fn close(&self) {
        lock(&self.state).closed = true;
        self.changed.notify_all();
    }
}

/// Lets go of the workers that wait for one that has panicked.
struct CloseOnPanic<'a>(&'a Tails);
impl Drop for CloseOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.close();
        }
    }
}

/// Builds chunks and appends them to the store in block order.
struct Output<'a> {
    store: &'a Store,
    opts: &'a IngestOptions,
    progress: &'a (dyn Fn() + Sync),
    state: Mutex<OutputState>,
    /// Memory for blocks that is free again, and its size.
    spare: Mutex<Vec<Part>>,
    full_part: usize,
}

#[derive(Default)]
struct OutputState {
    /// The block to append next, and those that are ready too early.
    next: u64,
    early: HashMap<u64, (Option<Built>, End)>,
    /// Colours at the end of the last block appended.
    style: Style,
    /// No further block counts, because of the error if there is one.
    closed: bool,
    error: Option<io::Error>,
}

struct Built {
    chunk: Chunk,
    /// The lines as they were read, if the chunk's text differs from them.
    raw: Option<(Part, Range<usize>, Vec<ItemSpan>)>,
    /// Colours that were taken to be in effect before and after.
    before: Style,
    after: Style,
}

impl Output<'_> {
    fn closed(&self) -> bool {
        lock(&self.state).closed
    }
    fn result(&self) -> io::Result<()> {
        lock(&self.state).error.take().map_or(Ok(()), Err)
    }

    /// Makes a chunk of whole lines, given as a range of `part` that holds
    /// text without the last delimiter and `PAD` zeros behind it. At the end
    /// of the input the last line does not count if it is empty, for then
    /// there was a delimiter before it.
    fn build(&self, w: &mut Worker, lines: (Part, Range<usize>), at_end: bool) -> Option<Built> {
        let (mut part, range) = lines;
        let text = &part.get::<u8>()[range.clone()];
        let end = text.len() - PAD;
        w.ends.clear();
        find_all(&text[..end], self.opts.delimiter, &mut w.ends);
        if !at_end || w.ends.last().map_or(0, |&e| e as usize + 1) < end {
            w.ends.push(end as u32);
        }
        if w.ends.is_empty() {
            return None;
        }
        let mut start = 0;
        let spans = w.ends.iter().map(|&e| {
            let s = ItemSpan { off: start, len: e - start };
            start = e + 1;
            s
        });

        // The colours before this block are known only if it is next. If not,
        // those before an earlier one are a good guess, as most lines leave
        // them as they were; `add` corrects wrong ones.
        let before = if self.opts.ansi { lock(&self.state).style } else { Style::default() };
        let plain = self.opts.transform.is_none()
            && (!self.opts.ansi || before == Style::default() && ansi::is_plain(&text[..end]));
        if !plain {
            let spans: Vec<ItemSpan> = spans.collect();
            let mut after = before;
            let chunk = self.rewrite(text, &spans, &mut after);
            let raw = Some((part, range, spans));
            return Some(Built { chunk, raw, before, after });
        }

        let n = w.ends.len();
        let mut items = w.arena.table::<ItemSpan>(n);
        items.get::<ItemSpan>().iter_mut().zip(spans).for_each(|(to, s)| *to = s);
        let mut sig = w.arena.table::<u64>(n);
        let mut trim_len = w.arena.table::<u16>(n);
        let mut non_ascii = w.arena.table::<u64>(n.div_ceil(64));
        non_ascii.get::<u64>().fill(0);
        let mut out =
            Summary { sig: sig.get(), trim_len: trim_len.get(), non_ascii: non_ascii.get() };
        summarize(text, items.get(), &mut out);
        let meta = Meta {
            trim_len: trim_len.freeze(),
            non_ascii: non_ascii.freeze(),
            sig: sig.freeze(),
        };
        let chunk = Chunk::new(part.narrow(range).freeze(), items.freeze(), Some(meta));
        Some(Built { chunk, raw: None, before, after: before })
    }

    /// Makes a chunk whose text differs from the input.
    fn rewrite(&self, text: &[u8], lines: &[ItemSpan], state: &mut Style) -> Chunk {
        let mut b = ChunkBuilder::with_capacity(text.len(), lines.len());
        let (mut shown, mut colors): (Vec<u8>, Vec<Span>) = Default::default();
        let mut output = Vec::new();
        for l in lines {
            let line = &text[l.off as usize..][..l.len as usize];
            let start = b.text.len();
            colors.clear();
            let Some(f) = &self.opts.transform else {
                ansi::strip(line, state, &mut b.text, &mut colors);
                b.end_item(b.text.len() - start, &colors);
                continue;
            };
            let keep = if self.opts.ansi {
                shown.clear();
                let keep = f(line, &mut shown);
                if keep {
                    ansi::strip(&shown, state, &mut b.text, &mut colors);
                }
                keep
            } else {
                f(line, &mut b.text)
            };
            if !keep {
                b.text.truncate(start);
                continue;
            }
            let colored = |s: &&Span| s.style.bg != Color::Default;
            let min = colors.iter().rfind(colored).map_or(0, |s| s.end as usize);
            let len = trim_end(&b.text[start..], min);
            b.text.truncate(start + len);
            while colors.last().is_some_and(|s| s.end as usize > len) {
                let s = colors.last_mut().unwrap();
                s.end = len as u32;
                if s.start >= s.end {
                    colors.pop();
                }
            }
            b.end_item(len, &colors);
            if self.opts.ansi {
                output.clear();
                ansi::strip(line, &mut Style::default(), &mut output, &mut Vec::new());
                b.set_output(&output);
            } else {
                b.set_output(line);
            }
        }
        let chunk = b.build();
        chunk.meta();
        chunk
    }

    /// Appends the block, and those that waited for it.
    fn add(&self, block: u64, built: Option<Built>, end: End) {
        let mut any = false;
        let mut g = lock(&self.state);
        g.early.insert(block, (built, end));
        while !g.closed {
            let next = g.next;
            let Some((built, end)) = g.early.remove(&next) else { break };
            g.next += 1;
            if let Some(mut b) = built {
                if b.before != g.style {
                    b.after = g.style;
                    b.chunk = match &mut b.raw {
                        Some((part, range, lines)) => {
                            let text = &part.get::<u8>()[range.clone()];
                            self.rewrite(text, lines, &mut b.after)
                        }
                        None => self.rewrite(b.chunk.raw(), b.chunk.items(), &mut b.after),
                    };
                }
                if let Some((part, ..)) = b.raw
                    && part.len() == self.full_part
                {
                    lock(&self.spare).push(part);
                }
                g.style = b.after;
                any |= !b.chunk.is_empty();
                if self.store.push_chunk(b.chunk).is_err() {
                    g.closed = true;
                    g.error = Some(io::Error::other("more than 4294967295 lines"));
                }
            }
            match end {
                End::No => {}
                End::Eof => g.closed = true,
                End::Failed(e) => (g.closed, g.error) = (true, Some(e)),
            }
        }
        drop(g);
        if any {
            (self.progress)();
        }
    }
}

/// Length of `text` without white space at its end, but at least `min`.
fn trim_end(text: &[u8], min: usize) -> usize {
    let mut len = text.len();
    while len > min {
        // Decode the last character: at most four bytes, and valid UTF-8.
        let n = match text[len - 1] {
            b if b < 0x80 => 1,
            _ => (2..=4.min(len))
                .find(|&n| std::str::from_utf8(&text[len - n..len]).is_ok())
                .unwrap_or(1),
        };
        let c = std::str::from_utf8(&text[len - n..len]).ok().and_then(|s| s.chars().next());
        if !c.is_some_and(char::is_whitespace) {
            break;
        }
        len -= n;
    }
    len.max(min)
}

/// Gathers input into blocks.
struct Reader {
    arena: Arena,
    /// The last read brought much at once: more of the same is likely.
    bulk: bool,
    /// How often in a row a read brought next to nothing.
    small_reads: u32,
    /// Blocks handed on because time was up.
    partial: u32,
    /// `splice` works here, as far as is known, and is worth it: it saves
    /// this thread the copying.
    #[cfg(target_os = "linux")]
    can_splice: bool,
}

enum Wait {
    Ready,
    TimeUp,
    Cancelled,
}

impl Reader {
    fn new(job: &Job) -> Self {
        Reader {
            arena: Arena::new(job.sizes.block * 2),
            bulk: false,
            small_reads: 0,
            partial: 0,
            #[cfg(target_os = "linux")]
            can_splice: job.workers.len() > 1,
        }
    }

    /// The next block, which may be empty if it is the last.
    fn next(&mut self, job: &Job) -> (Input, End) {
        #[cfg(target_os = "linux")]
        if self.bulk && self.can_splice {
            match job.empty_pipe() {
                Some(pipe) => return self.next_by_splice(job, pipe),
                None => self.can_splice = false,
            }
        }
        let part = job.part(&mut self.arena, job.sizes.block);
        self.fill(job, part, 0)
    }

    /// Reads into `part`, which holds `got` bytes, until it is nearly full,
    /// time is up, or there is no more.
    fn fill(&mut self, job: &Job, mut part: Part, mut got: usize) -> (Input, End) {
        let block = job.sizes.block;
        let text = &mut part.get::<u8>()[job.sizes.headroom..][..block];
        let mut deadline = (got > 0).then(|| self.deadline());
        let mut end = End::No;
        while got < block - block / 4 {
            let napped = self.small_reads >= 16;
            if napped {
                // A program that writes line by line. Reading each at once
                // would cost it, and us, a context switch per line.
                std::thread::sleep(Duration::from_micros(200));
            }
            match wait(job, deadline) {
                Wait::Ready => {}
                Wait::TimeUp => {
                    self.partial = self.partial.saturating_add(1);
                    break;
                }
                Wait::Cancelled => break,
            }
            match rustix::io::read(job.fd, &mut text[got..]) {
                Ok(0) => {
                    end = End::Eof;
                    break;
                }
                Ok(n) => {
                    got += n;
                    deadline.get_or_insert_with(|| self.deadline());
                    self.small_reads = match self.small_reads {
                        r if n < block / 64 => r.saturating_add(1),
                        r if napped && n < block / 8 => r,
                        _ => 0,
                    };
                    let bulk = n >= block / 8;
                    #[cfg(target_os = "linux")]
                    if bulk && !self.bulk {
                        // The writer then blocks less often. Fails for
                        // anything but a pipe, which is fine.
                        let _ = rustix::pipe::fcntl_setpipe_size(job.fd, PIPE_SIZE);
                    }
                    self.bulk = bulk;
                }
                Err(Errno::INTR | Errno::AGAIN) => {}
                Err(e) => {
                    end = End::Failed(e.into());
                    break;
                }
            }
        }
        if got < block / 2 || !job.opts.rewrites() {
            part = self.arena.shorten(part, job.sizes.headroom + got + PAD);
        }
        (Input::Memory(Block { part, len: got, head: None }), end)
    }

    fn deadline(&self) -> Instant {
        Instant::now() + FLUSH.saturating_mul(1 + self.partial / 1000).min(FLUSH_MAX)
    }

    /// As `next`, but only moves pages from pipe to pipe.
    #[cfg(target_os = "linux")]
    fn next_by_splice(&mut self, job: &Job, pipe: Pipe) -> (Input, End) {
        use rustix::pipe::{SpliceFlags, splice};
        let block = job.sizes.block;
        let (mut got, mut moves) = (0, 0);
        let mut end = End::No;
        let mut deadline = None;
        while got < block - block / 4 {
            match wait(job, deadline) {
                Wait::Ready => {}
                Wait::TimeUp => {
                    self.partial = self.partial.saturating_add(1);
                    break;
                }
                Wait::Cancelled => break,
            }
            let flags = SpliceFlags::NONBLOCK | SpliceFlags::MOVE;
            match splice(job.fd, None, &pipe.write, None, block - got, flags) {
                Ok(0) => {
                    end = End::Eof;
                    break;
                }
                Ok(n) => {
                    (got, moves) = (got + n, moves + 1);
                    deadline.get_or_insert_with(|| self.deadline());
                }
                Err(Errno::INTR) => {}
                // Not a pipe, or our own is full: it counts pages, however
                // little is on them. Go on with ordinary reads.
                Err(e @ (Errno::INVAL | Errno::AGAIN)) => {
                    self.can_splice = e != Errno::INVAL;
                    self.bulk = false;
                    let mut part = job.part(&mut self.arena, block);
                    let text = &mut part.get::<u8>()[job.sizes.headroom..][..got];
                    if let Err(e) = pipe.empty_into(text) {
                        let none = Block { part, len: 0, head: None };
                        return (Input::Memory(none), End::Failed(e.into()));
                    }
                    lock(&job.pipes).push(pipe);
                    return self.fill(job, part, got);
                }
                Err(e) => {
                    end = End::Failed(e.into());
                    break;
                }
            }
        }
        self.bulk = got >= moves * (block / 16);
        (Input::Pipe(pipe, got), end)
    }
}

/// Waits until there is something to read.
fn wait(job: &Job, deadline: Option<Instant>) -> Wait {
    let cancel = job.cancel.fd();
    loop {
        if job.cancel.is_cancelled() {
            return Wait::Cancelled;
        }
        let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
        if left.is_some_and(|d| d.is_zero()) {
            return Wait::TimeUp;
        }
        let limit = left.map(|d| Timespec { tv_sec: 0, tv_nsec: d.as_nanos() as _ });
        let mut fds = [
            PollFd::new(&job.fd, PollFlags::IN),
            PollFd::new(cancel.as_ref().unwrap_or(&job.fd), PollFlags::IN),
        ];
        match poll(&mut fds, limit.as_ref()) {
            Ok(0) => return Wait::TimeUp,
            // Also for errors, which `read` will report.
            Ok(_) if !fds[0].revents().is_empty() => return Wait::Ready,
            Ok(_) => {}
            Err(Errno::INTR | Errno::AGAIN) => {}
            Err(_) => return Wait::Ready,
        }
    }
}

/// Holds one block between the thread that waits for input and a worker.
#[cfg(target_os = "linux")]
struct Pipe {
    read: std::io::PipeReader,
    write: std::io::PipeWriter,
}

#[cfg(target_os = "linux")]
impl Pipe {
    /// Moves everything into `to`, which is as long as what the pipe holds.
    fn empty_into(&self, to: &mut [u8]) -> Result<(), Errno> {
        let mut got = 0;
        while got < to.len() {
            match rustix::io::read(&self.read, &mut to[got..]) {
                Ok(0) => return Err(Errno::IO),
                Ok(n) => got += n,
                Err(Errno::INTR) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Job<'_> {
    /// `None` if the system is short of them.
    fn empty_pipe(&self) -> Option<Pipe> {
        if let Some(p) = lock(&self.pipes).pop() {
            return Some(p);
        }
        let (read, write) = std::io::pipe().ok()?;
        rustix::pipe::fcntl_setpipe_size(&write, PIPE_SIZE).ok()?;
        Some(Pipe { read, write })
    }
}

/// The most that unprivileged processes may ask for by default.
#[cfg(target_os = "linux")]
const PIPE_SIZE: usize = 1 << 20;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::AsFd;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TINY: &[Sizes] = &[
        Sizes { block: 1, headroom: 0 },
        Sizes { block: 7, headroom: 3 },
        Sizes { block: 64, headroom: 64 },
        Sizes { block: 1000, headroom: 20 },
        SIZES,
    ];

    /// What fzf makes items of: all lines, and what follows the last
    /// delimiter unless it is empty.
    fn model(data: &[u8], delim: u8) -> Vec<&[u8]> {
        let mut v: Vec<&[u8]> = data.split(|&b| b == delim).collect();
        if v.last().is_some_and(|l| l.is_empty()) {
            v.pop();
        }
        v
    }

    fn file(data: &[u8]) -> File {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("fzr-ingest-{}-{n}", std::process::id()));
        let mut f = File::options().read(true).write(true).create_new(true).open(&p).unwrap();
        std::fs::remove_file(p).unwrap();
        f.write_all(data).unwrap();
        f.rewind().unwrap();
        f
    }

    fn read(fd: impl AsFd, opts: &IngestOptions, threads: usize, sizes: Sizes) -> Arc<Store> {
        let (store, pool) = (Store::new(), Pool::new(threads));
        read_sized(fd.as_fd(), &store, opts, &pool, &Cancel::new(), &|| {}, sizes).unwrap();
        store
    }

    fn texts(store: &Store) -> Vec<Vec<u8>> {
        let s = store.snapshot();
        (0..s.total).map(|i| s.text(i).to_vec()).collect()
    }

    /// Checks that chunks keep the promises that searching relies on.
    fn check_chunks(store: &Store) {
        for c in store.snapshot().chunks {
            assert!(!c.is_empty() && c.raw().ends_with(&[0; PAD]));
            let mut end = 0;
            let mut b = ChunkBuilder::new();
            for (i, s) in c.items().iter().enumerate() {
                assert!(s.off >= end);
                end = s.off + s.len;
                b.push(c.text(i));
            }
            assert!(end as usize + PAD <= c.raw().len());
            let same = b.build();
            assert_eq!(*c.meta().sig, *same.meta().sig);
            assert_eq!(*c.meta().trim_len, *same.meta().trim_len);
            assert_eq!(*c.meta().non_ascii, *same.meta().non_ascii);
        }
    }

    fn random_input(r: &mut Rng, delim: u8) -> Vec<u8> {
        let mut data = Vec::new();
        let (lines, max) = (r.below(300), *r.pick(&[1, 4, 30, 200, 3000]));
        for _ in 0..lines {
            for _ in 0..r.below(max) {
                data.push(*r.pick(b"ab /\r\t\xc3\xa9\n\0"));
            }
            data.push(delim);
        }
        if r.below(2) == 0 {
            data.pop();
        }
        data
    }

    /// Writes `data` to a pipe in random pieces from another thread.
    fn with_pipe<R>(data: &[u8], seed: u64, f: impl FnOnce(std::io::PipeReader) -> R) -> R {
        let (rx, mut tx) = std::io::pipe().unwrap();
        std::thread::scope(|s| {
            s.spawn(move || {
                let mut r = Rng::new(seed);
                let mut rest = data;
                while !rest.is_empty() {
                    let max = *r.pick(&[1, 100, 5000, 200_000]);
                    let (now, later) = rest.split_at(rest.len().min(1 + r.below(max)));
                    if tx.write_all(now).is_err() {
                        break;
                    }
                    rest = later;
                }
            });
            f(rx)
        })
    }

    #[test]
    fn every_source_and_block_size_gives_the_same_lines() {
        let mut r = Rng::new(1);
        for round in 0..120 {
            let delimiter = *r.pick(b"\n\0");
            let (threads, sizes) = (1 + r.below(4), *r.pick(TINY));
            let mut data = random_input(&mut r, delimiter);
            data.truncate(sizes.block * 500);
            let want = model(&data, delimiter);
            let opts = IngestOptions { delimiter, ..Default::default() };
            let store = read(file(&data), &opts, threads, sizes);
            assert_eq!(texts(&store), want, "file, round {round}");
            check_chunks(&store);
            let store = with_pipe(&data, round, |p| read(p, &opts, threads, sizes));
            assert_eq!(texts(&store), want, "pipe, round {round}");
            check_chunks(&store);
        }
    }

    #[test]
    fn large_inputs_take_every_path() {
        let mut r = Rng::new(2);
        let mut data = Vec::new();
        while data.len() < 6 << 20 {
            let n = if r.below(5000) == 0 { r.below(900_000) } else { r.below(150) };
            let c = b'a' + r.below(26) as u8;
            data.resize(data.len() + n, c);
            data.push(b'\n');
        }
        let want = model(&data, b'\n');
        let opts = IngestOptions::default();
        for threads in [1, 2, 4] {
            let store = read(file(&data), &opts, threads, SIZES);
            assert!(texts(&store) == want, "file, {threads} threads");
            check_chunks(&store);
            let store = with_pipe(&data, 7, |p| read(p, &opts, threads, SIZES));
            assert!(texts(&store) == want, "pipe, {threads} threads");
            check_chunks(&store);
            // Neither a chunk per read nor one for everything.
            let chunks = store.snapshot().chunks.len();
            assert!((10..100).contains(&chunks), "{chunks} chunks");
        }
    }

    #[test]
    fn small_details_of_lines() {
        let lines = |data: &[u8], delimiter| {
            let opts = IngestOptions { delimiter, ..Default::default() };
            texts(&read(file(data), &opts, 2, SIZES))
        };
        assert!(lines(b"", b'\n').is_empty());
        assert_eq!(lines(b"\n", b'\n'), [b""]);
        assert_eq!(lines(b"a\r\n\r\nb", b'\n'), [&b"a\r"[..], b"\r", b"b"]);
        assert_eq!(lines(b"a\nb\0\0c\n", 0), [&b"a\nb"[..], b"", b"c\n"]);
    }

    #[test]
    fn files_are_read_from_their_offset_and_left_at_the_end() {
        let mut f = file(b"one\ntwo\nthree\nfour");
        f.seek(SeekFrom::Start(5)).unwrap();
        let store = read(&f, &IngestOptions::default(), 2, TINY[1]);
        assert_eq!(texts(&store), [&b"wo"[..], b"three", b"four"]);
        assert_eq!(f.stream_position().unwrap(), 18);
        f.seek(SeekFrom::Start(100)).unwrap();
        assert_eq!(read(&f, &IngestOptions::default(), 2, SIZES).total(), 0);
    }

    #[test]
    fn files_that_change_meanwhile() {
        let data: Vec<u8> = (0..100).flat_map(|i| format!("{i}\n").into_bytes()).collect();
        for grow in [true, false] {
            let f = file(&data);
            let changed = AtomicUsize::new(0);
            let change = || {
                if changed.fetch_add(1, Ordering::Relaxed) == 0 {
                    if grow {
                        let end = data.len() as u64;
                        rustix::io::pwrite(&f, b"more\nlines", end).unwrap();
                    } else {
                        f.set_len(101).unwrap();
                    }
                }
            };
            let (store, pool) = (Store::new(), Pool::new(1));
            let opts = IngestOptions::default();
            read_sized(f.as_fd(), &store, &opts, &pool, &Cancel::new(), &change, TINY[1]).unwrap();
            let mut now = Vec::new();
            (&f).rewind().unwrap();
            (&f).read_to_end(&mut now).unwrap();
            assert_ne!(now.len(), data.len());
            assert_eq!(texts(&store), model(&now, b'\n'));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn proc_files_have_no_size() {
        let want = std::fs::read("/proc/filesystems").unwrap();
        let f = File::open("/proc/filesystems").unwrap();
        assert_eq!(f.metadata().unwrap().len(), 0);
        let store = read(f, &IngestOptions::default(), 2, SIZES);
        assert!(!want.is_empty());
        assert_eq!(texts(&store), model(&want, b'\n'));
    }

    #[test]
    fn lines_of_a_slow_pipe_appear_before_it_ends() {
        let (rx, mut tx) = std::io::pipe().unwrap();
        rustix::io::ioctl_fionbio(&rx, true).unwrap();
        let (store, pool) = (Store::new(), Pool::new(2));
        let (seen, on_seen) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                let opts = IngestOptions::default();
                let tell = || seen.send(()).unwrap();
                read_fd(rx.as_fd(), &store, &opts, &pool, &Cancel::new(), &tell).unwrap();
            });
            for i in 1..5 {
                tx.write_all(b"line\nunfin").unwrap();
                on_seen.recv_timeout(Duration::from_secs(20)).expect("an update");
                assert_eq!(store.total(), i);
            }
            drop(tx);
        });
        assert_eq!(store.total(), 5);
        assert_eq!(store.snapshot().text(4), b"unfin");
    }

    #[test]
    fn cancelling_ends_a_read_that_waits() {
        let (rx, mut tx) = std::io::pipe().unwrap();
        tx.write_all(b"one\ntwo").unwrap();
        let (store, pool, cancel) = (Store::new(), Pool::new(2), Cancel::new());
        let stop = || cancel.cancel();
        // The writer stays open, so only cancellation can end this.
        let opts = IngestOptions::default();
        read_fd(rx.as_fd(), &store, &opts, &pool, &cancel, &stop).unwrap();
        assert_eq!(texts(&store), [b"one"]);
        drop(tx);
        let store = Store::new();
        let f = file(b"a\nb\n");
        read_fd(f.as_fd(), &store, &opts, &pool, &cancel, &|| {}).unwrap();
        assert_eq!(store.total(), 0);
    }

    #[test]
    fn errors_come_after_what_was_read() {
        use std::os::unix::net::UnixStream;
        let (store, pool, opts) = (Store::new(), Pool::new(2), IngestOptions::default());
        let read = |fd: BorrowedFd| read_fd(fd, &store, &opts, &pool, &Cancel::new(), &|| {});
        assert!(read(File::open("/").unwrap().as_fd()).is_err());
        assert_eq!(store.total(), 0);
        // Closing a socket with unread data resets the connection.
        let (mut near, mut far) = UnixStream::pair().unwrap();
        far.write_all(b"one\ntwo\nthr").unwrap();
        near.write_all(b"unread").unwrap();
        drop(far);
        let result = read(near.as_fd());
        assert_eq!(texts(&store), [&b"one"[..], b"two", b"thr"]);
        if cfg!(target_os = "linux") {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::ConnectionReset);
        }
    }

    #[test]
    fn a_panic_in_a_transform_does_not_hang() {
        let data = b"x\n".repeat(5000);
        let n = AtomicUsize::new(0);
        let f = move |_: &[u8], _: &mut Vec<u8>| {
            assert!(n.fetch_add(1, Ordering::Relaxed) != 700, "bad line");
            true
        };
        let opts = IngestOptions { transform: Some(Arc::new(f)), ..Default::default() };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            read(file(&data), &opts, 4, TINY[2])
        }));
        assert!(r.is_err());
    }

    /// Lines with their text and colours, made one after the other.
    fn stripped(data: &[u8]) -> Vec<(Vec<u8>, Vec<Span>)> {
        let mut state = Style::default();
        let strip = |l: &&[u8]| {
            let (mut text, mut spans) = (Vec::new(), Vec::new());
            ansi::strip(l, &mut state, &mut text, &mut spans);
            (text, spans)
        };
        model(data, b'\n').iter().map(strip).collect()
    }

    fn colored(store: &Store) -> Vec<(Vec<u8>, Vec<Span>)> {
        let s = store.snapshot();
        let item = |i| {
            let (c, k) = s.locate(i);
            assert_eq!(c.output(k), c.text(k));
            (c.text(k).to_vec(), c.colors(k).to_vec())
        };
        (0..s.total).map(item).collect()
    }

    #[test]
    fn colours_carry_across_blocks() {
        let mut r = Rng::new(3);
        let opts = IngestOptions { ansi: true, ..Default::default() };
        for round in 0..150 {
            let mut data = Vec::new();
            // From colours in every line to a few in thousands of lines.
            let one_in = *r.pick(&[1, 3, 50, 2000]);
            for _ in 0..r.below(3000) {
                for _ in 0..r.below(3) {
                    if r.below(one_in) == 0 {
                        data.extend(*r.pick(&[
                            &b"\x1b[31m"[..], b"\x1b[0m", b"\x1b[m", b"\x1b[1;44m", b"\x1b[K",
                            b"\x1b[38;5;200m", b"\x08", b"\x1b",
                        ]));
                    }
                    data.extend(&b"text"[..r.below(5)]);
                }
                data.push(b'\n');
            }
            let (threads, sizes) = (1 + r.below(4), *r.pick(&TINY[1..]));
            let store = read(file(&data), &opts, threads, sizes);
            assert!(colored(&store) == stripped(&data), "file, round {round}");
            check_chunks(&store);
            let store = with_pipe(&data, round, |p| read(p, &opts, threads, sizes));
            assert!(colored(&store) == stripped(&data), "pipe, round {round}");
        }
    }

    #[test]
    fn transforms_change_the_text_but_not_the_output() {
        // Drops lines without a comma, shows what follows it.
        let f = |l: &[u8], out: &mut Vec<u8>| match memchr::memchr(b',', l) {
            Some(i) => {
                out.extend_from_slice(&l[i + 1..]);
                true
            }
            None => {
                out.extend_from_slice(b"junk");
                false
            }
        };
        let data = "1,one \t\n2\n\x1b[31m3,three\x1b[0m\n4,\x1b[1;42mfour  \x1b[0m \n5,five\u{3000}\u{a0}\n6,  \n".as_bytes();
        for (ansi, threads) in [(false, 1), (false, 3), (true, 1), (true, 3)] {
            for &sizes in TINY {
                let opts = IngestOptions { ansi, transform: Some(Arc::new(f)), ..Default::default() };
                let store = read(file(data), &opts, threads, sizes);
                let s = store.snapshot();
                assert_eq!(s.total, 5);
                assert_eq!((s.text(0), s.output(0)), (&b"one"[..], &b"1,one \t"[..]));
                assert_eq!(s.text(3), b"five");
                assert_eq!(s.output(3), "5,five\u{3000}\u{a0}".as_bytes());
                assert_eq!((s.text(4), s.output(4)), (&b""[..], &b"6,  "[..]));
                if ansi {
                    assert_eq!((s.text(1), s.output(1)), (&b"three"[..], &b"3,three"[..]));
                    // White space with a background is visible, so it stays.
                    assert_eq!((s.text(2), s.output(2)), (&b"four  "[..], &b"4,four   "[..]));
                    let (c, i) = s.locate(2);
                    assert_eq!((c.colors(i)[0].start, c.colors(i)[0].end), (0, 6));
                } else {
                    assert_eq!(s.text(1), b"three\x1b[0m");
                }
            }
        }
    }

    #[test]
    fn trimming_the_end() {
        for (text, min, want) in [
            (&b""[..], 0, 0),
            (b"a b \t\r", 0, 3),
            (b"a   ", 3, 3),
            (b"a   ", 4, 4),
            ("x\u{2003}\u{85} ".as_bytes(), 0, 1),
            (b"x\xff ", 0, 2),
            (b" \xe2\x80", 0, 3),
            (b"  ", 0, 0),
        ] {
            assert_eq!(trim_end(text, min), want, "{text:?} {min}");
        }
    }
}
