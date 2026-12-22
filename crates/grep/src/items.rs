//! Turns matching lines into items and puts them into the store in order.
use fzr_core::{Attr, Cancel, Chunk, ChunkBuilder, Color, Span, Store, Style};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::lines::{Line, Scan};

/// Longer lines are shown in part, and printed in full unless they are longer
/// than `MAX_PRINTED`.
const MAX_SHOWN: usize = 512;
const MAX_PRINTED: usize = 64 << 10;
/// Text kept in front of the first match of a long line.
const LEAD: usize = 100;

const CHUNK_TEXT: usize = 256 << 10;
/// Fewer results than this wait up to `DELAY` for company.
const SMALL: usize = 32 << 10;
const DELAY: Duration = Duration::from_millis(4);

const fn style(color: u8, attr: Attr) -> Style {
    Style { fg: Color::Indexed(color), bg: Color::Default, attr }
}
/// ripgrep's default colours.
const PATH: Style = style(5, Attr::NONE);
const NUMBER: Style = style(2, Attr::NONE);
const MATCH: Style = style(1, Attr::BOLD);

/// Items built by one task.
#[derive(Default)]
pub struct Batch {
    text: Vec<u8>,
    spans: Vec<Span>,
    items: Vec<Item>,
}

struct Item {
    /// Where the item's text and spans end in the batch.
    text: usize,
    spans: usize,
    /// What is printed, if it is not the text.
    printed: Option<Box<[u8]>>,
}

impl Batch {
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Adds `path:line:column:text`.
    pub fn push(&mut self, path: &[u8], scan: &mut Scan, line: Line) {
        let (text, base) = (scan.text, self.text.len());
        let start = line.hit.start as usize;
        let end =
            if line.end > start && text[line.end - 1] == b'\r' { line.end - 1 } else { line.end };

        self.text.extend_from_slice(path);
        self.span(0..path.len(), PATH);
        self.text.push(b':');
        let number = self.text.len() - base;
        self.number(line.hit.number as usize);
        self.span(number..self.text.len() - base, NUMBER);
        self.text.push(b':');
        self.number(line.at.start - start + 1);
        self.text.push(b':');

        let mut printed = None;
        let shown = if end - start <= MAX_SHOWN {
            start..end
        } else {
            if end - start <= MAX_PRINTED {
                printed = Some([&self.text[base..], &text[start..end]].concat().into());
            }
            window(text, start..end, line.at.start)
        };
        if shown.start > start {
            self.text.extend_from_slice("…".as_bytes());
        }
        let offset = self.text.len() - base;
        self.text.extend_from_slice(&text[shown.clone()]);
        if shown.end < end {
            self.text.extend_from_slice("…".as_bytes());
        }

        let mut at = Some(line.at);
        while let Some(m) = at {
            // An empty match shows nothing, but the next may.
            let next = if m.is_empty() { m.end + 1 } else { m.end };
            let m = m.start.min(shown.end)..m.end.min(shown.end);
            self.span(offset + m.start - shown.start..offset + m.end - shown.start, MATCH);
            at = if next < shown.end { scan.first(line.part, next..shown.end) } else { None };
        }
        self.items.push(Item { text: self.text.len(), spans: self.spans.len(), printed });
    }

    fn number(&mut self, mut n: usize) {
        let mut digits = [0; 20];
        let mut i = digits.len();
        loop {
            i -= 1;
            digits[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        self.text.extend_from_slice(&digits[i..]);
    }

    /// Styles bytes of the item being built.
    fn span(&mut self, range: Range<usize>, style: Style) {
        if range.is_empty() {
            return;
        }
        let (start, end) = (range.start as u32, range.end as u32);
        let first = self.items.last().map_or(0, |i| i.spans);
        if let Some(last) = self.spans[first..].last_mut()
            && last.end == start
            && last.style == style
        {
            last.end = end;
        } else {
            self.spans.push(Span { start, end, style });
        }
    }

    pub fn truncate(&mut self, items: usize) {
        self.items.truncate(items);
        let (text, spans) = self.items.last().map_or((0, 0), |i| (i.text, i.spans));
        self.text.truncate(text);
        self.spans.truncate(spans);
    }

    fn append(&mut self, o: &mut Batch) {
        let (text, spans) = (self.text.len(), self.spans.len());
        self.text.extend_from_slice(&o.text);
        self.spans.extend_from_slice(&o.spans);
        self.items.extend(o.items.drain(..).map(|i| Item {
            text: i.text + text,
            spans: i.spans + spans,
            printed: i.printed,
        }));
    }

    /// Empties the batch, which keeps its memory. The expensive part of making
    /// chunks happens here, where it runs in parallel, unless `whole` asks for
    /// a batch that can still be truncated.
    pub fn take(&mut self, whole: bool) -> Items {
        let items = if whole || self.text.len() < SMALL {
            let mut few = Batch::default();
            few.append(self);
            Items::Few(few)
        } else {
            Items::Many(self.build(), self.len())
        };
        self.truncate(0);
        items
    }

    fn build(&self) -> Vec<ChunkBuilder> {
        let mut out = Vec::new();
        let (mut first, mut text, mut spans) = (0, 0, 0);
        while first < self.items.len() {
            let rest = &self.items[first..];
            let n = rest.partition_point(|i| i.text < text + CHUNK_TEXT) + 1;
            let items = &rest[..n.min(rest.len())];
            // Only a chunk with a shortened line needs a second copy of its text.
            let shortened = items.iter().any(|i| i.printed.is_some());
            let bytes = items[items.len() - 1].text - text;
            let mut chunk = ChunkBuilder::with_capacity(bytes, items.len());
            for item in items {
                let (shown, colors) = (&self.text[text..item.text], &self.spans[spans..item.spans]);
                if shortened {
                    let printed = item.printed.as_deref().unwrap_or(shown);
                    chunk.push_transformed(shown, printed, colors.into());
                } else {
                    chunk.push_colored(shown, colors);
                }
                (text, spans) = (item.text, item.spans);
            }
            first += items.len();
            out.push(chunk);
        }
        out
    }
}

/// The part of a long line to show: about `MAX_SHOWN` bytes around `at`.
fn window(text: &[u8], line: Range<usize>, at: usize) -> Range<usize> {
    let mut start = at.saturating_sub(LEAD).max(line.start).min(line.end - MAX_SHOWN);
    let mut end = start + MAX_SHOWN;
    let inside_char = |i: usize| text[i] & 0xc0 == 0x80;
    // Bounded, as the text may not be UTF-8.
    for _ in 0..3 {
        if start > line.start && start < at && inside_char(start) {
            start += 1;
        }
        if end < line.end && inside_char(end) {
            end -= 1;
        }
    }
    start..end
}

/// What one task contributes, ready to be put in order.
pub struct Done {
    /// The unit the items come from.
    pub unit: usize,
    pub items: Items,
    /// The slot and file, if other units hold more of the same file.
    pub piece_of: Option<(usize, u32)>,
}

pub enum Items {
    Few(Batch),
    Many(Vec<ChunkBuilder>, usize),
}

/// Puts results into the store in the order of their tasks, soon but not one
/// by one.
pub struct Output<'a> {
    store: &'a Store,
    cancel: &'a Cancel,
    progress: &'a (dyn Fn() + Sync),
    max_items: usize,
    max_per_file: usize,
    /// Set once `max_items` is reached.
    pub full: AtomicBool,
    state: Mutex<State>,
}

/// Items `start..start + len` of a chunk came from `unit`.
pub struct Placed {
    pub unit: usize,
    pub chunk: Arc<Chunk>,
    pub start: usize,
    pub len: usize,
}

#[derive(Default)]
struct State {
    next: usize,
    waiting: BTreeMap<usize, Done>,
    pending: Batch,
    /// Units and item counts behind `pending`.
    sources: Vec<(usize, usize)>,
    pushed: Option<Instant>,
    placed: Vec<Placed>,
    total: usize,
    /// Results were left out because there were too many.
    limited: bool,
    piece: Option<(usize, u32)>,
    piece_items: usize,
}

impl<'a> Output<'a> {
    pub fn new(
        store: &'a Store,
        cancel: &'a Cancel,
        progress: &'a (dyn Fn() + Sync),
        max_items: usize,
        max_per_file: usize,
    ) -> Self {
        let (full, state) = Default::default();
        Output { store, cancel, progress, max_items, max_per_file, full, state }
    }

    /// Hands in the results of task `seq`; every task must do so once, in any
    /// order. After a cancel nothing more is stored.
    pub fn done(&self, seq: usize, done: Done) {
        if self.cancel.is_cancelled() {
            return;
        }
        let mut guard = self.state.lock().unwrap();
        let s = &mut *guard;
        s.waiting.insert(seq, done);
        let mut news = false;
        while let Some(done) = s.waiting.remove(&s.next) {
            s.next += 1;
            news |= self.accept(s, done);
        }
        if s.pushed.is_none_or(|t| t.elapsed() >= DELAY) {
            news |= self.flush(s);
        }
        drop(guard);
        if news {
            (self.progress)();
        }
    }

    /// Ends a run of tasks; the next one counts from 0 again.
    pub fn finish(&self) {
        let mut s = self.state.lock().unwrap();
        (s.next, s.piece) = (0, None);
        s.waiting.clear();
        let news = !self.cancel.is_cancelled() && self.flush(&mut s);
        drop(s);
        if news {
            (self.progress)();
        }
    }

    /// Number of items in the store, and whether some had to be left out.
    pub fn outcome(&self) -> (usize, bool) {
        let s = self.state.lock().unwrap();
        (s.total, s.limited)
    }

    /// Takes back all items of the given units.
    pub fn withdraw(&self, gone: impl Fn(usize) -> bool) {
        let mut s = self.state.lock().unwrap();
        let mut n = 0;
        s.placed.retain(|p| {
            let gone = gone(p.unit);
            if gone {
                (p.start..p.start + p.len).for_each(|i| p.chunk.kill(i));
                n += p.len;
            }
            !gone
        });
        s.total -= n;
        self.full.store(s.total >= self.max_items, Ordering::Relaxed);
        drop(s);
        if n > 0 {
            (self.progress)();
        }
    }

    fn accept(&self, s: &mut State, mut done: Done) -> bool {
        if self.full.load(Ordering::Relaxed) {
            return false;
        }
        if done.piece_of.is_some()
            && let Items::Few(batch) = &mut done.items
        {
            if s.piece != done.piece_of {
                (s.piece, s.piece_items) = (done.piece_of, 0);
            }
            batch.truncate(self.max_per_file - s.piece_items);
            s.piece_items += batch.len();
        }
        let mut news = false;
        let n = match done.items {
            Items::Few(mut batch) => {
                let n = batch.len();
                if n > 0 {
                    s.sources.push((done.unit, n));
                    s.pending.append(&mut batch);
                }
                if s.pending.text.len() >= SMALL {
                    news = self.flush(s);
                }
                n
            }
            Items::Many(chunks, n) => {
                self.flush(s);
                for b in chunks {
                    let len = b.len();
                    let chunk = self.store.push(b);
                    s.placed.push(Placed { unit: done.unit, chunk, start: 0, len });
                }
                s.pushed = Some(Instant::now());
                news = true;
                n
            }
        };
        s.total += n;
        if s.total >= self.max_items {
            self.full.store(true, Ordering::Relaxed);
            s.limited = true;
        }
        news
    }

    /// Moves the pending items to the store. True if there were any.
    fn flush(&self, s: &mut State) -> bool {
        if s.sources.is_empty() {
            return false;
        }
        let mut sources = std::mem::take(&mut s.sources).into_iter();
        let (mut unit, mut left) = (0, 0);
        let chunks = s.pending.build();
        s.pending.truncate(0);
        for b in chunks {
            let (len, mut start) = (b.len(), 0);
            let chunk = self.store.push(b);
            while start < len {
                if left == 0 {
                    (unit, left) = sources.next().expect("counts add up");
                }
                let n = left.min(len - start);
                s.placed.push(Placed { unit, chunk: chunk.clone(), start, len: n });
                (start, left) = (start + n, left - n);
            }
        }
        s.pushed = Some(Instant::now());
        true
    }
}
