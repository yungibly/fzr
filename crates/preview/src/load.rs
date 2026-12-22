//! From a path to a window of highlighted lines.
use crate::doc::{Doc, Kind, Line, Request};
use crate::lex::{self, Lang, Paint, State};
use crate::plain;
use crate::source::{Ident, LONG, Lines, Next, Source};
use crate::text::{AnsiReader, Builder, mark};
use crate::theme::{Class, Theme};
use fzr_core::{Cancel, Span, Style};
use memchr::{memchr_iter, memrchr};
use std::fs;
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Lines in a window, beyond those it must hold.
const WINDOW: usize = 512;
/// A window that already holds enough stops growing at this many bytes.
const ENOUGH: usize = 256 << 10;
/// Bytes read for one window. Reached only by lines of many megabytes.
const BUDGET: u64 = 8 << 20;
/// How far back to go for certainty about the state at a line. Beyond it, a
/// guess is made from `RUN_UP` bytes.
const LOOK_BACK: u64 = 2 << 20;
const RUN_UP: u64 = 128 << 10;
/// Text in UTF-16 is converted whole, up to this many bytes of it.
const CONVERTED: usize = 8 << 20;
/// Files up to this size have their lines counted unasked.
const COUNTED: u64 = 64 << 20;

/// What is known about a version of a text file, shared by its documents.
#[derive(Debug)]
pub(crate) struct Facts {
    ident: Ident,
    size: u64,
    lang: Option<&'static Lang>,
    utf16: Option<Endian>,
    total: OnceLock<usize>,
    /// Starts of lines, in order. The first is the first line of the file.
    marks: Mutex<Vec<Mark>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Endian {
    Little,
    Big,
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    line: usize,
    offset: u64,
    /// What the lines before leave behind, if they have been looked at.
    carry: Option<Carry>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Carry {
    state: State,
    /// For text with colours of its own.
    style: Style,
}

impl std::fmt::Debug for Lang {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

impl Facts {
    pub fn total(&self) -> Option<usize> {
        self.total.get().copied()
    }

    pub fn language(&self) -> Option<&'static str> {
        self.lang.map(|l| l.name)
    }

    /// Whether counting the lines is worth doing before anyone asks.
    pub fn countable(&self) -> bool {
        self.total().is_none() && self.size <= COUNTED
    }

    fn marks(&self) -> std::sync::MutexGuard<'_, Vec<Mark>> {
        self.marks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Distance between marks: dense enough to make jumps instant, sparse
    /// enough to stay small for any file.
    fn spacing(&self) -> u64 {
        (self.size >> 14).max(64 << 10)
    }

    fn remember(&self, new: &[Mark]) {
        let mut marks = self.marks();
        for m in new {
            match marks.binary_search_by_key(&m.offset, |m| m.offset) {
                Ok(i) => marks[i].carry = marks[i].carry.or(m.carry),
                Err(i) => marks.insert(i, *m),
            }
        }
    }

    /// Counts lines until `line` is behind or the file ends, in which case
    /// `total` becomes known. Returns false if cancelled.
    fn reach(&self, source: &Source, line: usize, cancel: &Cancel) -> io::Result<bool> {
        if self.total().is_some() {
            return Ok(true);
        }
        let Some(last) = self.marks().last().copied() else { return Ok(true) };
        let spacing = self.spacing() as usize;
        let (mut number, mut offset) = (last.line, last.offset);
        let mut new = Vec::new();
        let mut buf = Vec::with_capacity(spacing.max(256 << 10));
        // Whether the last line seen lacks its line break.
        let mut open = false;
        while number <= line {
            if cancel.is_cancelled() {
                self.remember(&new);
                return Ok(false);
            }
            buf.clear();
            if source.read(offset, buf.capacity(), &mut buf)? == 0 {
                let _ = self.total.set(number + open as usize);
                break;
            }
            for piece in buf.chunks(spacing) {
                if let Some(n) = memrchr(b'\n', piece) {
                    number += memchr_iter(b'\n', piece).count();
                    new.push(Mark { line: number, offset: offset + n as u64 + 1, carry: None });
                }
                offset += piece.len() as u64;
                open = piece.last() != Some(&b'\n');
            }
        }
        self.remember(&new);
        Ok(true)
    }

    /// The offset of the last mark up to `line`.
    fn near(&self, line: usize) -> u64 {
        let marks = self.marks();
        marks[marks.partition_point(|m| m.line <= line).saturating_sub(1)].offset
    }

    /// Where to start reading so as to know the state at `line`, and whether
    /// the state there is certain.
    fn before(&self, line: usize) -> (Mark, bool) {
        let marks = self.marks();
        let near = marks.partition_point(|m| m.line <= line).saturating_sub(1);
        let sure = marks[..=near].iter().rposition(|m| m.carry.is_some()).unwrap_or(0);
        if self.lang.is_none() {
            return (marks[near], sure == near);
        }
        if marks[near].offset - marks[sure].offset <= LOOK_BACK {
            return (marks[sure], true);
        }
        let from = marks[near].offset.saturating_sub(RUN_UP);
        let guess = marks.partition_point(|m| m.offset <= from).saturating_sub(1);
        (marks[guess.max(sure)], guess <= sure)
    }
}

pub(crate) struct Loader {
    pub theme: Theme,
    pub tabstop: usize,
    pub rows: usize,
    pub max_line: usize,
}

pub(crate) enum Loaded {
    /// The document is still that of the version asked about.
    Same,
    /// A new document, and the version it shows if that can be told apart.
    New(Doc, Option<Ident>),
    Cancelled,
}

/// What scrolling led to.
pub(crate) struct Moved {
    /// A new first window, if the file has changed.
    pub first: Option<(Doc, Option<Ident>)>,
    /// None if cancelled or if there are no lines to scroll any more.
    pub view: Option<Doc>,
}

impl Loader {
    /// Loads the first window for `r`, unless the file is still at `known`.
    pub fn load(&self, r: &Request, known: Option<Ident>, cancel: &Cancel) -> Loaded {
        let mut ident = None;
        let doc = self.try_load(r, known, &mut ident, cancel);
        match doc {
            Ok(Some(doc)) => Loaded::New(doc, ident),
            Ok(None) if cancel.is_cancelled() => Loaded::Cancelled,
            Ok(None) => Loaded::Same,
            Err(e) => Loaded::New(plain::error(&r.path, &e, &self.theme), None),
        }
    }

    /// None if cancelled or unchanged.
    fn try_load(
        &self,
        r: &Request,
        known: Option<Ident>,
        ident: &mut Option<Ident>,
        cancel: &Cancel,
    ) -> io::Result<Option<Doc>> {
        let remark = |kind, text: &str| Ok(Some(plain::remark(kind, text, &self.theme)));
        let meta = fs::metadata(&r.path)?;
        let now = Ident::new(&meta);
        if known == Some(now) {
            return Ok(None);
        }
        if meta.is_dir() {
            *ident = Some(now);
            return plain::directory(&r.path, &self.theme, cancel);
        }
        if !meta.is_file() {
            return remark(Kind::Special, &plain::special(&meta));
        }
        let (file, meta) = Source::open(&r.path)?;
        if !meta.is_file() {
            return remark(Kind::Special, &plain::special(&meta));
        }
        let now = Ident::new(&meta);
        let mut source = Source::File(file);
        let mut head = Vec::new();
        match source.read(0, 32 << 10, &mut head) {
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                return remark(Kind::Special, "no data to read yet");
            }
            r => r?,
        };
        // Files in /proc claim to be empty and change without a trace.
        if meta.len() > 0 || head.is_empty() {
            *ident = Some(now);
        }
        if head.is_empty() {
            return remark(Kind::Empty, "empty file");
        }
        let utf16 = match head[..] {
            [0xff, 0xfe, ..] => Some(Endian::Little),
            [0xfe, 0xff, ..] => Some(Endian::Big),
            _ => None,
        };
        let mut size = meta.len();
        if let Some(endian) = utf16 {
            source = convert(&source, endian)?;
            head.clear();
            source.read(0, 32 << 10, &mut head)?;
            if let Source::Memory(bytes) = &source {
                size = bytes.len() as u64;
            }
        }
        if plain::is_binary(&head) {
            return Ok(Some(plain::binary(&head, size, &self.theme)));
        }
        let start = if head.starts_with(b"\xef\xbb\xbf") { 3 } else { 0 };
        head.drain(..start);
        let lang = lex::detect(&r.path, &head);
        let carry = Carry { state: lang.map_or(State::default(), Lang::start), ..Carry::default() };
        let facts = Arc::new(Facts {
            ident: now,
            size,
            lang,
            utf16,
            total: OnceLock::new(),
            marks: Mutex::new(vec![Mark { line: 0, offset: start as u64, carry: Some(carry) }]),
        });
        let focus = r.line.and_then(|n| n.checked_sub(1));
        let visible = focus.map_or(0..self.rows, |n| n..n.saturating_add(1));
        self.window(&source, &facts, head, visible, focus, cancel)
    }

    /// Loads the window around `visible`, which may lie past the end to mean
    /// the last lines. Should the file have changed since `facts` were
    /// gathered, the first window is loaded again too.
    pub fn scroll(&self, r: &Request, facts: &Arc<Facts>, visible: Range<usize>, cancel: &Cancel) -> Moved {
        let focus = r.line.and_then(|n| n.checked_sub(1));
        let window = |source: &Source, facts: &Arc<Facts>| {
            self.window(source, facts, Vec::new(), visible.clone(), focus, cancel).ok().flatten()
        };
        if let Some(source) = self.reopen(&r.path, facts, true) {
            return Moved { first: None, view: window(&source, facts) };
        }
        let Loaded::New(doc, ident) = self.load(r, None, cancel) else {
            return Moved { first: None, view: None };
        };
        // Lax, or a file that never rests would keep this from finishing.
        let view = doc.facts.as_ref().and_then(|facts| {
            let source = self.reopen(&r.path, facts, false)?;
            window(&source, facts)
        });
        Moved { first: Some((doc, ident)), view }
    }

    /// Finds out how many lines there are. False if that did not work out.
    pub fn count(&self, path: &Path, facts: &Facts, cancel: &Cancel) -> bool {
        let Some(source) = self.reopen(path, facts, true) else { return false };
        matches!(facts.reach(&source, usize::MAX - 1, cancel), Ok(true))
    }

    fn reopen(&self, path: &Path, facts: &Facts, strict: bool) -> Option<Source> {
        let (file, meta) = Source::open(path).ok()?;
        // Sizes of zero belong to /proc, whose files have no fixed version.
        if !meta.is_file() || (strict && meta.len() > 0 && Ident::new(&meta) != facts.ident) {
            return None;
        }
        let source = Source::File(file);
        match facts.utf16 {
            Some(endian) => convert(&source, endian).ok(),
            None => Some(source),
        }
    }

    fn window(
        &self,
        source: &Source,
        facts: &Arc<Facts>,
        head: Vec<u8>,
        mut visible: Range<usize>,
        focus: Option<usize>,
        cancel: &Cancel,
    ) -> io::Result<Option<Doc>> {
        let mut to_end = false;
        if visible.start > 0 {
            if !facts.reach(source, visible.end, cancel)? {
                return Ok(None);
            }
            if let Some(total) = facts.total().filter(|&t| t < visible.end) {
                visible = total.saturating_sub(visible.len())..total;
                to_end = true;
            }
        }
        let mut first = visible.start.saturating_sub(WINDOW / 2);
        if facts.near(visible.start) - facts.near(first) > BUDGET / 4 {
            // Lines so long that the way to the visible ones is too far.
            first = visible.start;
        }
        let enough = visible.end.saturating_add(2 * self.margin());
        // A file that grows may have more lines by now than were counted.
        let last = if to_end { usize::MAX } else { enough.max(first + WINDOW) };

        let (from, sure) = facts.before(first);
        let head = if from.line == 0 { head } else { Vec::new() };
        let mut lines = Lines::new(source, from.offset, head, BUDGET, facts.size, cancel);
        let middle = || Carry { state: facts.lang.map_or(State::default(), Lang::middle), ..Carry::default() };
        let mut carry = from.carry.unwrap_or_else(middle);
        let mut number = from.line;
        // Without certainty, wait for what looks like the start of a
        // definition or paragraph: most likely not inside a long string.
        let mut settled = sure;
        let mut after_blank = false;

        let mut paint = Paint::new(&self.theme);
        let mut ansi = AnsiReader::new();
        let mut builder = Builder::new(self.tabstop, &self.theme);
        let mut out: Vec<Line> = Vec::with_capacity(WINDOW);
        let mut marks = Vec::new();
        let mut next_mark = from.offset + facts.spacing();
        let mut seen = 0;
        let truncated = loop {
            if cancel.is_cancelled() {
                facts.remember(&marks);
                return Ok(None);
            }
            let offset = lines.offset();
            let (at, hidden) = match lines.next()? {
                Next::Line { at, hidden } => (at, hidden),
                Next::End => {
                    let _ = facts.total.set(number);
                    break false;
                }
                Next::Stopped if cancel.is_cancelled() => return Ok(None),
                Next::Stopped => break true,
            };
            // Only now is it certain that a line starts at `offset`.
            if sure && offset >= next_mark {
                marks.push(Mark { line: number, offset, carry: Some(carry) });
                next_mark = offset + facts.spacing();
            }
            if number >= last || (number >= enough && seen > ENOUGH) {
                break true;
            }
            let raw = lines.bytes(&at);
            let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
            seen += raw.len();
            if !settled {
                let top = raw.first().is_some_and(|b| b.is_ascii_alphanumeric());
                settled = (after_blank && top) || number + 32 >= first;
                after_blank = raw.is_empty();
            }
            paint.spans.clear();
            let before = carry;
            let show = number >= first;
            let (text, spans) = match facts.lang {
                Some(lang) => {
                    if settled {
                        lang.line(raw, &mut carry.state, &mut paint);
                    }
                    (raw, &paint.spans[..])
                }
                // Text in no known language may bring its own colours.
                None if carry.style != Style::default() || memchr::memchr2(0x1b, 8, raw).is_some() => {
                    ansi.read(raw, &mut carry.style)
                }
                None => (raw, &[][..]),
            };
            if hidden > 0 {
                // Most lines leave things as they found them, and the rest
                // of this one is unseen.
                carry = before;
            }
            if show {
                let mut line = if text.len() > self.max_line || hidden > 0 {
                    let cut = floor_char(text, self.max_line);
                    let rest = plain::size(hidden + (text.len() - cut) as u64);
                    let more = format!(" \u{2026} {rest} more");
                    let style = self.theme.style(Class::Note);
                    builder.line(&text[..cut], &clip(spans, cut), Some((&more, style)))
                } else {
                    builder.line(text, spans, None)
                };
                if focus == Some(number) {
                    mark(&mut line, self.theme.focus);
                }
                out.push(line);
            }
            number += 1;
        };
        facts.remember(&marks);
        // The budget may have run out within the very last line.
        let truncated = truncated && facts.total() != Some(number);
        let first = first.min(number);
        Ok(Some(Doc {
            focus: focus.filter(|n| (first..number).contains(n)).map(|n| n - first),
            lines: out,
            truncated,
            first,
            kind: Kind::Text,
            facts: Some(facts.clone()),
        }))
    }

    /// How close to the end of a window the view may come before the next
    /// one is fetched.
    pub fn margin(&self) -> usize {
        self.rows.clamp(16, WINDOW / 4)
    }
}

/// The largest offset up to `max` that does not split a character.
fn floor_char(text: &[u8], max: usize) -> usize {
    let mut cut = max.min(text.len());
    while cut > 0 && cut < text.len() && text[cut] & 0xc0 == 0x80 && max - cut < 4 {
        cut -= 1;
    }
    cut
}

/// The part of `spans` before `cut`.
fn clip(spans: &[Span], cut: usize) -> Vec<Span> {
    let cut = cut as u32;
    let kept = spans.iter().take_while(|s| s.start < cut);
    kept.map(|s| Span { end: s.end.min(cut), ..*s }).collect()
}

/// Reads UTF-16 as UTF-8.
fn convert(source: &Source, endian: Endian) -> io::Result<Source> {
    let mut raw = Vec::new();
    while raw.len() < CONVERTED && source.read(raw.len() as u64, 1 << 20, &mut raw)? > 0 {}
    let units = raw[2.min(raw.len())..].chunks_exact(2).map(|b| match endian {
        Endian::Little => u16::from_le_bytes([b[0], b[1]]),
        Endian::Big => u16::from_be_bytes([b[0], b[1]]),
    });
    let text: String = char::decode_utf16(units).map(|c| c.unwrap_or('\u{fffd}')).collect();
    Ok(Source::Memory(text.into_bytes()))
}

const _: () = assert!(LONG as u64 * 4 < LOOK_BACK);
