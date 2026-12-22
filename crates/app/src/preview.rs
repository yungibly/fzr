//! The preview window: what it shows, how far it is scrolled, and the command
//! or the in-process previewer behind it. Drawing follows fzf's terminal.go.
use crate::canvas::Win;
use crate::exec::{Shell, TempFile, kill_group, readable, wait};
use crate::layout::Rect;
use crate::list::scrollbar;
use crate::options::{Options, PreviewCommand, PreviewWindow};
use crate::render::{SPINNER_PACE, spinner};
use crate::source::budget;
use crate::text::{clusters, fit, width};
use crate::theme::{Pair, Palette};
use fzr_core::{Attr, Color, Span, Style};
use fzr_preview::{Doc, Line, PreviewOptions, Previewer, Request, Theme, ansi_lines};
use std::cell::Cell;
use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::ops::Range;
use std::os::fd::AsFd;
use std::os::unix::ffi::OsStrExt;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long a command may run before its output is shown in part.
const PARTIAL: Duration = Duration::from_millis(100);
/// How long nothing happens before the window says so.
const LOADING: Duration = Duration::from_millis(500);
/// How long a command may run before a spinner tells that there is more to come.
const SPINNING: Duration = Duration::from_millis(200);
/// Least time between wakes caused by a command's output.
const PACE: Duration = Duration::from_millis(30);
/// How long a command may go on after another has been asked for, as in fzf.
/// Most end before that, rather than halfway through writing to a cache or
/// with the index of git locked.
const GRACE: Duration = Duration::from_millis(500);
/// Stands below output that takes more memory than there is for it.
const CUT: &str = "[fzr stops here: the output is too long]";
/// Clears the screen; programs that redraw themselves use it.
const CLEAR: &[u8] = b"\x1b[2J";

pub type Wake = Arc<dyn Fn() + Send + Sync>;

/// Output of a command so far.
#[derive(Default)]
struct Output {
    lines: Vec<Line>,
    /// About the memory that `lines` take.
    size: usize,
    done: bool,
    /// How often the output has started over.
    cleared: usize,
}

/// A preview command that has been started.
#[derive(Clone, Default)]
struct Run {
    output: Arc<Mutex<Output>>,
    child: Arc<Mutex<Option<Child>>>,
    stopped: Arc<AtomicBool>,
    ended: Arc<AtomicBool>,
}

impl Run {
    /// The command starts on a thread of its own: that takes longer than
    /// drawing a frame does.
    fn start(shell: &Shell, line: &[u8], env: Vec<(OsString, OsString)>, files: Vec<TempFile>, tabstop: usize, most: usize, wake: Wake) -> Run {
        let run = Run::default();
        let mut command = shell.background(line, env);
        command.stdin(Stdio::null());
        let Run { output, child, stopped, ended } = run.clone();
        let work = move || {
            let mut slot = child.lock().unwrap();
            if stopped.load(Ordering::Relaxed) {
                return;
            }
            // One pipe for both, so that their order is kept.
            let started = std::io::pipe().and_then(|(r, w)| {
                command.stdout(w.try_clone()?).stderr(w);
                let child = command.spawn();
                drop(command);
                Ok((r, child?))
            });
            let mut reader = LineReader { output: &output, tabstop, rest: Vec::new(), style: Style::default() };
            let mut pipe = match started {
                Ok((pipe, new)) => {
                    *slot = Some(new);
                    pipe
                }
                Err(e) => {
                    reader.feed(e.to_string().as_bytes(), true);
                    ended.store(true, Ordering::Relaxed);
                    return wake();
                }
            };
            drop(slot);
            let mut buffer = vec![0; 64 << 10];
            let mut last = Instant::now();
            loop {
                // Tells about the output so far now and then, and as soon as
                // there is a pause in it.
                let left = PACE.saturating_sub(last.elapsed());
                if left.is_zero() || !readable(pipe.as_fd(), left) {
                    last = Instant::now();
                    wake();
                }
                let Ok(n @ 1..) = pipe.read(&mut buffer) else { break };
                if stopped.load(Ordering::Relaxed) {
                    break;
                }
                if reader.feed(&buffer[..n], false) > most {
                    reader.cut();
                    break;
                }
            }
            reader.feed(b"", true);
            // Whatever goes on writing ends by that, as in front of `head`.
            drop(pipe);
            wait(&child);
            ended.store(true, Ordering::Relaxed);
            drop(files);
            wake();
        };
        std::thread::Builder::new().name("preview".into()).spawn(work).expect("cannot start a thread");
        run
    }

    /// Ends the command without waiting for it.
    fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
        if let Some(child) = &*self.child.lock().unwrap() {
            kill_group(child);
        }
    }
}

struct LineReader<'a> {
    output: &'a Mutex<Output>,
    tabstop: usize,
    /// The start of a line whose end has not been read.
    rest: Vec<u8>,
    style: Style,
}

impl LineReader<'_> {
    /// Returns about how much memory the output takes by now.
    fn feed(&mut self, data: &[u8], end: bool) -> usize {
        self.rest.extend_from_slice(data);
        let complete = match memchr::memrchr(b'\n', data) {
            _ if end => self.rest.len(),
            Some(at) => self.rest.len() - data.len() + at + 1,
            // It needs more than itself while it grows and is taken apart.
            None => return self.output.lock().unwrap().size + 4 * self.rest.len(),
        };
        let mut text = &self.rest[..complete];
        let mut clears = 0;
        while let Some(at) = memchr::memmem::find(text, CLEAR) {
            text = &text[at + CLEAR.len()..];
            clears += 1;
        }
        let lines = ansi_lines(text, self.tabstop, &Theme::plain(), &mut self.style);
        let mut output = self.output.lock().unwrap();
        if clears > 0 {
            output.lines.clear();
            output.size = 0;
            output.cleared += clears;
        }
        // The list has room for up to twice as many lines, and each piece of
        // memory comes with some more.
        let size = |l: &Line| 2 * size_of::<Line>() + 32 + l.text.capacity() + l.spans.capacity() * size_of::<Span>();
        output.size += lines.iter().map(size).sum::<usize>();
        output.lines.extend(lines);
        output.done = end;
        self.rest.drain(..complete);
        output.size + 4 * self.rest.len()
    }

    /// Puts a remark after the start of the line under way.
    fn cut(&mut self) {
        self.rest.truncate(1 << 20);
        self.rest.extend_from_slice(if self.rest.is_empty() { b"\x1b[m" } else { b"\x1b[m\n" });
        self.rest.extend_from_slice(CUT.as_bytes());
    }
}

enum Body {
    Empty,
    /// The command and when it was started.
    Command(Run, Instant),
    File(Request, Arc<Doc>),
}

enum Next {
    /// Starts a command as soon as the one before it has ended.
    Start(Box<dyn FnOnce() -> Run>),
    Command(Run),
    File(Request),
}

struct Pending {
    since: Instant,
    /// Where to scroll to, if something asks for a place.
    offset: Option<usize>,
    next: Next,
}

pub struct Preview {
    pub command: PreviewCommand,
    /// There is a command, or an action that could bring one.
    pub possible: bool,
    /// As changed by `toggle-preview` and the like.
    pub window: PreviewWindow,
    pub initial: PreviewWindow,
    /// `preview(…)` shows its output even in a hidden window.
    pub forced: bool,
    tabstop: usize,
    unicode: bool,
    colored: bool,
    previewer: Option<Previewer>,
    body: Body,
    /// The command that was started last, and since when it is no longer wanted.
    running: Option<(Run, Option<Instant>)>,
    grace: Duration,
    /// Memory for the output of a command.
    most: usize,
    /// Replaces `body` once there is something to see.
    pending: Option<Pending>,
    /// Number of the line at the top, below the header lines.
    pub offset: usize,
    /// Stay at the end of the output. `None` if that was not asked for.
    follow: Option<bool>,
    cleared: usize,
    /// There is more than the window shows.
    scrollable: Cell<bool>,
}

impl Drop for Preview {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Preview {
    pub fn new(o: &Options) -> Preview {
        Preview {
            command: o.preview.clone(),
            possible: o.may_preview(),
            window: o.preview_window.clone(),
            initial: o.preview_window.clone(),
            forced: false,
            tabstop: o.tabstop,
            unicode: o.unicode,
            colored: o.base_theme.as_ref().is_none_or(|t| t.colored),
            previewer: None,
            body: Body::Empty,
            running: None,
            grace: GRACE,
            most: budget(),
            pending: None,
            offset: 0,
            follow: None,
            cleared: 0,
            scrollable: Cell::new(false),
        }
    }

    /// Runs a command and shows its output when there is some.
    pub fn run(&mut self, shell: &Shell, line: &[u8], env: Vec<(OsString, OsString)>, files: Vec<TempFile>, offset: usize, wake: Wake) {
        self.cancel();
        let (shell, line, tabstop, most) = (shell.clone(), line.to_vec(), self.tabstop, self.most);
        let start = Box::new(move || Run::start(&shell, &line, env, files, tabstop, most, wake));
        self.pending = Some(Pending { since: Instant::now(), offset: Some(offset), next: Next::Start(start) });
        self.start_next();
    }

    /// Starts a command that had to wait, if it no longer has to.
    pub fn start_next(&mut self) {
        if let Some((run, Some(since))) = &self.running
            && (run.ended.load(Ordering::Relaxed) || since.elapsed() >= self.grace)
        {
            run.stop();
            self.running = None;
        }
        if self.running.is_none() {
            self.pending = self.pending.take().map(|p| match p.next {
                Next::Start(start) => {
                    let run = start();
                    self.running = Some((run.clone(), None));
                    Pending { next: Next::Command(run), ..p }
                }
                _ => p,
            });
        }
    }

    /// Shows a file through the in-process previewer.
    pub fn show(&mut self, request: Request, neighbours: &[Request], offset: Option<usize>, rows: usize, wake: Wake) {
        self.cancel();
        let previewer = self.previewer.get_or_insert_with(|| {
            let options = PreviewOptions {
                theme: if self.colored { Theme::ansi() } else { Theme::plain() },
                tabstop: self.tabstop,
                rows: rows.max(1),
                ..PreviewOptions::default()
            };
            Previewer::new(options, Box::new(move || wake()))
        });
        previewer.want(&request, neighbours);
        if !matches!(&self.body, Body::File(r, _) if *r == request) {
            self.pending = Some(Pending { since: Instant::now(), offset, next: Next::File(request) });
        }
    }

    /// Stops what is running, but keeps what is shown.
    pub fn cancel(&mut self) {
        self.pending = None;
        let shown = match (&self.running, &self.body) {
            (Some((run, _)), Body::Command(shown, _)) => Arc::ptr_eq(&run.output, &shown.output),
            _ => false,
        };
        if shown {
            self.stop();
        } else if let Some((_, since)) = &mut self.running {
            since.get_or_insert_with(Instant::now);
        }
    }

    /// As [`Preview::cancel`], but waits for nothing.
    pub fn stop(&mut self) {
        self.pending = None;
        if let Some((run, _)) = self.running.take() {
            run.stop();
        }
    }
    pub fn clear(&mut self) {
        self.cancel();
        self.body = Body::Empty;
        self.offset = 0;
    }

    /// Takes over what has become ready since the last call.
    pub fn poll(&mut self, window: &PreviewWindow, area: Rect, sign: &str) {
        let ready = self.pending.as_ref().is_some_and(|p| match &p.next {
            Next::Start(_) => false,
            Next::Command(run) => {
                let output = run.output.lock().unwrap();
                let enough = !output.lines.is_empty() && output.lines.len() >= p.offset.unwrap_or(0);
                output.done || enough && p.since.elapsed() >= PARTIAL
            }
            Next::File(request) => self.previewer.as_ref().is_some_and(|v| v.get(request).is_some()),
        });
        let height = area.h.max(0) as usize;
        if ready {
            let Pending { since, offset, next } = self.pending.take().expect("something is ready");
            self.cleared = 0;
            self.follow = window.follow.then_some(true);
            self.offset = offset.unwrap_or(0);
            match next {
                Next::Start(_) => unreachable!("it has no output"),
                Next::Command(run) => self.body = Body::Command(run, since),
                Next::File(request) => {
                    let doc = self.previewer.as_ref().and_then(|v| v.get(&request)).unwrap_or_default();
                    if let (None, Some(focus)) = (offset, doc.focus) {
                        self.offset = (doc.first + focus).saturating_sub(height / 2);
                    }
                    self.body = Body::File(request, doc);
                }
            }
        }
        match &mut self.body {
            Body::Empty => {}
            Body::Command(run, _) => {
                let cleared = run.output.lock().unwrap().cleared;
                if cleared != self.cleared {
                    self.cleared = cleared;
                    self.offset = 0;
                }
            }
            Body::File(request, doc) => {
                if let Some(v) = &self.previewer {
                    v.scroll(request, self.offset..self.offset + height);
                    if let Some(new) = v.get(request) {
                        *doc = new;
                    }
                }
            }
        }
        let total = self.total();
        if self.follow == Some(true) && total > 0 {
            self.offset = self.end(window, area, sign);
        }
        self.offset = self.offset.max(window.header_lines).min(total.saturating_sub(1).max(window.header_lines));
    }

    /// When to look again even if nobody calls.
    pub fn deadline(&self) -> Option<Instant> {
        let now = Instant::now();
        let last = self.running.as_ref().and_then(|(_, since)| *since).map(|t| t + self.grace);
        let next = match &self.pending {
            Some(p) => [PARTIAL, LOADING].into_iter().map(|d| p.since + d).find(|t| *t > now),
            None => self.streaming_since().map(|since| match now - since {
                past if past < SPINNING => since + SPINNING,
                past => now + SPINNER_PACE - Duration::from_millis(past.as_millis() as u64 % SPINNER_PACE.as_millis() as u64),
            }),
        };
        last.into_iter().chain(next).min()
    }

    /// Since when the command runs whose output so far is shown.
    fn streaming_since(&self) -> Option<Instant> {
        match &self.body {
            Body::Command(run, since) if self.pending.is_none() && !run.output.lock().unwrap().done => Some(*since),
            _ => None,
        }
    }

    /// Number of lines, as far as known.
    pub fn total(&self) -> usize {
        match &self.body {
            Body::Empty => 0,
            Body::Command(run, _) => run.output.lock().unwrap().lines.len(),
            Body::File(_, doc) => doc.total().unwrap_or(doc.end()),
        }
    }

    fn with_line<R>(&self, n: usize, f: impl FnOnce(&Line) -> R) -> Option<R> {
        match &self.body {
            Body::Empty => None,
            Body::Command(run, _) => run.output.lock().unwrap().lines.get(n).map(f),
            Body::File(_, doc) => doc.line(n).map(f),
        }
    }

    /// The offset that shows the last line at the bottom.
    fn end(&self, w: &PreviewWindow, area: Rect, sign: &str) -> usize {
        let total = self.total();
        let height = (area.h - w.header_lines as i32).max(0) as usize;
        if height == 0 || total <= w.header_lines {
            return w.header_lines;
        }
        if !w.wrap {
            return self.offset.max(total.saturating_sub(height)).max(w.header_lines);
        }
        let mut rows = 0;
        for n in (w.header_lines..total).rev() {
            rows += self.with_line(n, |l| wrap(&l.text, area.w, sign, w.wrap_word).len()).unwrap_or(1);
            if rows > height {
                return (n + 1).min(total - 1);
            }
        }
        w.header_lines
    }

    /// Scrolls to a line. Returns whether that changed anything.
    pub fn scroll_to(&mut self, to: i64, w: &PreviewWindow, area: Rect, sign: &str) -> bool {
        if !self.scrollable.get() {
            return false;
        }
        let (first, total) = (w.header_lines as i64, self.total() as i64);
        let mut to = to;
        if w.cycle && total > first {
            to = (to - first).rem_euclid(total - first) + first;
        }
        let to = to.min(total - 1).max(first);
        let changed = to != self.offset as i64;
        self.offset = to as usize;
        if changed && self.follow.is_some() {
            self.follow = Some(self.offset >= self.end(w, area, sign));
        }
        changed
    }
    pub fn follow(&mut self, on: bool) {
        self.follow = on.then_some(true);
    }

    /// Length and start of the scrollbar below the header lines.
    pub fn scrollbar(&self, w: &PreviewWindow, height: i32) -> (usize, usize) {
        let header = w.header_lines;
        let rows = (height.max(0) as usize).saturating_sub(header);
        let mut total = self.total();
        if header > 0 && header < total.min(height.max(0) as usize) {
            total -= header;
        }
        let offset = self.offset.saturating_sub(header).min(total.saturating_sub(rows));
        scrollbar(1, total, rows, offset)
    }

    pub fn draw(&self, win: &mut Win, w: &PreviewWindow, p: &Palette, sign: &str, now: Instant) {
        let height = win.rect.h;
        let waiting = self.pending.as_ref().map(|p| now - p.since);
        let delayed = waiting.is_some_and(|t| t >= LOADING);
        let total = self.total();
        let mut full = false;
        if !delayed || total > 0 {
            let mut y = 0;
            let header = if w.header_lines < total.min(height.max(0) as usize) { w.header_lines } else { 0 };
            // Without room for the header lines, nothing sets them apart.
            let first = self.offset.saturating_sub(w.header_lines - header);
            for n in (0..header).chain(first..total) {
                if y >= height {
                    full = true;
                    break;
                }
                let drawn = self.with_line(n, |l| draw_line(win, y, l, w, p, sign));
                y += drawn.unwrap_or(1);
            }
            // As fzf, which has nowhere to go after the last row.
            full |= y >= height;
        }
        self.scrollable.set(full || self.offset > w.header_lines || total as i64 > height as i64);
        self.draw_status(win, w, p, total, waiting, now);
    }

    fn draw_status(&self, win: &mut Win, w: &PreviewWindow, p: &Palette, total: usize, waiting: Option<Duration>, now: Instant) {
        let columns = win.rect.w;
        let info = p.info.with_attr(Attr::REVERSE.0).style();
        if waiting.is_some_and(|t| t >= LOADING) {
            let message = "Loading ..";
            let x = (columns - message.len() as i32).max(0);
            win.put(x, 0, message, info);
            return;
        }
        let past = self.streaming_since().map(|t| now.saturating_duration_since(t)).filter(|t| *t >= SPINNING);
        let picture = past.map(|t| spinner(self.unicode, t));
        if !self.scrollable.get() || !w.info {
            if let Some(picture) = picture {
                win.put(columns - 1, 0, picture, p.preview_spinner.style());
            }
            return;
        }
        let text = format!("{}/{total}", self.offset + 1);
        let room = columns - if picture.is_some() { 2 } else { 0 };
        let (n, columns_used) = fit(&text, room.max(0) as usize);
        let mut x = room - columns_used as i32;
        if let Some(picture) = picture {
            x = win.put(x, 0, picture, p.preview_spinner.style());
            x = win.put(x, 0, " ", p.preview_spinner.style());
        }
        win.put(x, 0, &text[..n], info);
    }
}

/// The file an item stands for, and the line in it. Results of `--grep` read
/// `path:line:column:text`. Of others, such an item is taken for a file name
/// first.
pub fn locate(item: &[u8], grep: bool) -> Request {
    let path = |b: &[u8]| std::path::PathBuf::from(OsStr::from_bytes(b));
    let whole = || Request { path: path(item), line: None };
    let digits = |s: &[u8]| s.iter().take_while(|b| b.is_ascii_digit()).count();
    let found = memchr::memchr_iter(b':', item).filter(|&at| at > 0).find_map(|at| {
        let rest = &item[at + 1..];
        let n = digits(rest);
        let line = std::str::from_utf8(&rest[..n]).ok()?.parse().ok()?;
        let after = &rest[n..];
        let column = after.first() == Some(&b':') && digits(&after[1..]) > 0;
        (column || !grep && (after.is_empty() || after[0] == b':')).then_some((at, line))
    });
    match found {
        Some((at, line)) if grep || !path(item).exists() => Request { path: path(&item[..at]), line: Some(line) },
        _ => whole(),
    }
}

/// The first line to show for the `+SCROLL` part of `--preview-window` with
/// its placeholders filled in: numbers to add up, and `/n` for the n-th part
/// of the height.
pub fn scroll_offset(spec: &[u8], height: usize) -> usize {
    let is_part = |b: &u8| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'/');
    let spec: Vec<u8> = spec.iter().copied().filter(is_part).collect();
    let mut rest = &spec[..];
    let mut base = -1;
    while !rest.is_empty() {
        let digits = |s: &[u8]| s.iter().take_while(|b| b.is_ascii_digit()).count();
        let (sign, fraction) = match rest {
            [b'-', b'/', ..] => (2, true),
            [b'/', ..] => (1, true),
            [b'+' | b'-', ..] => (1, false),
            _ => {
                rest = &rest[1..];
                continue;
            }
        };
        let n = digits(&rest[sign..]);
        let number: i64 = std::str::from_utf8(&rest[sign..sign + n]).unwrap_or("").parse().unwrap_or(0);
        if fraction && number > 0 {
            base -= height as i64 / number;
            break;
        } else if !fraction && n > 0 {
            base += if rest[0] == b'-' { -number } else { number };
        }
        rest = &rest[sign + n..];
    }
    base.max(0) as usize
}

/// Splits a line into rows. In rows after the first, `sign` takes some space.
/// Splitting between words drops the blank, as fzf does.
fn wrap(text: &str, columns: i32, sign: &str, words: bool) -> Vec<Range<usize>> {
    let columns = columns.max(1) as usize;
    if text.len() <= columns {
        return std::iter::once(0..text.len()).collect();
    }
    let rest = columns.saturating_sub(width(sign)).max(1);
    let mut rows = Vec::new();
    let (mut start, mut used, mut room) = (0, 0, columns);
    // The last blank in this row: its offset, and the width up to its end.
    let mut blank: Option<(usize, usize)> = None;
    for c in clusters(text) {
        if used + c.width > room && c.start > start {
            if words && c.text == " " {
                // It takes the place of the line break.
                rows.push(start..c.start);
                (start, used, room, blank) = (c.start + 1, 0, rest, None);
                continue;
            }
            match blank.take().filter(|_| words) {
                Some((at, before)) => {
                    rows.push(start..at);
                    start = at + 1;
                    used -= before;
                }
                None => {
                    rows.push(start..c.start);
                    start = c.start;
                    used = 0;
                }
            }
            room = rest;
        }
        used += c.width;
        if c.text == " " {
            blank = Some((c.start, used));
        }
    }
    rows.push(start.min(text.len())..text.len());
    rows
}

/// Draws a line and returns the number of rows it took.
fn draw_line(win: &mut Win, y: i32, line: &Line, w: &PreviewWindow, p: &Palette, sign: &str) -> i32 {
    let columns = win.rect.w;
    let rows = if w.wrap { wrap(&line.text, columns, sign, w.wrap_word) } else { std::iter::once(0..line.text.len()).collect() };
    let base = p.preview;
    let plain = Pair { attr: 0, ..base }.style();
    let styled = |s: Style| {
        if !p.colored {
            return Style { attr: s.attr, ..plain };
        }
        let or = |c, default| if c == Color::Default { default } else { c };
        Style { fg: or(s.fg, plain.fg), bg: or(s.bg, plain.bg), attr: s.attr }
    };
    let count = rows.len() as i32;
    for (i, row) in rows.into_iter().enumerate() {
        let y = y + i as i32;
        if y >= win.rect.h {
            break;
        }
        let mut x = 0;
        if i > 0 {
            x = win.put(0, y, sign, Style { attr: Attr::DIM, ..plain });
        }
        let mut at = row.start;
        let mut fill = None;
        for span in &line.spans {
            let (start, end) = (span.start as usize, span.end as usize);
            if start == end {
                if span.style.attr.has(Attr::FULL_BG) && row.end == line.text.len() {
                    fill = Some(span.style.bg);
                }
                continue;
            }
            if end <= at || start >= row.end {
                continue;
            }
            let (start, end) = (start.max(at), end.min(row.end));
            x = win.put(x, y, &line.text[at..start], plain);
            x = win.put(x, y, &line.text[start..end], styled(span.style));
            at = end;
        }
        x = win.put(x, y, &line.text[at..row.end], plain);
        if let Some(bg) = fill.filter(|_| p.colored) {
            win.fill(x, y, columns - x, 1, Style { bg, ..Style::default() });
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::Canvas;
    use crate::canvas::tests::Page;
    use crate::theme::{Sections, palette};

    fn pieces(text: &str, columns: i32, words: bool) -> Vec<&str> {
        wrap(text, columns, "> ", words).into_iter().map(|r| &text[r]).collect()
    }

    #[test]
    fn wrapping() {
        assert_eq!(pieces("abcdefghij", 5, false), ["abcde", "fgh", "ij"]);
        assert_eq!(pieces("ab cd ef", 5, true), ["ab cd", "ef"]);
        assert_eq!(pieces("abcde fgh", 5, true), ["abcde", "fgh"]);
        assert_eq!(pieces("ab cdefghijk", 5, true), ["ab", "cde", "fgh", "ijk"]);
        assert_eq!(pieces("日本語", 5, false), ["日本", "語"]);
        assert_eq!(pieces("", 5, true), [""]);
        assert_eq!(pieces("abc", 0, true).len(), 3);
    }

    #[test]
    fn places_to_look_at() {
        let at = |s: &str, grep| {
            let r = locate(s.as_bytes(), grep);
            (r.path.to_str().unwrap().to_owned(), r.line)
        };
        assert_eq!(at("src/a.rs:12:3:let x: 4:5:", true), ("src/a.rs".into(), Some(12)));
        assert_eq!(at("C:odd:7:1:x", true), ("C:odd".into(), Some(7)));
        assert_eq!(at("src/a.rs", false), ("src/a.rs".into(), None));
        assert_eq!(at("src/a.rs:12", false), ("src/a.rs".into(), Some(12)));
        assert_eq!(at("src/a.rs:12: text", false), ("src/a.rs".into(), Some(12)));
        assert_eq!(at("12:30 lunch", false), ("12:30 lunch".into(), None));
    }

    #[test]
    fn scroll_expressions() {
        let f = |s: &str| scroll_offset(s.as_bytes(), 20);
        assert_eq!([f(""), f("+1"), f("+'100'"), f("+100-5"), f("+'100'-/2"), f("+100/2"), f("+3-5")], [0, 0, 99, 94, 89, 89, 0]);
        assert_eq!([f("+''-5"), f("5"), f("+9 5")], [0, 0, 94]);
    }

    fn colors() -> Palette {
        let t = crate::theme::Theme::dark256();
        palette(&t, &t, true, false, Sections::default())
    }

    fn show(p: &Preview, w: &PreviewWindow, columns: u16, rows: u16) -> Vec<String> {
        let mut page = Page::new(columns, rows);
        let rect = Rect { x: 0, y: 0, w: columns as i32, h: rows as i32 };
        page.fill(0, 0, columns, rows, Style::default());
        p.draw(&mut Win { canvas: &mut page, rect }, w, &colors(), "> ", Instant::now());
        page.rows()
    }

    fn settle(p: &mut Preview, w: &PreviewWindow, area: Rect, done: impl Fn(&Preview) -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !done(p) {
            assert!(Instant::now() < end, "timed out");
            std::thread::sleep(Duration::from_millis(5));
            p.start_next();
            p.poll(w, area, "> ");
        }
    }

    #[test]
    fn output_of_a_command() {
        let o = crate::options::tests::opts(&["--preview=x", "--preview-window=~1,wrap"]);
        let mut p = Preview::new(&o);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 12, h: 4 };
        let env: Vec<_> = std::env::vars_os().collect();
        let sh = Shell::new("sh -c");
        p.run(&sh, b"echo head; seq 10 13; echo aaaaaaaaaaaabbbb >&2", env, Vec::new(), 1, Arc::new(|| {}));
        // Until it has ended, as there is a spinner if that takes long.
        settle(&mut p, &w, area, |p| p.total() == 6 && p.streaming_since().is_none());
        assert_eq!(show(&p, &w, 12, 4), ["head     2/6", "10", "11", "12"]);
        p.scroll_to(p.offset as i64 + 3, &w, area, "> ");
        assert_eq!(show(&p, &w, 12, 4), ["head     5/6", "13", "aaaaaaaaaaaa", "> bbbb"]);
        p.scroll_to(-100, &w, area, "> ");
        assert_eq!(p.offset, 1, "header lines stay");
    }

    #[test]
    fn following_the_end_and_starting_over() {
        let o = crate::options::tests::opts(&["--preview=x", "--preview-window=follow"]);
        let mut p = Preview::new(&o);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 10, h: 3 };
        let env: Vec<_> = std::env::vars_os().collect();
        let line = b"seq 20; sleep 0.4; printf '\\033[2Jnew\\n'";
        p.run(&Shell::new("sh -c"), line, env, Vec::new(), 0, Arc::new(|| {}));
        settle(&mut p, &w, area, |p| p.total() == 20);
        let rows = show(&p, &w, 10, 3);
        // There is a spinner between them if that took long.
        assert!(rows[0].starts_with("18 ") && rows[0].ends_with(" 18/20"), "{rows:?}");
        assert_eq!(rows[1..], ["19", "20"]);
        settle(&mut p, &w, area, |p| p.total() == 1 && p.streaming_since().is_none());
        assert_eq!(show(&p, &w, 10, 3), ["new", "", ""]);
    }

    #[test]
    fn a_spinner_shows_that_there_is_more_to_come() {
        let o = crate::options::tests::opts(&["--preview=x", "--no-unicode"]);
        let mut p = Preview::new(&o);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 10, h: 3 };
        let env: Vec<_> = std::env::vars_os().collect();
        p.run(&Shell::new("sh -c"), b"seq 9; sleep 1", env, Vec::new(), 0, Arc::new(|| {}));
        settle(&mut p, &w, area, |p| p.total() == 9 && p.streaming_since().is_some_and(|t| t.elapsed() > SPINNING));
        let status = show(&p, &w, 10, 3)[0].clone();
        assert!(status.ends_with(" 1/9") && status.contains(['-', '\\', '|', '/']), "{status}");
        assert!(p.deadline().is_some_and(|t| t <= Instant::now() + SPINNER_PACE));
        settle(&mut p, &w, area, |p| p.streaming_since().is_none());
        assert_eq!(show(&p, &w, 10, 3)[0], "1      1/9");
        assert_eq!(p.deadline(), None);
    }

    #[test]
    fn scrolling_away_from_the_end_of_a_wrapped_line() {
        let o = crate::options::tests::opts(&["--preview=x", "--preview-window=follow,wrap"]);
        let mut p = Preview::new(&o);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 10, h: 3 };
        let env: Vec<_> = std::env::vars_os().collect();
        p.run(&Shell::new("sh -c"), b"seq 2; seq 50 | tr -d '\\n'", env, Vec::new(), 0, Arc::new(|| {}));
        settle(&mut p, &w, area, |p| p.total() == 3 && p.pending.is_none());
        assert!(show(&p, &w, 10, 3)[0].ends_with("3/3"));
        for to in [1, 0, 1, 2] {
            p.scroll_to(to, &w, area, "> ");
            p.poll(&w, area, "> ");
            assert_eq!((p.offset, p.follow), (to as usize, Some(to == 2)));
        }
    }

    /// Whatever it writes to is complete then, and written to in order.
    #[test]
    fn a_short_command_may_finish_before_the_next_one_starts() {
        let o = crate::options::tests::opts(&["--preview=x"]);
        let mut p = Preview::new(&o);
        p.grace = Duration::from_secs(60);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 10, h: 3 };
        let env: Vec<_> = std::env::vars_os().collect();
        let file = TempFile::with(b"").unwrap();
        let path = std::path::PathBuf::from(OsStr::from_bytes(file.path()));
        let sh = Shell::new("sh -c");
        for n in 1..=3 {
            let line = format!("echo {n} >> {0}; echo end >> {0}; cat {0}", path.display());
            p.run(&sh, line.as_bytes(), env.clone(), Vec::new(), 0, Arc::new(|| {}));
        }
        settle(&mut p, &w, area, |p| p.pending.is_none());
        // The second one was no longer wanted when it could have started.
        let written = std::fs::read_to_string(&path).unwrap();
        assert_eq!(written, "1\nend\n3\nend\n");
    }

    #[test]
    fn endless_output_does_not_fill_the_memory() {
        let o = crate::options::tests::opts(&["--preview=x"]);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 60, h: 3 };
        for (line, last) in [("yes", "y"), ("yes | tr -d '\\n'", "yyyyy"), ("printf '\\033[31m'; yes", "y")] {
            let mut p = Preview::new(&o);
            p.most = 1 << 20;
            let env: Vec<_> = std::env::vars_os().collect();
            p.run(&Shell::new("sh -c"), line.as_bytes(), env, Vec::new(), 0, Arc::new(|| {}));
            // The command has ended as well.
            let ended = |p: &Preview| p.running.as_ref().is_none_or(|(run, _)| run.ended.load(Ordering::Relaxed));
            settle(&mut p, &w, area, |p| p.pending.is_none() && p.streaming_since().is_none() && ended(p));
            let Body::Command(run, _) = &p.body else { panic!("a command was run") };
            let output = run.output.lock().unwrap();
            let [.., before, remark] = &output.lines[..] else { panic!("too short") };
            assert!(before.text.starts_with(last), "{line}");
            assert_eq!((&remark.text[..], remark.spans.len()), (CUT, 0), "{line}");
            // One read of the shortest lines can go beyond it by 4 MB.
            assert!(output.size < 6 << 20, "{line}: {}", output.size);
        }
    }

    #[test]
    fn a_newer_command_replaces_a_running_one() {
        let o = crate::options::tests::opts(&["--preview=x"]);
        let mut p = Preview::new(&o);
        let w = o.preview_window.clone();
        let area = Rect { x: 0, y: 0, w: 10, h: 3 };
        let env: Vec<_> = std::env::vars_os().collect();
        let sh = Shell::new("sh -c");
        p.run(&sh, b"sleep 30", env.clone(), Vec::new(), 0, Arc::new(|| {}));
        p.run(&sh, b"echo ok", env, Vec::new(), 0, Arc::new(|| {}));
        settle(&mut p, &w, area, |p| p.total() == 1 && p.streaming_since().is_none());
        assert_eq!(show(&p, &w, 10, 3)[0], "ok");
    }
}
