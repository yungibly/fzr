//! The terminal: its modes, the drawing area, and the event loop's source of
//! events. The behaviour of the --height area is that of fzf's light.go.
use crate::color::Colors;
use crate::guard::{self, Changes};
use crate::input::{Decoder, Event, Item};
use crate::screen::{Frame, Screen, csi};
use crate::tty;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, PipeReader, PipeWriter, Read, Write};
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// How long to wait for the answer to a query. Every terminal answers the one
/// for the cursor position, so this only matters where there is none.
const ANSWER_TIMEOUT: Duration = Duration::from_millis(500);
const ESCAPE_DELAY: u64 = 100;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Height {
    /// The whole terminal, on the alternate screen.
    #[default]
    Full,
    Lines(u16),
    /// Of the terminal's height, but at least `min_height` rows.
    Percent(u8),
    /// The terminal's height less this many rows, but at least `min_height`.
    AllBut(u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TermOptions {
    pub height: Height,
    /// `~`: use fewer rows if the content needs fewer. See
    /// [`Terminal::set_content_height`].
    pub adaptive: bool,
    pub min_height: u16,
    pub mouse: bool,
    pub clear_on_exit: bool,
}

impl Default for TermOptions {
    fn default() -> Self {
        TermOptions { height: Height::Full, adaptive: false, min_height: 0, mouse: true, clear_on_exit: true }
    }
}

impl TermOptions {
    fn is_full(&self) -> bool {
        !self.adaptive && matches!(self.height, Height::Full | Height::Percent(100..))
    }

    /// Rows of an area in a terminal of this height.
    fn rows(&self, terminal: u16, content: Option<u16>) -> u16 {
        let rows = match self.height {
            Height::Full => terminal,
            Height::Lines(n) => n,
            Height::Percent(p) => ((terminal as u32 * p as u32 / 100) as u16).max(self.min_height),
            Height::AllBut(n) => terminal.saturating_sub(n).max(self.min_height),
        };
        let content = content.filter(|_| self.adaptive).unwrap_or(u16::MAX);
        rows.min(content).min(terminal).max(1)
    }
}

/// Makes [`Terminal::events`] return, from any thread.
#[derive(Clone)]
pub struct Waker(Arc<Pipe>);

struct Pipe {
    // Kept here so that a wake after the terminal is closed is harmless.
    reader: PipeReader,
    writer: PipeWriter,
    awake: AtomicBool,
}

impl Waker {
    /// Costs almost nothing if there is a wake that was not handled yet.
    pub fn wake(&self) {
        if !self.0.awake.swap(true, Ordering::AcqRel) {
            // A full pipe wakes the reader just as well.
            _ = (&self.0.writer).write(&[0]);
        }
    }
}

/// Why the terminal was asked for the cursor position.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Query {
    /// Where the area can start.
    Start,
    /// To see that all other answers have come, and whether the terminal
    /// printed the query it did not understand.
    End,
    /// Where the area is now.
    Top,
}

/// What must happen before the next frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Setup {
    Done,
    /// Make room for the area from the cursor on.
    Enter,
    /// The area may have moved, or been drawn over.
    Clear,
}

/// The controlling terminal, in raw mode. Dropping it restores the terminal,
/// and so do panics, `std::process::exit` and signals that end the process.
pub struct Terminal {
    input: File,
    output: File,
    pipe: Waker,
    original: libc::termios,
    opts: TermOptions,
    /// On the alternate screen from start to end.
    full: bool,
    zoomed: bool,
    suspended: bool,
    /// Whether the mouse is on while we have the terminal.
    mouse: bool,
    /// Columns and rows of the whole terminal.
    size: (u16, u16),
    content: Option<u16>,
    setup: Setup,
    screen: Screen,
    /// First row of the area on the terminal, if known.
    top: Option<u16>,
    decoder: Decoder,
    queue: Vec<Event>,
    queries: VecDeque<Query>,
    asked: Instant,
    /// Row and column of the cursor when the area had not been made yet.
    start: Option<(u16, u16)>,
    paste_was_set: bool,
    out: Vec<u8>,
    body: Vec<u8>,
}

impl Terminal {
    /// Takes over the terminal. Nothing is drawn until the first `draw`.
    pub fn open(opts: TermOptions) -> io::Result<Self> {
        let input = tty::open_nonblocking()?;
        let output = tty::open_tty(true)?;
        let original = tty::mode(&input)?;
        let (reader, writer) = io::pipe()?;
        tty::set_nonblocking(reader.as_raw_fd())?;
        tty::set_nonblocking(writer.as_raw_fd())?;
        guard::install(writer.as_raw_fd())?;
        let delay = std::env::var("ESCDELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(ESCAPE_DELAY);
        // From here on, dropping it undoes everything.
        let mut term = Terminal {
            input,
            output,
            pipe: Waker(Arc::new(Pipe { reader, writer, awake: AtomicBool::new(false) })),
            original,
            opts,
            full: opts.is_full(),
            zoomed: false,
            suspended: false,
            mouse: false,
            size: (0, 0),
            content: None,
            setup: Setup::Clear,
            screen: Screen::new(Colors::detect()),
            top: None,
            decoder: Decoder::new(opts.mouse, Duration::from_millis(delay)),
            queue: Vec::new(),
            queries: VecDeque::new(),
            asked: Instant::now(),
            start: None,
            paste_was_set: false,
            out: Vec::with_capacity(16 << 10),
            body: Vec::with_capacity(16 << 10),
        };
        term.begin()?;
        Ok(term)
    }

    /// Columns and rows of the drawing area.
    pub fn size(&self) -> (u16, u16) {
        (self.size.0, self.rows())
    }

    /// Columns and rows of the whole terminal.
    pub fn terminal_size(&self) -> (u16, u16) {
        self.size
    }

    pub fn waker(&self) -> Waker {
        self.pipe.clone()
    }

    pub fn colors(&self) -> Colors {
        self.screen.colors
    }

    /// Overrides what was detected, for instance to use colours in spite of
    /// `NO_COLOR` because an option asks for them.
    pub fn set_colors(&mut self, colors: Colors) {
        self.screen.colors = colors;
    }

    /// How many rows the content needs, borders and prompt included. With
    /// `adaptive`, the area gets no more than that. It grows and shrinks in
    /// place, scrolling the terminal if it has to.
    pub fn set_content_height(&mut self, rows: u16) {
        self.content = Some(rows);
    }

    /// Sets the terminal up from scratch, with the cursor wherever it is.
    fn begin(&mut self) -> io::Result<()> {
        // Stops here if in the background, so first of all.
        tty::set_mode(&self.input, &tty::raw(&self.original))?;
        let before = guard::changes();
        let mut changes = Changes { paste: true, stay: self.full && !self.opts.clear_on_exit, ..before };
        guard::arm(self.output.as_raw_fd(), &self.original);
        self.read_size();

        self.out.clear();
        if self.full {
            // GNU screen does not restore the main screen after entering the
            // alternate one twice.
            if !changes.alternate {
                self.out.extend_from_slice(b"\x1b[?1049h");
                changes.alternate = true;
            }
            self.setup = Setup::Clear;
        } else {
            self.ask(Query::Start);
            self.setup = Setup::Enter;
        }
        changes.area = None;
        changes.step_up = None;
        // Terminal.app would print the p of this query. After a stop that was
        // not our doing, the answer would be about our own setting.
        if !before.paste && std::env::var_os("TERM_PROGRAM").is_none_or(|p| p != "Apple_Terminal") {
            self.out.extend_from_slice(b"\x1b[?2004$p");
            self.ask(Query::End);
        }
        self.out.extend_from_slice(b"\x1b[?2004h");
        // Without a cursor position, clicks in the area mean nothing, so the
        // mouse has to wait for it.
        self.mouse = self.opts.mouse && self.full;
        changes.mouse = self.mouse;
        if self.mouse {
            self.out.extend_from_slice(guard::MOUSE_ON);
        }
        guard::set_changes(changes);
        self.screen.term.absolute = self.full;
        self.screen.term.cursor_visible = None;
        self.reset_screen();
        self.flush()
    }

    fn read_size(&mut self) {
        let var = |name, default| {
            let value = std::env::var(name).ok().and_then(|v| v.parse().ok());
            value.filter(|&n| n > 0).unwrap_or(default)
        };
        self.size = tty::size(&self.input).unwrap_or_else(|| (var("COLUMNS", 80), var("LINES", 24)));
    }

    fn rows(&self) -> u16 {
        if self.full || self.zoomed { self.size.1 } else { self.opts.rows(self.size.1, self.content) }
    }

    fn reset_screen(&mut self) {
        self.screen.blank(self.size.0, self.rows());
    }

    fn flush(&mut self) -> io::Result<()> {
        let result = self.output.write_all(&self.out);
        self.out.clear();
        if result.is_err() && self.setup == Setup::Done {
            self.setup = Setup::Clear;
        }
        result
    }

    /// The terminal answers with the position at which it reads the query.
    fn ask(&mut self, query: Query) {
        self.out.extend_from_slice(b"\x1b[6n");
        self.queries.push_back(query);
        self.asked = Instant::now();
    }

    /// Waits for the answers to all queries. Input that arrives before them is
    /// kept for `events`.
    fn await_answers(&mut self) {
        while !self.queries.is_empty() {
            let left = (self.asked + ANSWER_TIMEOUT).saturating_duration_since(Instant::now());
            let ready = tty::wait([self.input.as_raw_fd(); 2], Some(left));
            let read = match ready {
                Ok([true, _]) => self.read_input(),
                Ok(_) if left.is_zero() => Err(io::ErrorKind::TimedOut.into()),
                Ok(_) => Ok(()),
                Err(e) => Err(e),
            };
            if read.is_err() {
                self.queries.clear();
            }
        }
    }

    fn read_input(&mut self) -> io::Result<()> {
        let mut buf = [0; 4096];
        let mut items = Vec::new();
        let mut any = false;
        let result = loop {
            match self.input.read(&mut buf) {
                Ok(0) if any => break Ok(()),
                Ok(0) => break Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the terminal was closed")),
                Ok(n) => {
                    any = true;
                    self.decoder.feed(&buf[..n], Instant::now(), &mut items);
                    if n < buf.len() {
                        break Ok(());
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        self.accept(items);
        result
    }

    fn accept(&mut self, items: Vec<Item>) {
        for item in items {
            match item {
                Item::Event(Event::Mouse(mut mouse)) => {
                    if !self.full && !self.zoomed {
                        // The area is still where it was, or this is unknown.
                        let Some(top) = self.top else { continue };
                        mouse.y -= top as i32;
                    }
                    self.queue.push(Event::Mouse(mouse));
                }
                Item::Event(event) => self.queue.push(event),
                Item::PasteMode(set) => {
                    self.paste_was_set = set == Some(true);
                    guard::set_changes(Changes { paste_was_set: self.paste_was_set, ..guard::changes() });
                }
                Item::Cursor { row, column } => self.answered(row, column),
            }
        }
    }

    fn answered(&mut self, row: u16, column: u16) {
        // F3 with modifiers looks like an answer. The query for the top goes
        // out from the first column, which no modifier stands for.
        if self.queries.front() == Some(&Query::Top) && column != 0 {
            return;
        }
        match self.queries.pop_front() {
            Some(Query::Start) => self.start = Some((row, column)),
            Some(Query::End) => {
                // The terminal printed part of the query for the paste mode.
                if let Some((start_row, start_column)) = self.start
                    && self.setup == Setup::Enter
                    && start_row == row
                    && start_column < column
                {
                    let echo = (column - start_column) as usize;
                    _ = self.output.write_all(&b"\x08 \x08".repeat(echo));
                }
            }
            Some(Query::Top) if !self.queries.contains(&Query::Top) => self.top = Some(row),
            _ => {}
        }
    }

    /// Makes room for the area below the cursor, as fzf does. Below, that is,
    /// if there is something to the left of the cursor.
    fn enter(&mut self) -> Changes {
        self.await_answers();
        let (columns, height) = self.size;
        let rows = self.rows();
        let mut changes = guard::changes();
        changes.keep = !self.opts.clear_on_exit;
        self.top = None;
        if let Some((row, column)) = self.start.take() {
            let mut row = row;
            // --no-clear is for running it again and again in the same place.
            // Keys typed in between may have moved the cursor.
            if column > 0 && self.opts.clear_on_exit {
                changes.step_up = Some(column);
                self.out.push(b'\n');
                row += 1;
            }
            self.top = Some(row.min(height - rows));
            if self.opts.mouse && !self.mouse {
                self.out.extend_from_slice(guard::MOUSE_ON);
                (self.mouse, changes.mouse) = (true, true);
            }
        }
        self.out.push(b'\r');
        self.screen.term.y = 0;
        if self.opts.clear_on_exit {
            self.out.extend_from_slice(b"\x1b[J");
            self.screen.blank(columns, rows);
        } else {
            self.screen.unknown(columns, rows);
        }
        self.make_room(rows);
        changes.area = Some(0);
        changes
    }

    /// With the cursor at the start of the area, scrolls until the area fits
    /// on the terminal.
    fn make_room(&mut self, rows: u16) {
        self.out.extend(std::iter::repeat_n(b'\n', rows as usize - 1));
        if rows > 1 {
            csi(&mut self.out, &[rows as u32 - 1], b'A');
        }
        self.screen.term.x = Some(0);
        if !self.opts.clear_on_exit {
            self.out.extend_from_slice(b"\x1b7");
        }
    }

    /// Puts everything that has to happen before drawing into `self.out`.
    /// Returns what there is to undo once that has been written.
    fn prepare(&mut self) -> Changes {
        let rows = self.rows();
        let mut changes = guard::changes();
        match self.setup {
            Setup::Done if self.screen.size().1 != rows => self.change_height(rows),
            Setup::Done => {}
            Setup::Enter => {
                self.screen.term.clear_style(&mut self.out);
                changes = self.enter();
            }
            Setup::Clear => {
                self.screen.term.clear_style(&mut self.out);
                if self.full || self.zoomed {
                    self.out.extend_from_slice(b"\x1b[H\x1b[J");
                    (self.screen.term.x, self.screen.term.y) = (Some(0), 0);
                } else {
                    self.screen.term.x = None;
                    self.screen.term.move_to(0, 0, &mut self.out);
                    self.out.extend_from_slice(b"\x1b[J");
                    self.make_room(rows);
                    if self.mouse {
                        self.top = None;
                        self.ask(Query::Top);
                    }
                }
                self.reset_screen();
            }
        }
        self.setup = Setup::Done;
        changes
    }

    fn change_height(&mut self, rows: u16) {
        let old = self.screen.size().1;
        if rows < old {
            self.screen.term.move_to(0, rows, &mut self.out);
            self.out.extend_from_slice(b"\x1b[J");
        } else {
            self.screen.term.move_to(0, old - 1, &mut self.out);
            self.out.extend_from_slice(b"\n\x1b[J");
            self.out.extend(std::iter::repeat_n(b'\n', (rows - old - 1) as usize));
            self.screen.term.y = rows - 1;
            self.top = self.top.map(|top| top.min(self.size.1 - rows));
            if !self.opts.clear_on_exit {
                self.screen.term.move_to(0, 0, &mut self.out);
                self.out.extend_from_slice(b"\x1b7");
            }
        }
        self.screen.set_height(rows);
    }

    /// Draws a frame. Only what differs from the last one is written.
    pub fn draw(&mut self, f: impl FnOnce(&mut Frame)) -> io::Result<()> {
        self.out.clear();
        self.out.extend_from_slice(b"\x1b[?2026h\x1b[?25l\x1b[?7l");
        let start = self.out.len();
        let changes = self.prepare();
        f(&mut self.screen.frame());
        self.body.clear();
        let drawn = self.screen.render(&mut self.body) || self.out.len() > start;
        let visible = self.screen.wants_cursor();
        let changed = self.screen.term.cursor_visible != Some(visible);
        if !drawn {
            self.out.clear();
        }
        self.out.append(&mut self.body);
        if visible && (drawn || changed) {
            self.out.extend_from_slice(b"\x1b[?25h");
        } else if changed && !drawn {
            self.out.extend_from_slice(b"\x1b[?25l");
        }
        if drawn {
            self.out.extend_from_slice(b"\x1b[?7h\x1b[?2026l");
        }
        self.screen.term.cursor_visible = Some(visible);
        if self.out.is_empty() {
            return Ok(());
        }
        let result = self.flush();
        let row = if self.zoomed { 0 } else { self.screen.term.y };
        guard::set_changes(Changes { area: changes.area.map(|_| row), ..changes });
        result
    }

    /// Makes the next `draw` start over, for when something else may have
    /// written to the terminal.
    pub fn redraw(&mut self) {
        self.read_size();
        if self.setup == Setup::Done {
            self.setup = Setup::Clear;
        }
        self.top = None;
        self.reset_screen();
    }

    /// Moves a --height area to the alternate screen, or back.
    pub fn zoom(&mut self, on: bool) -> io::Result<()> {
        if self.full || self.zoomed == on {
            return Ok(());
        }
        self.out.clear();
        let mut changes = guard::changes();
        if on {
            changes = self.prepare();
            // The alternate screen saves the cursor, and restores it when we
            // leave.
            self.screen.term.move_to(0, 0, &mut self.out);
            self.out.extend_from_slice(b"\x1b[?1049h");
        } else {
            self.out.extend_from_slice(b"\x1b[?1049l");
        }
        self.zoomed = on;
        self.setup = Setup::Clear;
        self.top = None;
        self.screen.term.absolute = on;
        (self.screen.term.x, self.screen.term.y) = (None, 0);
        self.reset_screen();
        let result = self.flush();
        guard::set_changes(Changes { alternate: on, area: Some(0), ..changes });
        result
    }

    /// Hands the terminal to another program, on the main screen if ours is
    /// full-screen and else on the alternate one.
    pub fn suspend(&mut self) -> io::Result<()> {
        if self.suspended {
            return Ok(());
        }
        self.await_answers();
        let mut changes = guard::changes();
        self.out.clear();
        self.screen.term.clear_style(&mut self.out);
        self.out.extend_from_slice(b"\x1b[?25h");
        if changes.mouse {
            self.out.extend_from_slice(guard::MOUSE_OFF);
        }
        self.out.extend_from_slice(if self.paste_was_set { b"\x1b[?2004h" } else { b"\x1b[?2004l" });
        if changes.alternate {
            self.out.extend_from_slice(b"\x1b[?1049l");
        }
        if !self.full {
            self.out.extend_from_slice(b"\x1b[?1049h\x1b[H");
        }
        changes.alternate = !self.full;
        (changes.mouse, changes.paste) = (false, false);
        guard::set_changes(changes);
        self.suspended = true;
        guard::set_suspended(true);
        self.flush()?;
        tty::set_mode(&self.input, &self.original)
    }

    /// Takes the terminal back. The next `draw` draws everything.
    pub fn resume(&mut self) -> io::Result<()> {
        if !self.suspended {
            return Ok(());
        }
        self.suspended = false;
        guard::set_suspended(false);
        tty::set_mode(&self.input, &tty::raw(&self.original))?;
        let mut changes = guard::changes();
        self.out.clear();
        if !self.full {
            // Restores the cursor, even if the program already left the
            // alternate screen.
            self.out.extend_from_slice(b"\x1b[?1049l");
        }
        changes.alternate = self.full || self.zoomed;
        if changes.alternate {
            self.out.extend_from_slice(b"\x1b[?1049h");
        }
        self.out.extend_from_slice(b"\x1b[?2004h");
        changes.paste = true;
        changes.mouse = self.mouse;
        if self.mouse {
            self.out.extend_from_slice(guard::MOUSE_ON);
        }
        guard::set_changes(changes);
        self.screen.term.cursor_visible = None;
        self.redraw();
        self.flush()
    }

    /// Stops the process like ctrl-z, along with the rest of its pipeline.
    /// Returns when it is continued, and `events` then reports a resize.
    pub fn stop(&mut self) -> io::Result<()> {
        self.stop_with(|| {
            // SAFETY: no pointers involved. 0 is our own process group.
            unsafe { libc::kill(0, libc::SIGTSTP) };
        })
    }

    fn stop_with(&mut self, stop: impl FnOnce()) -> io::Result<()> {
        self.await_answers();
        let zoomed = self.zoomed;
        guard::restore();
        guard::catch_stop(false);
        guard::set_changes(Changes::default());
        guard::take_pending();
        stop();
        // The signal can take a moment. Without job control it has no effect.
        let start = Instant::now();
        let mut pending = 0;
        while pending & guard::CONTINUED == 0 && !guard::fatal() && start.elapsed() < Duration::from_millis(200) {
            let fd = self.pipe.0.reader.as_raw_fd();
            tty::wait([fd; 2], Some(Duration::from_millis(50)))?;
            self.drain_pipe();
            pending |= guard::take_pending();
        }
        guard::catch_stop(true);
        if guard::fatal() {
            return Err(interrupted());
        }
        self.zoomed = false;
        self.begin()?;
        // Continuing it again if it was stopped in `begin` changes nothing.
        guard::take_pending();
        self.queue.push(Event::Resize);
        if zoomed { self.zoom(true) } else { Ok(()) }
    }

    fn drain_pipe(&mut self) {
        while matches!((&self.pipe.0.reader).read(&mut [0; 64]), Ok(64)) {}
    }

    fn handle_signals(&mut self) -> io::Result<()> {
        if guard::fatal() {
            return Err(interrupted());
        }
        let pending = guard::take_pending();
        if pending & guard::STOP != 0 {
            self.stop_with(|| {
                // SAFETY: no pointers involved.
                unsafe { libc::raise(libc::SIGTSTP) };
            })?;
        } else if pending & guard::CONTINUED != 0 && !tty::is_raw(&self.input) {
            // Something else stopped us, and a shell had the terminal since.
            // zsh also continues us when another part of the pipeline ends.
            let zoomed = std::mem::take(&mut self.zoomed);
            if zoomed {
                self.output.write_all(b"\x1b[?1049l")?;
                guard::set_changes(Changes { alternate: false, ..guard::changes() });
            }
            self.begin()?;
            if zoomed {
                self.zoom(true)?;
            }
            self.queue.push(Event::Resize);
        } else if pending & (guard::RESIZED | guard::CONTINUED) != 0 {
            self.redraw();
            self.queue.push(Event::Resize);
        }
        Ok(())
    }

    /// Waits for input, a resize, a wake or the deadline, and appends all
    /// events there are. At the deadline there are none.
    ///
    /// Fails with `Interrupted` after SIGINT, SIGTERM or SIGHUP. Drop the
    /// terminal and exit then; fzf's status is 130. A second such signal ends
    /// the process on the spot.
    pub fn events(&mut self, deadline: Option<Instant>, out: &mut Vec<Event>) -> io::Result<()> {
        loop {
            if !self.suspended {
                self.handle_signals()?;
            }
            if !self.queue.is_empty() {
                out.append(&mut self.queue);
                return Ok(());
            }
            let now = Instant::now();
            let unfinished = self.decoder.deadline();
            let until = deadline.into_iter().chain(unfinished).min();
            let left = until.map(|t| t.saturating_duration_since(now));
            let fds = [self.input.as_raw_fd(), self.pipe.0.reader.as_raw_fd()];
            let [input, woken] = tty::wait(fds, left)?;
            if input {
                self.read_input()?;
            }
            if woken {
                self.drain_pipe();
                if self.pipe.0.awake.swap(false, Ordering::AcqRel) {
                    self.queue.push(Event::Wake);
                }
            }
            if input || woken {
                continue;
            }
            let now = Instant::now();
            if self.decoder.deadline().is_some_and(|t| t <= now) {
                let mut items = Vec::new();
                self.decoder.expire(now, &mut items);
                self.accept(items);
            } else if deadline.is_some_and(|t| t <= now) {
                return Ok(());
            }
        }
    }

    pub fn bell(&mut self) -> io::Result<()> {
        self.output.write_all(b"\x07")
    }

    /// Writes `bytes`, such as an image, with the cursor at a cell of the
    /// area, then moves the cursor back. Frames know nothing about it.
    pub fn write_at(&mut self, x: u16, y: u16, bytes: &[u8]) -> io::Result<()> {
        if self.setup != Setup::Done {
            return Ok(());
        }
        let back = (self.screen.term.x.unwrap_or(0), self.screen.term.y);
        self.out.clear();
        self.screen.term.move_to(x, y, &mut self.out);
        self.out.extend_from_slice(b"\x1b7");
        self.out.extend_from_slice(bytes);
        self.out.extend_from_slice(b"\x1b8");
        self.screen.term.move_to(back.0, back.1, &mut self.out);
        self.screen.term.clear_style(&mut self.out);
        self.flush()
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        // Or a shell would take the answers for input.
        self.await_answers();
        guard::restore();
        guard::uninstall();
    }
}

fn interrupted() -> io::Error {
    io::Error::new(io::ErrorKind::Interrupted, "interrupted by a signal")
}
