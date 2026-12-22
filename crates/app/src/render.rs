//! Draws the state. Ported from fzf's terminal.go. The whole screen is drawn
//! each time; the terminal writes only what differs.
use crate::border::{Border, Chars};
use crate::canvas::{Canvas, Win};
use crate::item::{Flow, Paint, Run, draw_pieces, draw_text, fit_row, rows};
use crate::layout::{Rect, Role, Section};
use crate::options::{InfoStyle, Label, Layout};
use crate::search::HeaderLine;
use crate::state::{Jump, State, Track};
use crate::text::{first_line, fit, lossy, repeat, width};
use crate::theme::{Pair, REGULAR, Tint, merge_attr};
use fzr_core::{Attr, Span, Style, ansi};
use std::borrow::Cow;
use std::time::{Duration, Instant};

/// How long each picture of the spinner stays.
pub const SPINNER_PACE: Duration = Duration::from_millis(100);

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const ASCII_SPINNER: [&str; 8] = ["-", "\\", "|", "/", "-", "\\", "|", "/"];

/// The default spinner after some time.
pub fn spinner(unicode: bool, past: Duration) -> &'static str {
    let pictures = if unicode { &SPINNER[..] } else { &ASCII_SPINNER };
    pictures[(past.as_millis() / SPINNER_PACE.as_millis()) as usize % pictures.len()]
}

/// Text with the colours that its escape sequences asked for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Styled {
    pub text: String,
    pub spans: Vec<Span>,
}

impl Styled {
    pub fn new(s: &str, state: &mut Style) -> Styled {
        let mut out = Styled::default();
        let mut text = Vec::new();
        ansi::strip(s.as_bytes(), state, &mut text, &mut out.spans);
        out.text = String::from_utf8(text).unwrap_or_else(|e| lossy(e.as_bytes()).into_owned());
        snap(&out.text, &mut out.spans);
        out
    }
    pub fn first_line(s: &str) -> Styled {
        Styled::new(first_line(s), &mut Style::default())
    }
}

/// Makes the ends of the spans fall between characters. A line can have its
/// escape sequences in the middle of one.
fn snap(text: &str, spans: &mut Vec<Span>) {
    if spans.iter().any(|s| !text.is_char_boundary(s.start as usize) || !text.is_char_boundary(s.end as usize)) {
        spans.clear();
    }
}

fn blank(p: Pair) -> Style {
    Pair { attr: 0, ..p }.style()
}

/// A window for one part of the screen, with rows counted from the edge that
/// is next to the prompt.
struct Part<'a, 'b> {
    win: Win<'a>,
    state: &'b State,
    order: Order,
}

#[derive(Clone, Copy, PartialEq)]
enum Order {
    Down,
    Up,
    /// The first rows are at the bottom, and the others start at the top.
    Split(i32),
}

impl Part<'_, '_> {
    fn row(&self, line: i32) -> i32 {
        match self.order {
            Order::Down => line,
            Order::Split(n) if line >= n => line - n,
            _ => self.win.rect.h - line - 1,
        }
    }
    fn put(&mut self, x: i32, line: i32, text: &str, style: Style) -> i32 {
        let y = self.row(line);
        self.win.put(x, y, text, style)
    }
    fn space(&mut self, x: i32, line: i32, columns: i32, style: Style) {
        let y = self.row(line);
        self.win.fill(x, y, columns, 1, style);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Base,
    List,
    Input,
    Header,
    Footer,
    Preview,
}

impl State {
    fn colors(&self, kind: Kind) -> (Pair, Pair, Pair) {
        let p = &self.palette;
        match kind {
            Kind::Base => (p.border, p.border, p.border_label),
            Kind::List => (p.normal, p.list_border, p.list_label),
            Kind::Input => (p.input, p.input_border, p.input_label),
            Kind::Header => (p.header, p.header_border, p.header_label),
            Kind::Footer => (p.footer, p.footer_border, p.footer_label),
            Kind::Preview => (p.preview, p.preview_border, p.preview_label),
        }
    }

    fn part<'a>(&'a self, canvas: &'a mut dyn Canvas, rect: Rect, order: Order) -> Part<'a, 'a> {
        Part { win: Win { canvas, rect }, state: self, order }
    }

    /// The order of rows in a section with a window of its own.
    fn section_order(&self, header_lines: bool) -> Order {
        match self.o.layout {
            Layout::Reverse => Order::Down,
            Layout::ReverseList if header_lines => Order::Down,
            _ => Order::Up,
        }
    }

    pub fn draw(&mut self, canvas: &mut dyn Canvas) {
        let room = self.query_room();
        let view = self.line.view(room);
        self.query_view = [view.before.to_owned(), view.after.to_owned()];
        self.draw_all(canvas);
    }

    fn draw_all(&self, canvas: &mut dyn Canvas) {
        let now = Instant::now();
        let (w, h) = self.size;
        canvas.fill(0, 0, w.max(0) as u16, h.max(0) as u16, Style::default());
        canvas.cursor(None);
        let a = &self.areas;
        if let Some(s) = &a.border {
            self.draw_box(canvas, s, Kind::Base, Some(&self.o.border_label));
        }
        self.draw_box(canvas, &a.list, Kind::List, None);
        self.draw_inline(canvas);
        self.draw_list(canvas);
        if let Some(s) = &a.input {
            self.draw_box(canvas, s, Kind::Input, Some(&self.o.input_label));
        }
        self.draw_headers(canvas);
        if let Some(s) = &a.footer {
            self.draw_box(canvas, s, Kind::Footer, Some(&self.o.footer_label));
            self.draw_footer(canvas, s.inner);
        }
        if let Some(s) = &a.preview {
            self.draw_box(canvas, s, Kind::Preview, Some(&self.o.preview_label));
            self.draw_preview(canvas, s, now);
        }
        self.draw_input(canvas, now);
    }

    // Boxes.

    fn draw_box(&self, canvas: &mut dyn Canvas, s: &Section, kind: Kind, label: Option<&Label>) {
        let (base, border, label_pair) = self.colors(kind);
        let mut win = Win { canvas, rect: s.outer };
        win.clear(blank(base));
        self.draw_border(&mut win, s.border, border);
        if let Some(label) = label {
            self.draw_label(&mut win, s.border, label, label_pair);
        }
    }

    fn draw_border(&self, win: &mut Win, border: Border, pair: Pair) {
        let (h, chars, style) = (win.rect.h, border.chars(self.o.unicode), pair.style());
        if border.has_top() {
            self.horizontal(win, 0, border, &chars, true, style);
        }
        if border.has_bottom() {
            self.horizontal(win, h - 1, border, &chars, false, style);
        }
        self.verticals(win, border.has_top() as i32..h - border.has_bottom() as i32, border, &chars, style);
    }

    fn verticals(&self, win: &mut Win, rows: std::ops::Range<i32>, border: Border, c: &Chars, style: Style) {
        let w = win.rect.w;
        for y in rows {
            if border.has_left() {
                let x = win.put(0, y, c.left, style);
                win.put(x, y, " ", style);
            }
            if border.has_right() {
                let x = win.put(w - width(c.right) as i32 - 1, y, " ", style);
                win.put(x, y, c.right, style);
            }
        }
    }

    fn horizontal(&self, win: &mut Win, y: i32, border: Border, c: &Chars, top: bool, style: Style) {
        let (line, left, right) =
            if top { (c.top, c.top_left, c.top_right) } else { (c.bottom, c.bottom_left, c.bottom_right) };
        self.rule(win, y, line, border.has_left().then_some(left), border.has_right().then_some(right), style);
    }

    fn rule(&self, win: &mut Win, y: i32, line: &str, left: Option<&str>, right: Option<&str>, style: Style) {
        let w = win.rect.w;
        let x = left.map_or(0, |c| win.put(0, y, c, style));
        let end = w - right.map_or(0, |c| width(c) as i32);
        let x = win.put_until(x, y, end, &repeat(line, (end - x).max(0) as usize), style);
        if let Some(c) = right {
            win.put(x, y, c, style);
        }
    }

    fn draw_label(&self, win: &mut Win, border: Border, label: &Label, pair: Pair) {
        if !(border.has_top() || border.has_bottom()) || win.rect.h == 0 {
            return;
        }
        let row = if border == Border::Bottom || label.bottom { win.rect.h - 1 } else { 0 };
        self.label_at(win, row, label, pair);
    }

    fn label_at(&self, win: &mut Win, row: i32, label: &Label, pair: Pair) {
        let text = Styled::first_line(&label.text);
        let (w, columns) = (win.rect.w, self.columns(&text.text));
        if columns == 0 {
            return;
        }
        let x = match label.column {
            0 => ((w - columns) / 2).max(0),
            c if c < 0 => (w + c + 1 - columns).max(0),
            c => (c - 1).min(w - columns),
        };
        self.print(win, x.max(0), row, w, &text, pair);
    }

    fn columns(&self, s: &str) -> i32 {
        crate::item::measure(s, 0, self.o.tabstop, usize::MAX).0 as i32
    }

    /// Draws text up to a column, cut off with an ellipsis if it is plain.
    fn print(&self, win: &mut Win, x: i32, y: i32, end: i32, text: &Styled, pair: Pair) -> i32 {
        let room = (end - x).max(0) as usize;
        if text.spans.is_empty() && self.columns(&text.text) > room as i32 {
            let flow = self.flow();
            let (n, dots) = fit(&flow.ellipsis, room);
            let kept = crate::item::trim_right(&text.text, self.o.tabstop, room - dots).0;
            let x = win.put_until(x, y, end, kept, pair.style());
            return win.put_until(x, y, end, &flow.ellipsis[..n], pair.style());
        }
        let runs = self.runs(text, pair);
        draw_text(win, x, y, end, 0, &text.text, 0..text.text.len(), &runs, pair, self.o.tabstop)
    }

    fn runs(&self, text: &Styled, pair: Pair) -> Vec<Run> {
        let paint = Paint { palette: &self.palette, base: pair, matched: pair, nth_overlay: 0, hidden: false };
        paint.runs(&text.spans, &[], &[])
    }

    /// Fills columns with a pattern, for separators and gap lines.
    fn pattern(&self, win: &mut Win, x: i32, y: i32, columns: i32, pattern: &str, pair: Pair) {
        let text = Styled::first_line(pattern);
        let own = self.columns(&text.text);
        if own <= 0 {
            return;
        }
        if text.spans.is_empty() && !text.text.contains('\t') {
            // The last copy may be cut off.
            let line = repeat(&text.text, (columns.max(0) + own) as usize);
            win.put_until(x, y, x + columns, &line, pair.style());
            return;
        }
        let mut at = x;
        while at < x + columns {
            at += self.print(win, at, y, x + columns, &text, pair).max(at + 1) - at;
        }
    }

    // Sections inside the list border.

    fn draw_inline(&self, canvas: &mut dyn Canvas) {
        let (list, chars) = (&self.areas.list, self.areas.list.border.chars(self.o.unicode));
        let border = list.border;
        for s in &self.areas.inline {
            let kind = if s.role == Role::Footer { Kind::Footer } else { Kind::Header };
            let (base, pair, label_pair) = self.colors(kind);
            let style = pair.style();
            let mut win = Win { canvas: &mut *canvas, rect: list.outer };
            if s.rect.h > 0 {
                let top = s.rect.y - list.outer.y;
                self.verticals(&mut win, top..top + s.rect.h, border, &chars, style);
                let y = s.separator - list.outer.y;
                let line = if s.top { chars.top } else { chars.bottom };
                let left = border.has_left().then_some(chars.left_mid);
                self.rule(&mut win, y, line, left, border.has_right().then_some(chars.right_mid), style);
                if s.outermost {
                    let y = if s.top { 0 } else { list.outer.h - 1 };
                    self.horizontal(&mut win, y, border, &chars, s.top, style);
                }
                let label = match s.role {
                    Role::Header => Some(&self.o.header_label),
                    Role::Footer => Some(&self.o.footer_label),
                    Role::HeaderLines => None,
                };
                if let Some(label) = label {
                    self.label_at(&mut win, y, label, label_pair);
                }
            }
            Win { canvas: &mut *canvas, rect: s.rect }.clear(blank(base));
            if s.role == Role::Footer {
                self.draw_footer(canvas, s.rect);
            }
        }
        // The list's label takes the background of the section it is next to.
        let mut pair = self.palette.list_label;
        let label = &self.o.list_label;
        if let Some(s) = self.areas.inline.iter().find(|s| s.top != label.bottom && s.outermost) {
            let kind = if s.role == Role::Footer { Kind::Footer } else { Kind::Header };
            pair.bg = self.colors(kind).1.bg;
        }
        self.draw_label(&mut Win { canvas, rect: list.outer }, border, label, pair);
    }

    // Header and footer.

    /// The rows of a line of the header or footer.
    fn draw_note(&self, part: &mut Part, line: i32, indent: i32, text: &Styled, pair: Pair) {
        let limit = (part.win.rect.w - indent - self.bar_width()).max(0) as usize;
        let flow = Flow { wrap: false, freeze: [0, 0], ..self.flow() };
        let end = first_line(&text.text).len();
        let runs = self.runs(text, pair);
        let (pieces, _) = fit_row(&text.text, 0..end, &runs, [None, None], &flow, limit, false);
        let y = part.row(line);
        let max = part.win.rect.w;
        let x = draw_pieces(&mut part.win, indent, y, max, &text.text, &pieces, &runs, pair, self.o.tabstop);
        let fill = text.spans.iter().find(|s| s.start == s.end && s.style.attr.has(Attr::FULL_BG));
        if let Some(s) = fill.filter(|_| self.palette.colored) {
            part.win.fill(x, y, indent + limit as i32 - x, 1, Style { bg: s.style.bg, ..Style::default() });
        }
    }

    fn header_lines(&self) -> Vec<Styled> {
        let Some(found) = &self.found else { return Vec::new() };
        let line = |(text, spans): &HeaderLine| {
            let text = lossy(text).into_owned();
            let mut spans = spans.clone();
            snap(&text, &mut spans);
            Styled { text, spans }
        };
        found.header.iter().take(self.o.header_lines).map(line).collect()
    }

    fn draw_headers(&self, canvas: &mut dyn Canvas) {
        let a = &self.areas;
        if let Some(s) = &a.header {
            self.draw_box(canvas, s, Kind::Header, Some(&self.o.header_label));
        }
        if let Some(s) = &a.header_lines {
            self.draw_box(canvas, s, Kind::Header, None);
        }
        if !self.header_visible {
            return;
        }
        let inline = |role| a.inline.iter().find(|s| s.role == role).map(|s| (s.rect, Border::Inline));
        let own = a.header.map(|s| (s.inner, s.border)).or(inline(Role::Header));
        let lines_apart = a.header_lines.map(|s| (s.inner, s.border)).or(inline(Role::HeaderLines));
        let separate = self.spec().header_lines_section().is_some();

        let mut state = Style::default();
        let mut text: Vec<Styled> = self.o.header.iter().map(|l| Styled::new(l, &mut state)).collect();
        let own_count = text.len();
        let items = self.header_lines();
        if separate {
            if let Some((rect, border)) = lines_apart {
                let indent = self.spec().indent(self.pointer_width() + self.marker_width(), border);
                let order = self.section_order(true);
                let mut part = self.part(canvas, rect, order);
                for (i, line) in items.iter().take(rect.h.max(0) as usize).enumerate() {
                    self.draw_note(&mut part, i as i32, indent, line, self.palette.header);
                }
            }
        } else {
            text.extend(items);
        }
        if self.areas.header.is_none() && own.is_none() && self.borders[3] == Border::Inline {
            return;
        }
        let mut indent = self.pointer_width() + self.marker_width();
        let mut first = 0;
        let (rect, order) = match own {
            Some((rect, border)) => {
                indent = self.spec().indent(indent, border);
                (rect, self.section_order(false))
            }
            None => {
                if a.input.is_none() && !self.o.header_first {
                    first = self.spec().input_rows();
                }
                (a.list.inner, self.list_order())
            }
        };
        let mut part = self.part(canvas, rect, order);
        for (i, line) in text.iter().enumerate() {
            let i = if i < own_count && self.o.layout != Layout::Reverse { own_count - i - 1 } else { i };
            let row = first + i as i32;
            if row < rect.h {
                self.draw_note(&mut part, row, indent, line, self.palette.header);
            }
        }
    }

    fn draw_footer(&self, canvas: &mut dyn Canvas, rect: Rect) {
        let indent = self.spec().indent(self.pointer_width() + self.marker_width(), self.borders[5]);
        let mut state = Style::default();
        let shown = self.o.footer.len().min(rect.h.max(0) as usize);
        let mut part = self.part(canvas, rect, self.section_order(false));
        for (i, line) in self.o.footer[..shown].iter().enumerate() {
            let text = Styled::new(line, &mut state);
            let row = if self.o.layout == Layout::Reverse { i } else { shown - i - 1 };
            self.draw_note(&mut part, row as i32, indent, &text, self.palette.footer);
        }
    }

    // The input.

    /// Where the prompt and the info line go.
    fn input_part<'a>(&'a self, canvas: &'a mut dyn Canvas) -> Part<'a, 'a> {
        match &self.areas.input {
            Some(s) => self.part(canvas, s.inner, self.section_order(false)),
            None => self.part(canvas, self.areas.list.inner, self.list_order()),
        }
    }

    pub fn prompt_width(&self) -> i32 {
        self.columns(&Styled::first_line(&self.o.prompt).text)
    }
    /// Columns for the query.
    pub fn query_room(&self) -> usize {
        let rect = self.areas.input.map_or(self.areas.list.inner, |s| s.inner);
        (rect.w - self.prompt_width() - 1).max(1) as usize
    }

    fn draw_input(&self, canvas: &mut dyn Canvas, now: Instant) {
        if self.o.no_input {
            return;
        }
        let p = &self.palette;
        let mut part = self.input_part(canvas);
        if part.win.rect.h == 0 {
            return;
        }
        let y = part.row(0);
        let w = part.win.rect.w;
        // Attributes would show on the blanks at the end of the prompt.
        let prompt = Styled::first_line(&self.o.prompt);
        let text_end = prompt.text.trim_end().len();
        let colored = prompt.spans.last().map_or(0, |s| s.end as usize);
        let mut runs = self.runs(&prompt, p.prompt);
        let tail = text_end.max(colored);
        runs.push(Run { range: tail..prompt.text.len(), pair: Pair { attr: 0, ..p.prompt }, matched: false });
        let end = prompt.text.len();
        let x = draw_text(&mut part.win, 0, y, w, 0, &prompt.text, 0..end, &runs, p.prompt, self.o.tabstop);

        let [before, following] = &self.query_view;
        let info;
        let mut cursor = x;
        if self.line.is_empty() {
            let (n, _) = fit(&self.o.ghost, self.query_room());
            part.win.put(x, y, &self.o.ghost[..n], p.ghost.style());
            info = x + (width(&self.o.ghost) as i32).max(1);
        } else {
            let mut pair = if self.paused { p.disabled } else { p.input };
            if !self.paused && (self.following.blocked || self.waits_visibly()) {
                pair = pair.with_attr(Attr::DIM.0);
            }
            cursor = part.win.put(x, y, before, pair.style());
            info = part.win.put(cursor, y, following, pair.style()).max(x) + 1;
        }
        self.draw_info(&mut part, info, now);
        if !self.following.blocked && !self.waits_visibly() && w > 0 {
            let r = part.win.rect;
            canvas.cursor(Some(((r.x + cursor.min(w - 1)) as u16, (r.y + y) as u16)));
        }
    }

    /// The numbers on the info line.
    pub fn info_text(&self) -> String {
        let matched = self.matched();
        let total = self.count.max(matched);
        if let Some(e) = self.error.as_ref().filter(|_| self.count == 0) {
            return format!("[{e}]");
        }
        let mut s = format!("{matched}/{total}");
        if self.limited {
            s.push('+');
        }
        if self.o.multi == crate::options::MAX_MULTI {
            s += &format!(" ({})", self.selected.len());
        } else if self.o.multi > 0 {
            s += &format!(" ({}/{})", self.selected.len(), self.o.multi);
        }
        if self.o.toggle_sort {
            s += if self.o.sort { " +S" } else { " -S" };
        }
        match self.track {
            Track::Off => {}
            Track::All => s += " +T",
            Track::Current(_) => s += " +t",
        }
        if self.track != Track::Off && self.following.blocked {
            s.push('*');
        }
        if self.waits_visibly() {
            s += " (..)";
        }
        s
    }

    fn spinner(&self, now: Instant) -> (String, i32) {
        let past = now - self.started;
        let Some(s) = &self.o.spinner else { return (spinner(self.o.unicode, past).to_owned(), 1) };
        let pictures: Vec<&str> = crate::text::clusters(s).map(|c| c.text).collect();
        let Some(columns) = pictures.iter().map(|p| width(p)).max().filter(|w| *w > 0) else {
            return (String::new(), 0);
        };
        let n = past.as_millis() / SPINNER_PACE.as_millis();
        (pictures[n as usize % pictures.len()].to_owned(), columns as i32)
    }

    fn draw_info(&self, part: &mut Part, inline_x: i32, now: Instant) {
        let p = &self.palette;
        let w = part.win.rect.w;
        if w <= 1 {
            return;
        }
        let separator = self.spec().separator_shown();
        let line = |part: &mut Part, x: i32, row: i32, columns: i32| {
            let y = part.row(row);
            self.pattern(&mut part.win, x, y, columns, self.separator(), p.separator);
        };
        let style = self.o.info;
        let below = part.win.rect.h > 1;
        if style == InfoStyle::Hidden {
            if separator && below {
                line(part, 0, 1, w - 1);
            }
            return;
        }
        let numbers = self.info_text();
        let output = match &self.info_output {
            Some(s) if !self.o.info_command.is_empty() => Some(Styled::first_line(s)),
            _ => None,
        };
        let columns = output.as_ref().map_or(width(&numbers) as i32, |o| self.columns(&o.text));
        let print = |part: &mut Part, x: i32, row: i32, room: i32| -> i32 {
            let y = part.row(row);
            match &output {
                Some(text) => self.print(&mut part.win, x, y, x + room, text, p.info),
                None => {
                    let text = trim_message(&numbers, room);
                    part.win.put(x, y, &text, p.info.style())
                }
            }
        };
        let (picture, spinner) = self.spinner(now);
        // Space for the spinner and a margin.
        let spinner_room = if spinner > 0 { spinner + 1 } else { 0 };
        let spin = p.spinner.style();
        let mut x;
        let row;
        match style {
            InfoStyle::Default => {
                if !below {
                    return;
                }
                if self.spins() {
                    part.put(0, 1, &picture, spin);
                }
                (x, row) = (spinner_room, 1);
            }
            InfoStyle::Right => {
                if !below {
                    return;
                }
                let spinning = self.spins() && spinner > 0;
                let room = w - 1 - if spinning { spinner_room } else { 0 };
                let shown = if output.is_some() { columns } else { columns.min(room.max(0)) };
                let fill = w - shown - 2;
                let mut x = 0;
                let mut before = |part: &mut Part, columns: i32| {
                    if separator {
                        line(part, 0, 1, columns);
                    }
                    x = columns + 1;
                };
                if spinning {
                    if fill >= spinner_room {
                        before(part, fill - spinner_room);
                    }
                    part.put(x, 1, &picture, spin);
                    x += spinner_room;
                } else if fill >= 0 {
                    before(part, fill);
                }
                print(part, x, 1, room);
                return;
            }
            InfoStyle::Inline => {
                let prefix = &self.o.info_prefix;
                let (n, _) = fit(prefix, (w - inline_x).max(0) as usize);
                let pair = if self.spins() { p.spinner } else { p.prompt };
                (x, row) = (part.put(inline_x, 0, &prefix[..n], pair.style()), 0);
            }
            InfoStyle::InlineRight => {
                let prefix = &self.o.info_prefix;
                row = 0;
                if prefix.is_empty() {
                    x = inline_x.max(w - columns - spinner_room - 1);
                    if spinner > 0 && x + spinner <= w {
                        if self.spins() {
                            part.put(x, 0, &picture, spin);
                        }
                        x += spinner;
                        x += (x < w - 1) as i32;
                    }
                } else {
                    x = inline_x.max(w - columns - width(prefix) as i32 - 1);
                    let (n, _) = fit(prefix, (w - x).max(0) as usize);
                    let pair = if self.spins() { p.spinner } else { p.prompt };
                    x = part.put(x, 0, &prefix[..n], pair.style());
                }
            }
            InfoStyle::Hidden => unreachable!("handled above"),
        }
        let room = w - x - 1;
        let start = x;
        x = print(part, x, row, room);
        if style == InfoStyle::Inline && self.spins() && spinner_room > 0 && columns + spinner < room {
            part.put(x + 1, row, &picture, spin);
            x += spinner_room;
        }
        if style == InfoStyle::InlineRight {
            if separator && below {
                line(part, 0, 1, w - 1);
            }
            return;
        }
        let fill = room - (x - start) - 1;
        if fill > 0 && separator {
            line(part, x + 1, row, fill);
        }
    }

    // The list.

    fn list_order(&self) -> Order {
        match self.o.layout {
            Layout::Default => Order::Up,
            Layout::Reverse => Order::Down,
            Layout::ReverseList => Order::Split(self.input_rows_in_list() + self.header_rows_in_list()),
        }
    }

    /// Row of the list area, counted from the prompt, that a screen row is.
    pub fn list_line(&self, y: i32) -> i32 {
        let rect = self.areas.list.inner;
        let y = y - rect.y;
        match self.list_order() {
            Order::Down => y,
            Order::Up => rect.h - y - 1,
            Order::Split(n) if y < rect.h - n => y + n,
            Order::Split(_) => rect.h - y - 1,
        }
    }

    /// The item drawn at a line of the list area.
    pub fn item_at(&self, line: i32) -> Option<usize> {
        let mut row = self.input_rows_in_list() + self.header_rows_in_list();
        let mut position = self.offset;
        if line < row {
            return None;
        }
        let last = self.areas.list.inner.h;
        while row < last && position < self.len() {
            row += self.rows_of(position, last - row) as i32;
            if line < row {
                return Some(position);
            }
            position += 1;
        }
        None
    }

    /// Rows an item is drawn on, with its gap, if that many are left.
    fn rows_of(&self, position: usize, left: i32) -> usize {
        let gap = self.o.gap.max(0);
        let text = self.at(position).map(|i| self.item_text(i)).unwrap_or_default();
        let columns = self.text_room() as usize;
        let n = crate::item::count_rows(&text, &self.flow(), columns, left.max(1) as usize).0 as i32;
        (n + gap).min(left.max(1)) as usize
    }

    fn item_text(&self, index: u32) -> Cow<'_, str> {
        lossy(self.found.as_ref().expect("there are items").items.text(index))
    }

    /// Columns for the text of an item.
    fn text_room(&self) -> i32 {
        (self.areas.list.inner.w - self.pointer_width() - self.marker_width() - self.bar_width()).max(1)
    }

    fn draw_list(&self, canvas: &mut dyn Canvas) {
        let first = self.input_rows_in_list() + self.header_rows_in_list();
        let last = first + self.rows() as i32;
        let mut part = self.part(canvas, self.areas.list.inner, self.list_order());
        let mut row = first;
        let flow = self.flow();
        let mut n = 0;
        while row < last {
            let Some(index) = self.at(self.offset + n) else { break };
            row = self.draw_item(&mut part, &flow, index, n, row, last);
            n += 1;
        }
        let bar = self.scrollbars().0;
        if !bar.is_empty() && part.win.rect.w > 0 {
            let (length, start) = self.scrollbar();
            let x = part.win.rect.w - 1;
            for i in 0..length as i32 {
                if first + start as i32 + i < last {
                    part.put(x, first + start as i32 + i, bar, self.palette.scrollbar.style());
                }
            }
        }
    }

    /// Draws the empty pointer column of a row.
    fn draw_gutter(&self, part: &mut Part, row: i32, current: bool, alt: bool) {
        let p = &self.palette;
        let own = if self.o.raw { &self.o.gutter_raw } else { &self.o.gutter };
        let default = match (self.o.unicode, self.o.raw) {
            (true, false) => "▌",
            (true, true) => "▖",
            (false, false) => " ",
            (false, true) => ":",
        };
        let sign = own.as_deref().unwrap_or(default);
        // A blank shows the colour of the gutter as its background.
        let reverse = !self.o.unicode && !self.o.raw && own.is_none();
        let pair = match (current, reverse, alt) {
            (true, ..) => p.current_empty,
            (_, true, true) => p.alt_pointer_empty,
            (_, true, false) => p.pointer_empty,
            (_, false, true) => p.alt_gutter,
            (_, false, false) => p.gutter,
        };
        let columns = self.pointer_width();
        if columns > 0 {
            let x = part.put(0, row, sign, pair.style());
            part.space(x, row, columns - x, pair.style());
        }
    }

    /// The styles of an item's characters.
    fn paint(&self, current: bool, selected: bool, alt: Option<Tint>, matched: bool) -> Paint<'_> {
        let p = &self.palette;
        let (mut base, mut on_match, mut overlay) = match (current, selected) {
            (true, false) => (p.current, p.current_match, p.nth_current),
            (true, true) => {
                let attr = merge_attr(merge_attr(p.normal.attr, p.nth_selected), p.nth_current);
                (p.current.with_new_attr(attr), p.current_match, merge_attr(p.nth_selected, p.nth_current))
            }
            (false, true) => (p.selected, p.selected_match, p.nth_selected),
            (false, false) => (p.normal, p.matched, 0),
        };
        if let Some(bg) = alt.filter(|_| !current) {
            base = base.with_bg(bg);
            on_match = on_match.with_bg(bg);
        }
        if self.nth_fields().is_empty() {
            // `nth:regular` undoes what the other fields would have.
            if p.nth & REGULAR != 0 {
                base = base.with_new_attr(merge_attr(merge_attr(p.normal.attr, p.nth), overlay));
            }
            overlay = 0;
        }
        Paint { palette: p, base, matched: on_match, nth_overlay: overlay, hidden: !matched }
    }

    /// The parts of the text that `--nth` covers.
    fn nth_ranges(&self, text: &str) -> Vec<(u32, u32)> {
        if self.nth_fields().is_empty() || self.palette.nth == 0 {
            return Vec::new();
        }
        let mut fields = Vec::new();
        self.o.delimiter.split(text.as_bytes(), &mut fields);
        let mut out: Vec<(u32, u32)> = Vec::new();
        for range in self.nth_fields() {
            let fields = &fields[range.resolve(fields.len())];
            if let (Some(a), Some(b)) = (fields.first(), fields.last()) {
                let end = a.start + text[a.start..b.end].trim_end().len();
                out.push((a.start as u32, end as u32));
            }
        }
        out.sort_unstable();
        out
    }

    /// Where the parts end and begin that `--freeze-left` and
    /// `--freeze-right` keep in place.
    fn frozen(&self, text: &str, flow: &Flow) -> [Option<usize>; 2] {
        let [left, right] = flow.freeze.map(|n| n.max(0) as usize);
        if !flow.hscroll || flow.wrap || left + right == 0 {
            return [None, None];
        }
        let mut fields = Vec::new();
        self.o.delimiter.split(text.as_bytes(), &mut fields);
        let first = (left > 0).then(|| fields.get(left.min(fields.len()).wrapping_sub(1))).flatten();
        let first = first.map(|f| f.start + text[f.clone()].trim_end().len());
        let mut second = None;
        if right > 0 {
            let at = (left as i64 - 1).max(fields.len() as i64 - right as i64 - 1);
            if at < 0 {
                second = Some(0);
            } else if at >= left as i64
                && let Some(f) = fields.get(at as usize)
            {
                let trailing = String::from_utf8_lossy(self.o.delimiter.trailing(text[f.clone()].as_bytes())).into_owned();
                second = Some(f.end - trailing.trim_start().len());
            }
            second = second.max(first);
        }
        [first, second]
    }

    /// Draws an item from line `row` on and returns the line after it.
    fn draw_item(&self, part: &mut Part, flow: &Flow, index: u32, n: usize, row: i32, last: i32) -> i32 {
        let p = &self.palette;
        let o = &self.o;
        let found = self.found.as_ref().expect("there are items");
        let current = self.offset + n == self.cursor;
        let selected = self.selected.has(index);
        let matched = !o.raw || found.matches.contains(index);
        let (pointer, marker) = (self.pointer_width(), self.marker_width());

        // What is in the pointer column, and stripes.
        let mut label: Cow<str> = if current { self.pointer().into() } else { "".into() };
        let mut stripe = None;
        let mut extra = 0;
        if self.jump != Jump::Off {
            label = "".into();
            if let Some(c) = o.jump_labels.chars().nth(n) {
                stripe = if p.alt_bg.color.is_none() {
                    n.is_multiple_of(2).then_some(Tint { color: p.current.bg, attr: 0 })
                } else {
                    (n % 2 == 1).then_some(p.alt_bg)
                };
                label = format!("{c}{}", " ".repeat((pointer - 1).max(0) as usize)).into();
                extra = (pointer == 0) as i32;
            }
        } else if n % 2 == 1 && p.alt_bg.color.is_some() && !(selected && p.selected_bg != p.list_bg) {
            stripe = Some(p.alt_bg);
        }

        let raw_text = found.items.text(index);
        let text = lossy(raw_text);
        let mut colors = Cow::Borrowed(found.items.colors(index));
        if !colors.is_empty() {
            let mut own = colors.into_owned();
            snap(&text, &mut own);
            colors = own.into();
        }
        let positions = found.matches.positions(text.as_bytes());
        let paint = self.paint(current, selected, stripe, matched);
        let runs = paint.runs(&colors, &positions, &self.nth_ranges(&text));
        let base = if matched { paint.base } else { paint.base.with_fg(p.nomatch) };
        let split = self.frozen(&text, flow);

        let left = (last - row) as usize;
        let columns = self.text_room() as usize;
        let (mut lines, overflow) = rows(&text, flow, columns, left);
        let mut cut_above = false;
        let shown = lines.len();
        if o.layout == Layout::Default && !current && overflow && shown == left {
            // The end is next to the prompt, so the start is what is cut off.
            lines = rows(&text, flow, columns, usize::MAX).0;
            cut_above = true;
        }
        let skipped = lines.len() - shown.min(lines.len());
        let bytes = text.as_bytes();
        for (i, range) in lines.iter().enumerate().skip(skipped) {
            let i_shown = i - skipped;
            let row = if o.layout == Layout::Default { row + (shown - i_shown) as i32 - 1 } else { row + i_shown as i32 };
            let wrapped = i > 0 && bytes.get(range.start.wrapping_sub(1)) != Some(&b'\n');
            // Pointer and marker.
            if part.win.rect.w >= pointer {
                if label.is_empty() {
                    self.draw_gutter(part, row, current, !current && n % 2 == 1);
                } else {
                    part.put(0, row, &label, if current { p.current_pointer } else { p.pointer }.style());
                }
                if part.win.rect.w >= pointer + marker {
                    let sign = self.marker_for(i_shown, shown, overflow, cut_above);
                    let pair = if current { p.current_marker } else { p.marker };
                    if selected {
                        part.put(pointer + extra, row, sign, pair.style());
                    } else if current {
                        part.space(pointer + extra, row, marker, p.current_empty.style());
                    }
                }
            }
            let mut x = pointer + marker + extra;
            let end = pointer + marker + columns as i32;
            let mut room = columns as i32;
            if wrapped {
                let after = part.win.put_until(x, part.row(row), end, &flow.wrap_sign, paint.base.with_attr(Attr::DIM.0).style());
                room = if room < width(&flow.wrap_sign) as i32 { 0 } else { room - (after - x) };
                x = after;
            }
            let trimmed = range.start..range.end - (bytes[range.clone()].last() == Some(&b'\n') && i + 1 < lines.len()) as usize;
            let split = split.map(|s| s.filter(|_| !flow.wrap));
            let (pieces, _) = fit_row(&text, trimmed, &runs, split, flow, room.max(0) as usize, !positions.is_empty());
            let y = part.row(row);
            let max = part.win.rect.w;
            x = draw_pieces(&mut part.win, x, y, max, &text, &pieces, &runs, base, o.tabstop);
            let full = |s: &&Span| s.start == s.end && s.start as usize == range.end && s.style.attr.has(Attr::FULL_BG);
            let style = if let Some(s) = colors.iter().find(full).filter(|_| p.colored) {
                Some(Style { bg: s.style.bg, ..Style::default() })
            } else if !o.highlight_line {
                None
            } else if current {
                Some(p.current.style())
            } else if let Some(bg) = stripe {
                Some(p.selected.with_bg(bg).style())
            } else {
                selected.then(|| p.selected.style())
            };
            if let Some(style) = style {
                part.win.fill(x, y, end - x, 1, style);
            }
        }
        let mut row = row + shown as i32;
        for i in 0..o.gap {
            if row >= last {
                break;
            }
            self.draw_gutter(part, row, false, false);
            if i == o.gap - 1 {
                let x = pointer + marker;
                let y = part.row(row);
                let line = o.gap_line.as_deref().unwrap_or("");
                self.pattern(&mut part.win, x, y, part.state.areas.list.inner.w - x - 1, line, p.gap_line);
            }
            row += 1;
        }
        row
    }

    fn marker_for(&self, row: usize, rows: usize, overflow: bool, cut_above: bool) -> &str {
        let [top, middle, bottom] = self.o.marker_multi.as_ref().expect("set by finish");
        match (row, rows) {
            (_, 1) if !overflow => self.o.marker.as_deref().unwrap_or(""),
            (_, 1) => if cut_above { bottom } else { top },
            (0, _) => if cut_above { middle } else { top },
            (r, n) if r == n - 1 && (cut_above || !overflow) => bottom,
            _ => middle,
        }
    }

    // The preview.

    fn draw_preview(&self, canvas: &mut dyn Canvas, s: &Section, now: Instant) {
        let window = self.window();
        let sign = self.preview_sign();
        let mut win = Win { canvas: &mut *canvas, rect: s.inner };
        self.preview.draw(&mut win, window, &self.palette, sign, now);
        let bar = self.scrollbars().1;
        if bar.is_empty() {
            return;
        }
        let (length, start) = self.preview.scrollbar(window, s.inner.h);
        // In the margin next to the border, or in a column of its own.
        let x = s.inner.x + s.inner.w - s.outer.x;
        let mut win = Win { canvas, rect: s.outer };
        for i in 0..length as i32 {
            let y = s.inner.y - s.outer.y + window.header_lines as i32 + start as i32 + i;
            if y < s.inner.y - s.outer.y + s.inner.h {
                win.put(x, y, bar, self.palette.preview_scrollbar.style());
            }
        }
    }

    pub fn preview_sign(&self) -> &str {
        self.o.preview_wrap_sign.as_deref().unwrap_or(self.wrap_sign())
    }

    /// Something on the screen moves by itself.
    pub fn animated(&self) -> bool {
        self.reading && self.shows_info()
    }
}

/// Cuts a message off with two dots.
fn trim_message(s: &str, room: i32) -> Cow<'_, str> {
    if width(s) as i32 <= room {
        return s.into();
    }
    let (n, _) = fit(s, (room - 2).max(0) as usize);
    format!("{}{}", &s[..n], ".".repeat(room.clamp(0, 2) as usize)).into()
}
