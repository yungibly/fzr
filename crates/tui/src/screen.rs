//! The drawing area as cells, and the shortest way from one frame to the next.
use crate::color::Colors;
use crate::text;
use fzr_core::{Attr, Color, Style};
use std::collections::HashMap;

/// A cell packed so that rows compare as plain memory, from the low bits up:
/// glyph 32, foreground 32, background 32, attributes 16, columns 16.
///
/// The glyph is a character, or `CLUSTER` plus an index into `Clusters`. The
/// second half of a wide character has glyph 0 and 0 columns.
type Cell = u128;

const CLUSTER: u32 = 1 << 31;
const BLANK: Cell = cell(b' ' as u32, 0, 1);
/// Differs from every cell that can be drawn.
const UNKNOWN: Cell = Cell::MAX;
/// Attributes that show on a space.
const VISIBLE_ON_SPACE: u16 = Attr::UNDERLINE.0 | Attr::REVERSE.0 | Attr::STRIKE.0;
/// Everything about underlines.
const UNDERLINES: u16 = Attr::UNDERLINE.0 | Attr::UNDERLINE_STYLE.0;

const fn cell(glyph: u32, style: u128, columns: u16) -> Cell {
    glyph as u128 | style << 32 | (columns as u128) << 112
}
const fn glyph(c: Cell) -> u32 {
    c as u32
}
const fn columns(c: Cell) -> u16 {
    (c >> 112) as u16
}
/// Foreground, background and attributes, as in the cell but shifted down.
const fn style_bits(c: Cell) -> u128 {
    c >> 32 & ((1 << 80) - 1)
}
const fn attr_bits(style: u128) -> u16 {
    (style >> 64) as u16
}

fn pack_color(c: Color) -> u32 {
    match c {
        Color::Default => 0,
        Color::Indexed(n) => 1 << 24 | n as u32,
        Color::Rgb(r, g, b) => 2 << 24 | (r as u32) << 16 | (g as u32) << 8 | b as u32,
    }
}
fn pack_style(s: Style) -> u128 {
    let mut attr = s.attr.0 & !Attr::FULL_BG.0;
    if !s.attr.has(Attr::UNDERLINE) {
        attr &= !UNDERLINES;
    }
    pack_color(s.fg) as u128 | (pack_color(s.bg) as u128) << 32 | (attr as u128) << 64
}
/// The style of a space, without what does not show on one.
fn on_space(style: u128) -> u128 {
    if attr_bits(style) & VISIBLE_ON_SPACE != 0 { style } else { style & (u32::MAX as u128) << 32 }
}

#[derive(Default)]
struct Clusters {
    texts: Vec<Box<str>>,
    index: HashMap<Box<str>, u32>,
}

impl Clusters {
    /// When there are more, they are forgotten and the screen is redrawn.
    const LIMIT: usize = 1 << 14;

    fn intern(&mut self, text: &str) -> u32 {
        let mut chars = text.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            return c as u32;
        }
        if let Some(&i) = self.index.get(text) {
            return CLUSTER | i;
        }
        let i = self.texts.len() as u32;
        self.texts.push(text.into());
        self.index.insert(text.into(), i);
        CLUSTER | i
    }

    fn text<'a>(&'a self, glyph: u32, buf: &'a mut [u8; 4]) -> &'a str {
        match glyph & CLUSTER {
            0 => char::from_u32(glyph).unwrap_or(' ').encode_utf8(buf),
            _ => &self.texts[(glyph & !CLUSTER) as usize],
        }
    }
}

pub(crate) struct Screen {
    pub colors: Colors,
    width: u16,
    height: u16,
    /// What the terminal shows, and what it should show.
    shown: Vec<Cell>,
    next: Vec<Cell>,
    clusters: Clusters,
    cursor: Option<(u16, u16)>,
    pub term: State,
}

/// What is known about the terminal between two frames.
pub(crate) struct State {
    /// Row of the cursor in the area. It can be just below it.
    pub y: u16,
    /// None if not known.
    pub x: Option<u16>,
    /// None if not known.
    pub cursor_visible: Option<bool>,
    /// Rows count from the top of the terminal, so that `\e[y;xH` works.
    pub absolute: bool,
    style: u128,
}

/// A screen to draw on. It starts out blank; what stays the same as in the
/// previous frame costs no output.
pub struct Frame<'a> {
    screen: &'a mut Screen,
}

impl Screen {
    pub fn new(colors: Colors) -> Self {
        Screen {
            colors,
            width: 0,
            height: 0,
            shown: Vec::new(),
            next: Vec::new(),
            clusters: Clusters::default(),
            cursor: None,
            term: State { y: 0, x: None, cursor_visible: None, absolute: false, style: 0 },
        }
    }

    pub fn size(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    /// The terminal shows an empty area of this size.
    pub fn blank(&mut self, width: u16, height: u16) {
        self.reset(width, height, BLANK);
    }

    /// The terminal shows something else in this area.
    pub fn unknown(&mut self, width: u16, height: u16) {
        self.reset(width, height, UNKNOWN);
    }

    fn reset(&mut self, width: u16, height: u16, with: Cell) {
        (self.width, self.height) = (width, height);
        self.shown.clear();
        self.shown.resize(width as usize * height as usize, with);
        self.next.resize(self.shown.len(), BLANK);
    }

    /// Adds blank rows to the end, or takes rows from it.
    pub fn set_height(&mut self, height: u16) {
        self.height = height;
        self.shown.resize(self.width as usize * height as usize, BLANK);
        self.next.resize(self.shown.len(), BLANK);
    }

    pub fn frame(&mut self) -> Frame<'_> {
        if self.clusters.texts.len() > Clusters::LIMIT {
            self.clusters = Clusters::default();
            self.shown.fill(UNKNOWN);
        }
        self.next.fill(BLANK);
        self.cursor = None;
        Frame { screen: self }
    }

    /// Appends what turns the last frame into this one. Returns whether that
    /// takes more than moving the cursor.
    pub fn render(&mut self, out: &mut Vec<u8>) -> bool {
        let start = out.len();
        let w = self.width as usize;
        if w > 0 {
            let rows = self.shown.chunks_exact(w).zip(self.next.chunks_exact(w));
            for (y, (shown, next)) in rows.enumerate() {
                if shown != next {
                    render_row(y as u16, shown, next, &self.clusters, &mut self.term, out);
                }
            }
        }
        self.term.set_style(0, out);
        let drawn = out.len() > start;
        std::mem::swap(&mut self.shown, &mut self.next);
        if let Some((x, y)) = self.cursor {
            self.term.move_to(x, y, out);
        }
        drawn
    }

    pub fn wants_cursor(&self) -> bool {
        self.cursor.is_some()
    }
}

fn render_row(y: u16, shown: &[Cell], next: &[Cell], clusters: &Clusters, term: &mut State, out: &mut Vec<u8>) {
    let w = next.len();
    let end = w - next.iter().rev().take_while(|&&c| c == BLANK).count();
    // Erasing to the end of the line beats writing more than a few spaces.
    let stale = shown[end..].iter().position(|&c| c != BLANK).map(|i| end + i);
    let last = shown.iter().rposition(|&c| c != BLANK).map_or(0, |i| i + 1);
    let mut erase = stale.filter(|&from| last - from > 3);
    let mut stop = if erase.is_some() { end } else { w };

    let mut redraw = false;
    let mut x = 0;
    while x < stop {
        let c = next[x];
        let size = columns(c).max(1) as usize;
        if c == shown[x] && !redraw || columns(c) == 0 {
            x += size;
            continue;
        }
        term.move_over(x as u16, y, next, out);
        let style = style_bits(c);
        let blank = glyph(c) == ' ' as u32;
        // Moving on to a space rarely needs a new style: only the background
        // of one shows.
        if !(blank && on_space(term.style) == style) {
            term.set_style(style, out);
        }
        // Terminals disagree on how wide emoji and clusters are. Whatever this
        // one does, both cells get painted and what follows ends up in place.
        let unsure = glyph(c) & CLUSTER != 0 || glyph(c) >= 0x1f000;
        if unsure && size == 2 {
            out.extend_from_slice(b"  ");
            term.x = Some((x + 2) as u16).filter(|&x| x < w as u16);
            term.move_to(x as u16, y, out);
        }
        x += size;
        match glyph(c) {
            g @ 0x20..=0x7e => out.push(g as u8),
            g if g & CLUSTER != 0 && size == 1 && x == w => {
                // Without automatic wrapping, the cursor does not move past
                // the last column, and marks would join the column before it.
                out.extend_from_slice(b"\x1b[?7h");
                out.extend_from_slice(clusters.text(g, &mut [0; 4]).as_bytes());
                out.extend_from_slice(b"\x1b[?7l");
            }
            g => out.extend_from_slice(clusters.text(g, &mut [0; 4]).as_bytes()),
        }
        if unsure {
            redraw = true;
            if end < w {
                (stop, erase) = (end, Some(end));
            }
        }
        // With automatic wrapping off, the cursor stays in the last column.
        term.x = if unsure || x == w { None } else { Some(x as u16) };
    }
    if let Some(from) = erase {
        if (term.y, term.x) != (y, Some(end as u16)) {
            term.move_to(from as u16, y, out);
        }
        term.set_style(0, out);
        out.extend_from_slice(b"\x1b[K");
    }
}

impl State {
    /// `move_to` within a row, by writing the cells between if that is shorter.
    fn move_over(&mut self, x: u16, y: u16, row: &[Cell], out: &mut Vec<u8>) {
        if self.y == y
            && let Some(from) = self.x
            && from < x
            && x - from <= 4
        {
            let between = &row[from as usize..x as usize];
            let same = |&c: &Cell| {
                (0x20..0x7f).contains(&glyph(c)) && (style_bits(c) == self.style)
                    || glyph(c) == ' ' as u32 && on_space(self.style) == style_bits(c)
            };
            if between.iter().all(same) {
                out.extend(between.iter().map(|&c| glyph(c) as u8));
                self.x = Some(x);
                return;
            }
        }
        self.move_to(x, y, out);
    }

    pub fn move_to(&mut self, x: u16, y: u16, out: &mut Vec<u8>) {
        if self.y != y {
            if self.absolute {
                if y == self.y + 1 && x == 0 {
                    out.extend_from_slice(b"\r\n");
                } else if x == 0 {
                    csi(out, &[y as u32 + 1], b'H');
                } else {
                    csi(out, &[y as u32 + 1, x as u32 + 1], b'H');
                }
                (self.x, self.y) = (Some(x), y);
                return;
            }
            // Relative, as the area may have moved on the screen.
            let (n, direction) = if y > self.y { (y - self.y, b'B') } else { (self.y - y, b'A') };
            csi(out, &[n as u32], direction);
            self.y = y;
        }
        match self.x {
            Some(from) if from == x => {}
            _ if x == 0 => out.push(b'\r'),
            Some(from) if from == x + 1 => out.push(8),
            Some(from) if from < x && digits(x - from) < digits(x + 1) => csi(out, &[(x - from) as u32], b'C'),
            _ => csi(out, &[x as u32 + 1], b'G'),
        }
        self.x = Some(x);
    }

    pub fn set_style(&mut self, to: u128, out: &mut Vec<u8>) {
        if to != self.style {
            sgr(self.style, to, out);
            self.style = to;
        }
    }

    /// Forgets the style, and sets the default one.
    pub fn clear_style(&mut self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"\x1b[m");
        self.style = 0;
    }
}

fn digits(n: u16) -> u32 {
    n.checked_ilog10().unwrap_or(0)
}

/// `\e[1;2X`. A single 1 is the default and left out.
pub(crate) fn csi(out: &mut Vec<u8>, params: &[u32], end: u8) {
    out.extend_from_slice(b"\x1b[");
    if params != [1] {
        for (i, &n) in params.iter().enumerate() {
            if i > 0 {
                out.push(b';');
            }
            decimal(out, n);
        }
    }
    out.push(end);
}

fn decimal(out: &mut Vec<u8>, mut n: u32) {
    let mut buf = [0; 10];
    let mut at = buf.len();
    loop {
        at -= 1;
        buf[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[at..]);
}

/// Parameters of one SGR sequence, without the introducer.
struct Codes {
    buf: [u8; 80],
    len: usize,
}

impl Codes {
    fn push(&mut self, code: &[u8]) {
        if self.len > 0 {
            self.buf[self.len] = b';';
            self.len += 1;
        }
        self.buf[self.len..self.len + code.len()].copy_from_slice(code);
        self.len += code.len();
    }

    fn number(&mut self, n: u8) {
        let (mut buf, mut at) = ([0; 3], 3);
        let mut n = n;
        loop {
            at -= 1;
            buf[at] = b'0' + n % 10;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        self.push(&buf[at..]);
    }

    /// `base` is 30 for the foreground and 40 for the background.
    fn color(&mut self, color: u32, base: u8) {
        let n = color as u8;
        match color >> 24 {
            0 => self.number(base + 9),
            1 if n < 8 => self.number(base + n),
            1 if n < 16 => self.number(base + 60 + n - 8),
            1 => {
                self.number(base + 8);
                self.push(b"5");
                self.number(n);
            }
            _ => {
                self.number(base + 8);
                self.push(b"2");
                self.number((color >> 16) as u8);
                self.number((color >> 8) as u8);
                self.number(n);
            }
        }
    }

    fn attrs(&mut self, on: u16) {
        let underline: &[u8] = match on >> 7 & 7 {
            1 => b"4:2",
            2 => b"4:3",
            3 => b"4:4",
            4 => b"4:5",
            _ => b"4",
        };
        for (i, code) in [b"1", b"2", b"3", underline, b"5", b"7", b"9"].into_iter().enumerate() {
            if on & 1 << i != 0 {
                self.push(code);
            }
        }
    }
}

/// Switches between two packed styles: from where it is or from a reset,
/// whichever is shorter.
fn sgr(from: u128, to: u128, out: &mut Vec<u8>) {
    let parts = |s: u128| (s as u32, (s >> 32) as u32, attr_bits(s));
    let ((fg0, bg0, attr0), (fg, bg, attr)) = (parts(from), parts(to));

    let mut reset = Codes { buf: [0; 80], len: 0 };
    if to != 0 {
        if from != 0 {
            reset.push(b"0");
        }
        reset.attrs(attr);
        if fg != 0 {
            reset.color(fg, 30);
        }
        if bg != 0 {
            reset.color(bg, 40);
        }
    }

    let mut change = Codes { buf: [0; 80], len: 0 };
    if from != 0 && to != 0 {
        let mut kept = attr0;
        const INTENSITY: u16 = Attr::BOLD.0 | Attr::DIM.0;
        if attr0 & !attr & INTENSITY != 0 {
            change.push(b"22");
            kept &= !INTENSITY;
        }
        for (off, code) in [
            (Attr::ITALIC.0, b"23"),
            (UNDERLINES, b"24"),
            (Attr::BLINK.0, b"25"),
            (Attr::REVERSE.0, b"27"),
            (Attr::STRIKE.0, b"29"),
        ] {
            if kept & off != 0 && attr & off == 0 {
                change.push(code);
                kept &= !off;
            }
        }
        // One kind of underline replaces another.
        if (kept ^ attr) & UNDERLINES != 0 {
            kept &= !UNDERLINES;
        }
        change.attrs(attr & !kept);
        if fg != fg0 {
            change.color(fg, 30);
        }
        if bg != bg0 {
            change.color(bg, 40);
        }
    }
    let best = if change.len > 0 && change.len < reset.len { change } else { reset };
    out.extend_from_slice(b"\x1b[");
    out.extend_from_slice(&best.buf[..best.len]);
    out.push(b'm');
}

impl Frame<'_> {
    /// Columns and rows.
    pub fn size(&self) -> (u16, u16) {
        self.screen.size()
    }

    /// Draws `text` from column `x`, up to but not including `max_x`, and
    /// returns the column after it. A wide character that does not fit is left
    /// out.
    ///
    /// Line breaks show as `␊` and `␍` and tabs as a space; other control
    /// characters are left out.
    pub fn put(&mut self, x: u16, y: u16, max_x: u16, text: &str, style: Style) -> u16 {
        let s = &mut *self.screen;
        let max_x = max_x.min(s.width);
        if y >= s.height || x >= max_x {
            return x;
        }
        let base = pack_style(s.colors.adapt(style));
        let space = cell(' ' as u32, on_space(base), 1);
        let base = cell(0, base, 1);
        let row = &mut s.next[y as usize * s.width as usize..][..s.width as usize];
        let mut x = x as usize;
        let max_x = max_x as usize;
        cut_wide(row, x);

        let bytes = text.as_bytes();
        let mut at = 0;
        loop {
            let room = max_x - x;
            let n = bytes[at..].iter().take(room).take_while(|&&b| text::is_plain(b)).count();
            for (cell, &b) in row[x..x + n].iter_mut().zip(&bytes[at..at + n]) {
                *cell = if b == b' ' { space } else { base | b as u128 };
            }
            (x, at) = (x + n, at + n);
            // Something may still combine with the last character.
            let Some(&next) = bytes.get(at) else { break };
            if x == max_x && next < 0xcc {
                break;
            }
            let mut full = false;
            for c in text::clusters(&text[at..]) {
                if text::is_plain(c.text.as_bytes()[0]) && c.text.len() == 1 {
                    break;
                }
                let first = c.text.chars().next().unwrap_or(' ');
                match (c.width, first) {
                    (_, '\t') if x < max_x => row[x] = space,
                    (_, '\n' | '\r') if x < max_x => {
                        let symbol = if first == '\n' { '␊' } else { '␍' };
                        row[x] = base | symbol as u128 | (Attr::DIM.0 as u128) << 96;
                    }
                    (0, _) => {
                        if text::combines(first) {
                            s.clusters.combine(row, x, c.text);
                        }
                        at += c.text.len();
                        continue;
                    }
                    (n, _) if x + n <= max_x => {
                        let glyph = s.clusters.intern(c.text);
                        row[x] = base & !(0xffff << 112) | glyph as u128 | (n as u128) << 112;
                        if n == 2 {
                            row[x + 1] = row[x] & !(u32::MAX as u128) & !(0xffff << 112);
                        }
                    }
                    _ => {
                        full = true;
                        break;
                    }
                }
                x += c.width;
                at += c.text.len();
            }
            if full || at == bytes.len() {
                break;
            }
        }
        // The last cell may have been the first half of a wide character.
        if x < row.len() && columns(row[x]) == 0 && columns(row[x - 1]) != 2 {
            row[x] = cell(' ' as u32, on_space(style_bits(row[x])), 1);
        }
        x as u16
    }

    /// Fills a rectangle with spaces.
    pub fn fill(&mut self, x: u16, y: u16, w: u16, h: u16, style: Style) {
        let s = &mut *self.screen;
        let space = cell(' ' as u32, on_space(pack_style(s.colors.adapt(style))), 1);
        let (left, right) = (x.min(s.width) as usize, x.saturating_add(w).min(s.width) as usize);
        let (top, bottom) = (y.min(s.height) as usize, y.saturating_add(h).min(s.height) as usize);
        if left == right {
            return;
        }
        for row in s.next.chunks_exact_mut(s.width as usize).take(bottom).skip(top) {
            cut_wide(row, left);
            cut_wide(row, right);
            row[left..right].fill(space);
        }
    }

    /// Where to leave the cursor. It is hidden unless this is called.
    pub fn cursor(&mut self, at: Option<(u16, u16)>) {
        let (w, h) = self.size();
        self.screen.cursor = at.filter(|&(_, y)| y < h && w > 0).map(|(x, y)| (x.min(w - 1), y));
    }
}

impl Clusters {
    /// Adds combining characters to whatever is in the cell before `x`.
    fn combine(&mut self, row: &mut [Cell], x: usize, marks: &str) {
        let Some(mut at) = x.checked_sub(1) else { return };
        if columns(row[at]) == 0 && at > 0 {
            at -= 1;
        }
        let mut text = self.text(glyph(row[at]), &mut [0; 4]).to_owned();
        text.push_str(marks);
        if text.len() <= 64 {
            row[at] = row[at] & !(u32::MAX as u128) | self.intern(&text) as u128;
        }
    }
}

/// Makes both halves of a wide character spaces if it would otherwise be cut
/// in two at `x`.
fn cut_wide(row: &mut [Cell], x: usize) {
    if x > 0 && x < row.len() && columns(row[x]) == 0 {
        let space = cell(' ' as u32, on_space(style_bits(row[x])), 1);
        row[x - 1..=x].fill(space);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emulator::Emulator;

    /// Pseudo-random numbers, the same in every run.
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % n
        }
        fn pick<T: Copy>(&mut self, from: &[T]) -> T {
            from[self.below(from.len())]
        }
        fn style(&mut self) -> Style {
            let colors = [
                Color::Default,
                Color::Default,
                Color::Indexed(1),
                Color::Indexed(12),
                Color::Indexed(200),
                Color::Rgb(1, 20, 255),
            ];
            let attr = match self.below(3) {
                0 => Attr::NONE,
                1 => self.pick(&[Attr::BOLD, Attr::DIM, Attr::REVERSE, Attr::UNDERLINE | Attr::UNDERLINE_CURLY]),
                _ => Attr(self.below(5 << 7) as u16),
            };
            Style { fg: self.pick(&colors), bg: self.pick(&colors), attr }
        }
    }

    fn check(screen: &Screen, term: &Emulator, top: usize, context: &str) {
        for y in 0..screen.height as usize {
            for x in 0..screen.width as usize {
                let want = screen.shown[y * screen.width as usize + x];
                let got = term.cell(x, y + top);
                let text = screen.clusters.text(glyph(want), &mut [0; 4]).to_owned();
                // The emulator never merges characters into one emoji, so the
                // second half may show another part of it, or nothing.
                let same = match columns(want) {
                    0 => {
                        let whole = screen.shown[y * screen.width as usize + x - 1];
                        let whole = screen.clusters.text(glyph(whole), &mut [0; 4]).to_owned();
                        got.text == " " || whole.contains(&got.text)
                    }
                    _ if glyph(want) & CLUSTER != 0 => got.text.chars().next() == text.chars().next(),
                    _ => got.text == text,
                };
                assert!(same, "{context}: {x},{y} shows {:?}, not {text:?}", got.text);
                let mut style = pack_style(got.style);
                if text == " " {
                    style = on_space(style);
                }
                assert_eq!(style, style_bits(want), "{context}: style of {text:?} at {x},{y}");
            }
        }
        let (x, y) = screen.cursor.map_or((0, 0), |(x, y)| (x as usize, y as usize));
        assert!(screen.cursor.is_none() || (term.x, term.y) == (x, y + top), "{context}: cursor");
        assert_eq!(term.style, Style::default(), "{context}");
    }

    /// Random frames look the same whether drawn from the previous one or from
    /// nothing.
    #[test]
    fn a_terminal_ends_up_showing_each_frame() {
        let texts = [
            "a", "x y", "hello world", "  indented", "                ", "한국어", "日", "e\u{301}te\u{301}", "👍🏽ok", "🇫🇷",
            "👨\u{200d}👩\u{200d}👧 family", "❤\u{fe0f}", "😀", "│ ", "──────", "\u{301}", "tab\there", "line\nbreak", "┌", "",
        ];
        for seed in 0..60 {
            let mut rng = Rng(seed);
            let (w, h) = (1 + rng.below(40) as u16, 1 + rng.below(12) as u16);
            let absolute = seed % 2 == 0;
            let top = if absolute { 0 } else { 3 };
            let mut term = Emulator::new(w as usize, h as usize + top);
            term.feed(b"\x1b[?7l");
            term.y = top;
            let mut screen = Screen::new(Colors::True);
            screen.blank(w, h);
            (screen.term.absolute, screen.term.x) = (absolute, Some(0));
            let mut ops: Vec<(u16, u16, u16, &str, Style)> = Vec::new();
            for step in 0..60 {
                // Most of a frame is like the last one.
                match rng.below(8) {
                    0 => ops.clear(),
                    1 if !ops.is_empty() => _ = ops.remove(rng.below(ops.len())),
                    _ => {}
                }
                for _ in 0..rng.below(4) {
                    let (x, y) = (rng.below(w as usize + 1) as u16, rng.below(h as usize + 1) as u16);
                    let max = if rng.below(2) == 0 { u16::MAX } else { x + rng.below(9) as u16 };
                    ops.push((x, y, max, rng.pick(&texts), rng.style()));
                }
                let mut frame = screen.frame();
                for &(x, y, max, text, style) in &ops {
                    if text.is_empty() {
                        frame.fill(x, y, max.saturating_sub(x), 2, style);
                        continue;
                    }
                    let end = frame.put(x, y, max, text, style);
                    assert!(end == x || end <= max.min(w));
                }
                if rng.below(4) > 0 {
                    frame.cursor(Some((rng.below(w as usize + 3) as u16, rng.below(h as usize) as u16)));
                }
                let mut out = Vec::new();
                screen.render(&mut out);
                term.feed(&out);
                check(&screen, &term, top, &format!("seed {seed}, step {step}, {:?}", String::from_utf8_lossy(&out)));

                // The same frame again takes nothing.
                screen.next.copy_from_slice(&screen.shown);
                out.clear();
                assert!(!screen.render(&mut out) && out.is_empty());
            }
        }
    }

    fn draw(screen: &mut Screen, f: impl FnOnce(&mut Frame)) -> String {
        f(&mut screen.frame());
        let mut out = Vec::new();
        screen.render(&mut out);
        String::from_utf8(out).unwrap()
    }
    fn screen(w: u16, h: u16) -> Screen {
        let mut s = Screen::new(Colors::True);
        s.blank(w, h);
        s.term.x = Some(0);
        s
    }
    fn fg(n: u8) -> Style {
        Style { fg: Color::Indexed(n), ..Style::default() }
    }

    #[test]
    fn writes_little() {
        let mut s = screen(40, 3);
        let plain = Style::default();
        assert_eq!(draw(&mut s, |f| _ = f.put(0, 0, 40, "hello world", plain)), "hello world");
        assert_eq!(draw(&mut s, |f| _ = f.put(0, 0, 40, "hello there", plain)), "\x1b[7Gthere");
        // One character changes in the middle of a word.
        assert_eq!(draw(&mut s, |f| _ = f.put(0, 0, 40, "hello whole", plain)), "\x1b[7Gwhol");
        assert_eq!(draw(&mut s, |f| _ = f.put(0, 0, 40, "hello", plain)), "\x1b[7G\x1b[K");
        // Only the colour that changes is set, and spaces do not need one.
        let two = |f: &mut Frame| {
            let x = f.put(0, 1, 40, "ab ", fg(1));
            f.put(x, 1, 40, "cd", fg(200));
        };
        assert_eq!(draw(&mut s, two), "\r\x1b[K\x1b[B\x1b[31mab \x1b[38;5;200mcd\x1b[m");
        assert_eq!(draw(&mut s, two), "");
    }

    #[test]
    fn styles_switch_by_the_shorter_way() {
        let to = |a: Style, b: Style| {
            let mut out = Vec::new();
            sgr(pack_style(a), pack_style(b), &mut out);
            String::from_utf8(out).unwrap().replace('\x1b', "")
        };
        let s = |fg, bg, attr| Style { fg, bg, attr };
        let (none, red, sky) = (Color::Default, Color::Indexed(9), Color::Rgb(1, 2, 3));
        assert_eq!(to(s(none, none, Attr::NONE), s(red, none, Attr::BOLD)), "[1;91m");
        assert_eq!(to(s(red, sky, Attr::BOLD), s(none, sky, Attr::BOLD)), "[39m");
        assert_eq!(to(s(red, sky, Attr::BOLD), s(red, sky, Attr::DIM)), "[22;2m");
        assert_eq!(to(s(red, sky, Attr::BOLD), s(none, none, Attr::BOLD)), "[0;1m");
        assert_eq!(to(s(red, sky, Attr::UNDERLINE), s(red, sky, Attr::UNDERLINE | Attr::UNDERLINE_CURLY)), "[4:3m");
        assert_eq!(to(s(red, sky, Attr::UNDERLINE | Attr::UNDERLINE_CURLY), s(red, sky, Attr::ITALIC)), "[24;3m");
        assert_eq!(to(s(red, sky, Attr::BOLD), Style::default()), "[m");
    }

    fn row(s: &Screen, y: u16) -> String {
        let cells = &s.shown[y as usize * s.width as usize..][..s.width as usize];
        cells.iter().filter(|&&c| columns(c) > 0).map(|&c| s.clusters.text(glyph(c), &mut [0; 4]).to_owned()).collect()
    }

    #[test]
    fn text_lands_in_cells() {
        let plain = Style::default();
        let mut s = screen(6, 1);
        let mut put = |x, max, text: &str| {
            let mut end = 0;
            draw(&mut s, |f| {
                f.fill(0, 0, 6, 1, plain);
                f.put(0, 0, 6, "......", plain);
                end = f.put(x, 0, max, text, plain);
            });
            (row(&s, 0), end)
        };
        assert_eq!(put(1, 6, "ab"), (".ab...".into(), 3));
        assert_eq!(put(1, 3, "abc"), (".ab...".into(), 3));
        assert_eq!(put(1, 9, "abcdefgh"), (".abcde".into(), 6));
        assert_eq!(put(0, 3, "한글"), ("한....".into(), 2)); // the second one does not fit
        assert_eq!(put(5, 6, "한"), ("......".into(), 5));
        assert_eq!(put(0, 1, "e\u{301}x"), ("e\u{301}.....".into(), 1));
        assert_eq!(put(0, 6, "a\x1b\x07\u{202e}b"), ("ab....".into(), 2));
        assert_eq!(put(0, 6, "a\nb\rc\td"), ("a␊b␍c ".into(), 6));
        assert_eq!(put(6, 9, "a"), ("......".into(), 6));
        assert_eq!(put(4, 2, "a"), ("......".into(), 4));
    }

    #[test]
    fn halves_of_wide_characters_do_not_stay() {
        let plain = Style::default();
        let mut s = screen(6, 1);
        let mut over = |f: &dyn Fn(&mut Frame)| {
            draw(&mut s, |frame| {
                frame.put(0, 0, 6, "한국어", plain);
                f(frame);
            });
            row(&s, 0)
        };
        assert_eq!(over(&|f| _ = f.put(1, 0, 6, "x", plain)), " x국어");
        assert_eq!(over(&|f| _ = f.put(2, 0, 6, "x", plain)), "한x 어");
        assert_eq!(over(&|f| _ = f.put(1, 0, 6, "日", plain)), " 日 어");
        assert_eq!(over(&|f| f.fill(1, 0, 2, 1, fg(1))), "    어");
        // Marks join what an earlier call drew.
        assert_eq!(over(&|f| _ = f.put(2, 0, 6, "\u{301}", plain)), "한\u{301}국어");
    }

    #[test]
    fn forgetting_clusters_redraws_everything() {
        let mut s = screen(8, 1);
        for i in 0..Clusters::LIMIT as u32 + 2 {
            let base = char::from_u32(0x4e00 + i % 0x5000).unwrap();
            let text = format!("{base}{}", if i < 0x3000 { '\u{301}' } else { '\u{302}' });
            draw(&mut s, |f| _ = f.put(0, 0, 8, &text, Style::default()));
            assert_eq!(row(&s, 0).trim_end(), text);
        }
        assert!(s.clusters.texts.len() < 10);
    }
}
