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
    pack_color(s.fg) as u128 | (pack_color(s.bg) as u128) << 32 | (s.attr.0 as u128) << 64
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
        match glyph(c) {
            g @ 0x20..=0x7e => out.push(g as u8),
            g => out.extend_from_slice(clusters.text(g, &mut [0; 4]).as_bytes()),
        }
        x += size;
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
        for (i, code) in b"1234579".iter().enumerate() {
            if on & 1 << i != 0 {
                self.push(&[*code]);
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
            (Attr::ITALIC, b"23"),
            (Attr::UNDERLINE, b"24"),
            (Attr::BLINK, b"25"),
            (Attr::REVERSE, b"27"),
            (Attr::STRIKE, b"29"),
        ] {
            if kept & !attr & off.0 != 0 {
                change.push(code);
                kept &= !off.0;
            }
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
