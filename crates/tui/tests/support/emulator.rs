//! A terminal in memory. It panics on anything it does not know, so that no
//! stray output goes unnoticed. Characters are drawn one by one, as xterm
//! does: what combines joins the cell before it, but emoji are never merged.
#![allow(dead_code)]
use fzr_core::{Attr, Color, Style};
use std::collections::BTreeSet;
use unicode_width::UnicodeWidthChar;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    /// Empty in the second half of a wide character.
    pub text: String,
    pub style: Style,
}

#[derive(Clone)]
struct Page {
    rows: Vec<Vec<Cell>>,
    saved: (usize, usize),
}

pub struct Emulator {
    pub columns: usize,
    page: Page,
    /// The main screen while the alternate one is on, and the cursor on it.
    main: Option<(Page, (usize, usize))>,
    pub x: usize,
    pub y: usize,
    pub style: Style,
    /// Private modes that are set. 7 and 25 are at the start.
    pub modes: BTreeSet<u32>,
    /// Lines that scrolled off the top of the main screen.
    pub history: Vec<String>,
    /// What the terminal sends back.
    pub replies: Vec<u8>,
    /// Whether it answers when asked for the cursor position.
    pub answers: bool,
    /// Whether it answers queries for modes. If not, it prints the last byte
    /// of one, like Terminal.app.
    pub knows_modes: bool,
    pub bells: usize,
    pub bytes: usize,
    pending: Vec<u8>,
}

fn blank(style: Style) -> Cell {
    Cell { text: " ".into(), style: Style { bg: style.bg, ..Style::default() } }
}

impl Emulator {
    pub fn new(columns: usize, rows: usize) -> Self {
        let rows = vec![vec![blank(Style::default()); columns]; rows];
        Emulator {
            columns,
            page: Page { rows, saved: (0, 0) },
            main: None,
            x: 0,
            y: 0,
            style: Style::default(),
            modes: BTreeSet::from([7, 25]),
            history: Vec::new(),
            replies: Vec::new(),
            answers: true,
            knows_modes: true,
            bells: 0,
            bytes: 0,
            pending: Vec::new(),
        }
    }

    pub fn height(&self) -> usize {
        self.page.rows.len()
    }
    pub fn alternate(&self) -> bool {
        self.main.is_some()
    }
    pub fn cell(&self, x: usize, y: usize) -> &Cell {
        &self.page.rows[y][x]
    }
    pub fn row(&self, y: usize) -> String {
        let text: String = self.page.rows[y].iter().map(|c| c.text.as_str()).collect();
        text.trim_end().to_owned()
    }
    /// All rows without the empty ones at the end.
    pub fn text(&self) -> Vec<String> {
        let mut rows: Vec<String> = (0..self.height()).map(|y| self.row(y)).collect();
        while rows.last().is_some_and(String::is_empty) {
            rows.pop();
        }
        rows
    }

    /// Does not reflow lines. When the cursor would be cut off at the bottom,
    /// the content moves up instead.
    pub fn resize(&mut self, columns: usize, height: usize) {
        while self.height() > height {
            if self.y + 1 == self.height() {
                self.scroll_off();
                self.y -= 1;
            } else {
                self.page.rows.pop();
            }
        }
        self.page.rows.resize(height, vec![]);
        for row in &mut self.page.rows {
            row.resize(columns, blank(Style::default()));
        }
        if let Some((main, _)) = &mut self.main {
            main.rows.resize(height, vec![]);
            main.rows.iter_mut().for_each(|r| r.resize(columns, blank(Style::default())));
        }
        self.columns = columns;
        self.x = self.x.min(columns - 1);
    }

    pub fn feed(&mut self, bytes: &[u8]) {
        self.bytes += bytes.len();
        self.pending.extend_from_slice(bytes);
        let pending = std::mem::take(&mut self.pending);
        let mut at = 0;
        while at < pending.len() {
            match self.step(&pending[at..]) {
                0 => break,
                n => at += n,
            }
        }
        self.pending = pending[at..].to_vec();
    }

    /// Whether everything so far was complete.
    pub fn is_settled(&self) -> bool {
        self.pending.is_empty()
    }

    fn scroll_off(&mut self) {
        let row = self.page.rows.remove(0);
        if self.main.is_none() {
            let text: String = row.iter().map(|c| c.text.as_str()).collect();
            self.history.push(text.trim_end().to_owned());
        }
    }

    /// Handles one character or sequence and returns its size, 0 if it is not
    /// complete.
    fn step(&mut self, b: &[u8]) -> usize {
        match b[0] {
            7 => self.bells += 1,
            8 => self.x = self.x.min(self.columns - 1).saturating_sub(1),
            b'\r' => self.x = 0,
            b'\n' if self.y + 1 == self.height() => {
                self.scroll_off();
                self.page.rows.push(vec![blank(self.style); self.columns]);
            }
            b'\n' => self.y += 1,
            0x1b => return self.escape(b),
            c if c < 32 || c == 127 => panic!("control character {c}"),
            _ => {
                let size = match b[0] {
                    0..=0x7f => 1,
                    0xc0..=0xdf => 2,
                    0xe0..=0xef => 3,
                    _ => 4,
                };
                if b.len() < size {
                    return 0;
                }
                self.print(std::str::from_utf8(&b[..size]).expect("UTF-8").chars().next().unwrap());
                return size;
            }
        }
        1
    }

    fn print(&mut self, c: char) {
        let width = c.width().unwrap_or_else(|| panic!("control character {c:?}"));
        if width == 0 {
            let mut x = self.x.min(self.columns) - 1;
            if self.page.rows[self.y][x].text.is_empty() {
                x -= 1;
            }
            self.page.rows[self.y][x].text.push(c);
            return;
        }
        if self.x + width > self.columns {
            if !self.modes.contains(&7) {
                return; // as tmux and alacritty do
            }
            self.x = 0;
            self.step(b"\n");
        }
        for i in 0..width {
            self.set(self.x + i, Cell { text: String::new(), style: self.style });
        }
        self.page.rows[self.y][self.x].text.push(c);
        self.x += width;
        if self.x == self.columns && !self.modes.contains(&7) {
            self.x -= 1;
        }
    }

    /// Overwriting half of a wide character blanks the other half.
    fn set(&mut self, x: usize, cell: Cell) {
        let row = &mut self.page.rows[self.y];
        if row[x].text.is_empty() && x > 0 {
            row[x - 1].text = " ".into();
        }
        if x + 1 < row.len() && row[x + 1].text.is_empty() {
            row[x + 1].text = " ".into();
        }
        row[x] = cell;
    }

    fn erase(&mut self, from: usize, to: usize) {
        for x in from..to {
            self.set(x, blank(self.style));
        }
    }

    fn escape(&mut self, b: &[u8]) -> usize {
        match b.get(1) {
            None => return 0,
            Some(b'7') => self.page.saved = (self.x, self.y),
            Some(b'8') => (self.x, self.y) = self.page.saved,
            Some(b'[') => {
                let Some(end) = b[2..].iter().position(|c| (0x40..0x7f).contains(c)) else { return 0 };
                let params = std::str::from_utf8(&b[2..2 + end]).unwrap();
                self.csi(params, b[2 + end] as char);
                return end + 3;
            }
            Some(c) => panic!("escape {:?}", *c as char),
        }
        2
    }

    fn csi(&mut self, params: &str, end: char) {
        let sequence = format!("{params}{end}");
        if let Some(mode) = params.strip_prefix('?') {
            if let Some(mode) = mode.strip_suffix('$').filter(|_| end == 'p') {
                match self.knows_modes {
                    true => {
                        let state = if self.modes.contains(&mode.parse().unwrap()) { 1 } else { 2 };
                        self.replies.extend(format!("\x1b[?{mode};{state}$y").bytes());
                    }
                    false => self.print('p'),
                }
                return;
            }
            return self.mode(mode.parse().unwrap(), end);
        }
        if end == 'm' {
            return self.sgr(params);
        }
        let numbers: Vec<usize> = params.split(';').map(|n| n.parse().unwrap_or(0)).collect();
        let n = numbers[0].max(1);
        let (columns, height) = (self.columns, self.height());
        self.x = self.x.min(columns - 1);
        match end {
            'A' => self.y = self.y.saturating_sub(n),
            'B' => self.y = (self.y + n).min(height - 1),
            'C' => self.x = (self.x + n).min(columns - 1),
            'D' => self.x = self.x.saturating_sub(n),
            'G' => self.x = (n - 1).min(columns - 1),
            'H' => {
                self.y = (n - 1).min(height - 1);
                self.x = (numbers.get(1).map_or(1, |&n| n.max(1)) - 1).min(columns - 1);
            }
            'K' if params.is_empty() => self.erase(self.x, columns),
            'J' if params.is_empty() => {
                let y = self.y;
                self.erase(self.x, columns);
                for below in y + 1..height {
                    self.y = below;
                    self.erase(0, columns);
                }
                self.y = y;
            }
            'n' if params == "6" => {
                if self.answers {
                    self.replies.extend(format!("\x1b[{};{}R", self.y + 1, self.x + 1).bytes());
                }
            }
            _ => panic!("unknown sequence CSI {sequence}"),
        }
    }

    fn mode(&mut self, mode: u32, end: char) {
        let on = match end {
            'h' => true,
            'l' => false,
            _ => panic!("unknown sequence CSI ?{mode}{end}"),
        };
        assert!([7, 25, 1000, 1002, 1006, 1049, 2004, 2026].contains(&mode), "unknown mode {mode}");
        if on {
            assert!(self.modes.insert(mode) || mode != 1049, "the alternate screen is on already");
        } else {
            self.modes.remove(&mode);
        }
        match (mode, on) {
            (1049, true) => {
                let empty = vec![vec![blank(Style::default()); self.columns]; self.height()];
                let main = std::mem::replace(&mut self.page, Page { rows: empty, saved: (0, 0) });
                self.main = Some((main, (self.x, self.y)));
            }
            (1049, false) => {
                if let Some((page, cursor)) = self.main.take() {
                    self.page = page;
                    (self.x, self.y) = cursor;
                }
            }
            _ => {}
        }
    }

    fn sgr(&mut self, params: &str) {
        let mut codes = params.split(';');
        let s = &mut self.style;
        while let Some(code) = codes.next() {
            let mut color = |basic: Option<u8>| match basic {
                Some(n) => Color::Indexed(n),
                None => {
                    let kind = codes.next();
                    let mut n = || codes.next().unwrap().parse::<u8>().unwrap();
                    match kind {
                        Some("5") => Color::Indexed(n()),
                        Some("2") => Color::Rgb(n(), n(), n()),
                        _ => panic!("SGR {params}"),
                    }
                }
            };
            const STYLES: Attr = Attr(Attr::UNDERLINE.0 | Attr::UNDERLINE_STYLE.0);
            let (on, off) = match code {
                "" | "0" => {
                    *s = Style::default();
                    continue;
                }
                "1" => (Attr::BOLD, Attr::NONE),
                "2" => (Attr::DIM, Attr::NONE),
                "3" => (Attr::ITALIC, Attr::NONE),
                "4" => (Attr::UNDERLINE, STYLES),
                "4:2" => (Attr::UNDERLINE | Attr::UNDERLINE_DOUBLE, STYLES),
                "4:3" => (Attr::UNDERLINE | Attr::UNDERLINE_CURLY, STYLES),
                "4:4" => (Attr::UNDERLINE | Attr::UNDERLINE_DOTTED, STYLES),
                "4:5" => (Attr::UNDERLINE | Attr::UNDERLINE_DASHED, STYLES),
                "5" => (Attr::BLINK, Attr::NONE),
                "7" => (Attr::REVERSE, Attr::NONE),
                "9" => (Attr::STRIKE, Attr::NONE),
                "22" => (Attr::NONE, Attr::BOLD | Attr::DIM),
                "23" => (Attr::NONE, Attr::ITALIC),
                "24" => (Attr::NONE, STYLES),
                "25" => (Attr::NONE, Attr::BLINK),
                "27" => (Attr::NONE, Attr::REVERSE),
                "29" => (Attr::NONE, Attr::STRIKE),
                _ => {
                    let n: u8 = code.parse().unwrap_or_else(|_| panic!("SGR {params}"));
                    match n {
                        30..=37 => s.fg = color(Some(n - 30)),
                        90..=97 => s.fg = color(Some(n - 82)),
                        40..=47 => s.bg = color(Some(n - 40)),
                        100..=107 => s.bg = color(Some(n - 92)),
                        38 => s.fg = color(None),
                        48 => s.bg = color(None),
                        39 => s.fg = Color::Default,
                        49 => s.bg = Color::Default,
                        _ => panic!("SGR {params}"),
                    }
                    continue;
                }
            };
            s.attr = s.attr.without(off) | on;
        }
    }
}
