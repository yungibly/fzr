//! From raw bytes to text that is safe to print.
use crate::doc::Line;
use crate::theme::{Class, Theme, overlay};
use fzr_core::{Span, Style, ansi};
use std::fmt::Write;
use unicode_width::UnicodeWidthChar;

/// Builds lines, reusing its buffers so that each line costs two exact
/// allocations.
pub(crate) struct Builder {
    tabstop: usize,
    special: Style,
    text: String,
    spans: Vec<Span>,
}

impl Builder {
    pub fn new(tabstop: usize, theme: &Theme) -> Self {
        Builder {
            tabstop: tabstop.max(1),
            special: theme.style(Class::Special),
            text: String::new(),
            spans: Vec::new(),
        }
    }

    /// `styles` covers `raw`; `more` is added at the end.
    pub fn line(&mut self, raw: &[u8], styles: &[Span], more: Option<(&str, Style)>) -> Line {
        self.text.clear();
        self.spans.clear();
        if !self.simple(raw, styles) {
            self.careful(raw, styles);
        }
        if let Some((text, style)) = more {
            self.push(text, style);
        } else if let Some(fill) = styles.last().filter(|s| s.start == s.end) {
            let end = self.text.len() as u32;
            self.spans.push(Span { start: end, end, style: fill.style });
        }
        Line { text: self.text.as_str().into(), spans: self.spans.as_slice().into() }
    }

    /// Handles printable ASCII after any indentation, which is nearly every
    /// line there is. Offsets move by a constant, so spans are only shifted.
    fn simple(&mut self, raw: &[u8], styles: &[Span]) -> bool {
        let mut column = 0;
        let mut lead = 0;
        for &b in raw {
            match b {
                b'\t' => column += self.tabstop - column % self.tabstop,
                b' ' => column += 1,
                _ => break,
            }
            lead += 1;
        }
        let rest = &raw[lead..];
        // No early exit: the compiler turns this into wide comparisons.
        if !rest.iter().fold(true, |ok, &b| ok & (b.wrapping_sub(b' ') < 0x5f)) {
            return false;
        }
        let Ok(rest) = std::str::from_utf8(rest) else { return false };
        self.text.extend(std::iter::repeat_n(' ', column));
        self.text.push_str(rest);
        let at = |raw: u32| if raw as usize <= lead { None } else { Some(raw as usize - lead + column) };
        for s in styles.iter().filter(|s| s.start < s.end) {
            if let Some(end) = at(s.end) {
                let start = at(s.start).unwrap_or(column);
                self.spans.push(Span { start: start as u32, end: end as u32, style: s.style });
            }
        }
        true
    }

    fn careful(&mut self, raw: &[u8], styles: &[Span]) {
        let mut styles = styles.iter().peekable();
        let mut style_at = |at: usize| {
            while styles.next_if(|s| s.end as usize <= at).is_some() {}
            match styles.peek() {
                Some(s) if s.start as usize <= at => s.style,
                _ => Style::default(),
            }
        };
        let mut at = 0;
        let mut column = 0;
        for chunk in raw.utf8_chunks() {
            for c in chunk.valid().chars() {
                let style = style_at(at);
                at += c.len_utf8();
                if c == '\t' {
                    let n = self.tabstop - column % self.tabstop;
                    column += n;
                    for _ in 0..n {
                        self.push(" ", style);
                    }
                } else if let Some(shown) = stand_in(c) {
                    column += shown.len();
                    self.push(&shown, overlay(style, self.special));
                } else {
                    column += c.width().unwrap_or(0);
                    self.push(c.encode_utf8(&mut [0; 4]), style);
                }
            }
            if !chunk.invalid().is_empty() {
                let style = overlay(style_at(at), self.special);
                self.push("\u{fffd}", style);
                at += chunk.invalid().len();
                column += 1;
            }
        }
    }

    fn push(&mut self, text: &str, style: Style) {
        let start = self.text.len() as u32;
        self.text.push_str(text);
        let end = self.text.len() as u32;
        if style == Style::default() {
            return;
        }
        match self.spans.last_mut() {
            Some(s) if s.end == start && s.style == style => s.end = end,
            _ => self.spans.push(Span { start, end, style }),
        }
    }
}

/// What to print instead of a character that would act on the terminal:
/// controls, and the marks that reorder or end lines of text.
fn stand_in(c: char) -> Option<String> {
    match c {
        '\0'..='\x1f' | '\x7f' => Some(format!("^{}", (c as u8 ^ 0x40) as char)),
        '\u{80}'..='\u{9f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => {
            let mut s = String::new();
            let _ = write!(s, "<{:x}>", c as u32);
            Some(s)
        }
        _ => None,
    }
}

/// Lays `style` over the whole of `line`.
pub(crate) fn mark(line: &mut Line, style: Style) {
    if style == Style::default() {
        return;
    }
    let mut spans = Vec::with_capacity(line.spans.len() * 2 + 1);
    let mut at = 0;
    for s in line.spans.drain(..) {
        if at < s.start {
            spans.push(Span { start: at, end: s.start, style });
        }
        at = s.end;
        let fill = s.start == s.end;
        spans.push(Span { style: if fill { s.style } else { overlay(s.style, style) }, ..s });
    }
    if (at as usize) < line.text.len() {
        spans.push(Span { start: at, end: line.text.len() as u32, style });
    }
    line.spans = spans;
}

/// Reads the colours in `raw` and builds a line from what is left.
pub(crate) struct AnsiReader {
    text: Vec<u8>,
    spans: Vec<Span>,
}

impl AnsiReader {
    pub fn new() -> Self {
        AnsiReader { text: Vec::new(), spans: Vec::new() }
    }

    /// `carry` is the style in force at the start and, afterwards, the end.
    pub fn read(&mut self, raw: &[u8], carry: &mut Style) -> (&[u8], &[Span]) {
        self.text.clear();
        self.spans.clear();
        ansi::strip(raw, carry, &mut self.text, &mut self.spans);
        (&self.text, &self.spans)
    }
}

/// Lines from the output of a command, with its colours. `carry` takes the
/// style from one call to the next; start with the default. A line must not
/// be split between calls.
pub fn ansi_lines(output: &[u8], tabstop: usize, theme: &Theme, carry: &mut Style) -> Vec<Line> {
    let mut builder = Builder::new(tabstop, theme);
    let mut reader = AnsiReader::new();
    let body = output.strip_suffix(b"\n").unwrap_or(output);
    if output.is_empty() {
        return Vec::new();
    }
    body.split(|&b| b == b'\n')
        .map(|raw| {
            let (text, spans) = reader.read(raw.strip_suffix(b"\r").unwrap_or(raw), carry);
            builder.line(text, spans, None)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fzr_core::{Attr, Color};

    fn plain(raw: &[u8]) -> String {
        Builder::new(4, &Theme::plain()).line(raw, &[], None).text
    }

    fn style(n: u8) -> Style {
        Style { fg: Color::Indexed(n), ..Style::default() }
    }

    #[test]
    fn tabs_stop_at_columns_not_bytes() {
        assert_eq!(plain(b"\tx"), "    x");
        assert_eq!(plain(b"  \tx"), "    x");
        assert_eq!(plain(b"a\tb"), "a   b");
        assert_eq!(plain("\u{4f60}\tb".as_bytes()), "\u{4f60}  b");
        assert_eq!(plain("e\u{301}\tb".as_bytes()), "e\u{301}   b");
    }

    #[test]
    fn nothing_acts_on_the_terminal() {
        assert_eq!(plain(b"a\x1b[31mb"), "a^[[31mb");
        assert_eq!(plain(b"\x07\x08\x7f\0"), "^G^H^?^@");
        assert_eq!(plain(b"a\rb"), "a^Mb");
        // U+009B is a CSI to terminals that honour C1 controls.
        assert_eq!(plain("\u{9b}31m".as_bytes()), "<9b>31m");
        assert_eq!(plain("\u{202e}x".as_bytes()), "<202e>x");
        // A bare 0x9b is not UTF-8 at all.
        assert_eq!(plain(b"\x9b31m"), "\u{fffd}31m");
        assert_eq!(plain(b"caf\xe9 \xf0\x9f"), "caf\u{fffd} \u{fffd}");
    }

    #[test]
    fn spans_follow_the_text() {
        let raw = "\tab\t\u{e9}\u{1b}z".as_bytes();
        // "ab" is bytes 1..3, the accented letter 4..6, ESC 6, z 7.
        let spans = [
            Span { start: 0, end: 3, style: style(1) },
            Span { start: 4, end: 8, style: style(2) },
        ];
        let mut theme = Theme::plain();
        theme.set(Class::Special, Style { attr: Attr::DIM, ..Style::default() });
        let line = Builder::new(4, &theme).line(raw, &spans, None);
        assert_eq!(line.text, "    ab  \u{e9}^[z");
        let seen: Vec<_> = line
            .spans
            .iter()
            .map(|s| (&line.text[s.start as usize..s.end as usize], s.style))
            .collect();
        let dim = Style { attr: Attr::DIM, ..style(2) };
        assert_eq!(seen, [("    ab", style(1)), ("\u{e9}", style(2)), ("^[", dim), ("z", style(2))]);
    }

    #[test]
    fn both_paths_agree() {
        // The accent forces the careful path; without it the simple one runs.
        let spans = |shift| {
            vec![
                Span { start: 0, end: 4 + shift, style: style(1) },
                Span { start: 4 + shift, end: 6 + shift, style: style(2) },
            ]
        };
        let mut b = Builder::new(8, &Theme::plain());
        let simple = b.line(b"\t  if x {}", &spans(0), None);
        let careful = b.line("\t  if x {}\u{e9}".as_bytes(), &spans(0), None);
        assert_eq!(simple.text, careful.text.trim_end_matches('\u{e9}'));
        let visible = |l: &Line| -> Vec<_> {
            (8..l.text.len().min(18))
                .map(|i| l.spans.iter().find(|s| (s.start..s.end).contains(&(i as u32))).map(|s| s.style))
                .collect()
        };
        assert_eq!(visible(&simple)[2..], visible(&careful)[2..]);
    }

    #[test]
    fn marking_covers_gaps_and_keeps_colours() {
        let mut line = Line {
            text: "let x".into(),
            spans: vec![Span { start: 0, end: 3, style: style(5) }],
        };
        let under = Style { attr: Attr::UNDERLINE, ..Style::default() };
        mark(&mut line, under);
        assert_eq!(line.spans.len(), 2);
        assert_eq!(line.spans[0].style, Style { attr: Attr::UNDERLINE, ..style(5) });
        assert_eq!((line.spans[1].start, line.spans[1].end, line.spans[1].style), (3, 5, under));
    }

    #[test]
    fn command_output_splits_into_lines() {
        let mut carry = Style::default();
        let texts = |b: &[u8], carry: &mut Style| -> Vec<String> {
            ansi_lines(b, 4, &Theme::plain(), carry).into_iter().map(|l| l.text).collect()
        };
        assert_eq!(texts(b"", &mut carry), [""; 0]);
        assert_eq!(texts(b"a\r\n\nb", &mut carry), ["a", "", "b"]);
        assert_eq!(texts(b"\n", &mut carry), [""]);
    }
}
