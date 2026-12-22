//! ANSI escape sequences in input text. Ported from fzf's src/ansi.go (MIT,
//! Copyright (c) 2013-2026 Junegunn Choi), so that the same input gives the
//! same text and colours. Hyperlinks and underline colours are dropped.
use crate::style::{Attr, Color, Span, Style};

/// Removes escape sequences from `line`, appending the visible bytes to `out`
/// and the resulting colours to `spans` (offsets relative to where `out` was
/// on entry). `state` carries the style across lines, as fzf does.
///
/// A span of no length with [`Attr::FULL_BG`] stands where a sequence asked
/// for the rest of the line to be filled with a background colour.
///
/// One difference from fzf: text keeps its colour when a sequence without
/// effect ends the line, as in `ESC[31mred ESC[K`. fzf forgets it there.
pub fn strip(line: &[u8], state: &mut Style, out: &mut Vec<u8>, spans: &mut Vec<Span>) {
    let base = out.len();
    if find_control(line).is_none() {
        out.extend_from_slice(line);
        LineSpans { first: spans.len(), list: spans }.text(0, line.len() as u32, *state);
        return;
    }
    out.reserve(line.len());
    let mut spans = LineSpans { first: spans.len(), list: spans };
    let mut fill = Color::Default;
    // Where the text shown in `state` began.
    let mut from = 0;
    let mut rest = line;
    while let Some((start, end)) = next_sequence(rest) {
        out.extend_from_slice(&rest[..start]);
        let code = &rest[start..end];
        rest = &rest[end..];
        let at = (out.len() - base) as u32;
        if code == b"\n" {
            spans.text(from, at, *state);
            out.push(b'\n');
            from = at + 1;
            spans.fill(from, std::mem::take(&mut fill));
        } else {
            let new = interpret(code, *state, &mut fill);
            if new != *state {
                spans.text(from, at, *state);
                (*state, from) = (new, at);
            }
        }
    }
    out.extend_from_slice(rest);
    let end = (out.len() - base) as u32;
    spans.text(from, end, *state);
    spans.fill(end, fill);
}

struct LineSpans<'a> {
    list: &'a mut Vec<Span>,
    /// Index of this line's first span.
    first: usize,
}
impl LineSpans<'_> {
    fn text(&mut self, start: u32, end: u32, style: Style) {
        if start == end || style == Style::default() {
            return;
        }
        match self.list[self.first..].last_mut() {
            Some(s) if s.end == start && s.style == style => s.end = end,
            _ => self.list.push(Span { start, end, style }),
        }
    }
    fn fill(&mut self, at: u32, bg: Color) {
        if bg != Color::Default {
            let style = Style { bg, attr: Attr::FULL_BG, ..Style::default() };
            self.list.push(Span { start: at, end: at, style });
        }
    }
}

/// Whether [`strip`] would leave unstyled `text` as it is, for any number of
/// lines at once.
pub fn is_plain(text: &[u8]) -> bool {
    // Written so that the compiler checks many bytes at once.
    text.chunks(4096).all(|c| {
        let hit = |b: u8| (b == 0x1b) as u8 | (b == 0x08) as u8 | (b & 0xfe == 0x0e) as u8;
        c.iter().fold(0, |any, &b| any | hit(b)) == 0
    })
}

/// Position of the first byte that may start or end a sequence.
#[inline]
fn find_control(s: &[u8]) -> Option<usize> {
    const ONES: u64 = u64::MAX / 255;
    let hit = |b: u8| matches!(b, 0x08 | b'\n' | 0x0e | 0x0f | 0x1b);
    let (words, rest) = s.as_chunks::<8>();
    for (i, w) in words.iter().enumerate() {
        let w = u64::from_le_bytes(*w);
        // Exact for the lowest byte below 0x20; bytes above it are looked at.
        if w.wrapping_sub(ONES * 0x20) & !w & (ONES * 0x80) != 0
            && let Some(k) = words[i].iter().position(|&b| hit(b))
        {
            return Some(i * 8 + k);
        }
    }
    rest.iter().position(|&b| hit(b)).map(|k| words.len() * 8 + k)
}

/// The first sequence to remove, equivalent to this expression:
/// `\x1b[\\[()][0-9;:?]*[a-zA-Z@] | \x1b][0-9]+[;:][[:print:]]+(?:\x1b\\|\x07)
/// | \x1b. | [\x0e\x0f] | .\x08 | \n`
fn next_sequence(s: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    loop {
        i += find_control(&s[i..])?;
        match s[i] {
            0x08 if i > 0 && s[i - 1] != b'\n' => return Some((i - last_char_len(&s[..i]), i + 1)),
            0x1b => {
                if let Some(n) = sequence_len(&s[i..]) {
                    return Some((i, i + n));
                }
            }
            b'\n' | 0x0e | 0x0f => return Some((i, i + 1)),
            _ => {}
        }
        i += 1;
    }
}

/// Length of the sequence that `s` starts with; `s[0]` is ESC.
fn sequence_len(s: &[u8]) -> Option<usize> {
    if s.len() > 2 && matches!(s[1], b'\\' | b'[' | b'(' | b')') {
        let params = |b: &u8| matches!(b, b'0'..=b'9' | b';' | b':' | b'?');
        let n = 2 + s[2..].iter().take_while(|b| params(b)).count();
        if s.get(n).is_some_and(|&b| b.is_ascii_alphabetic() || b == b'@') {
            return Some(n + 1);
        }
    }
    if s.len() > 5 && s[1] == b']' {
        let n = 2 + s[2..].iter().take_while(|b| b.is_ascii_digit()).count();
        if n > 2
            && n + 1 < s.len()
            && matches!(s[n], b';' | b':')
            && s[n + 1] >= b' '
            && let Some(end) = osc_end(s, n + 2)
        {
            return Some(end);
        }
    }
    match s.get(1) {
        None | Some(b'\n') => None,
        Some(_) => Some(1 + char_len(&s[1..])),
    }
}

/// End of the operating system command `s`, whose text goes on at `from`.
fn osc_end(s: &[u8], from: usize) -> Option<usize> {
    let i = from + memchr::memchr2(0x07, 0x1b, &s[from..])?;
    if s[i] == 0x07 {
        Some(i + 1)
    } else if s.get(i + 1) == Some(&b'\\') {
        Some(i + 2)
    } else {
        // Some programs end links with a lone ESC.
        (&s[..=i] == b"\x1b]8;;\x1b").then_some(i + 1)
    }
}

/// Bytes in the first character of `s`; 1 if it is not valid UTF-8.
fn char_len(s: &[u8]) -> usize {
    let n = match s[0] {
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => 1,
    };
    if s.get(..n).is_some_and(|c| std::str::from_utf8(c).is_ok()) { n } else { 1 }
}
fn last_char_len(s: &[u8]) -> usize {
    (2..=4.min(s.len())).find(|&n| char_len(&s[s.len() - n..]) == n).unwrap_or(1)
}

/// Takes one parameter off the front of `s`, with the separator behind it.
/// `None` if it is empty or not a number.
#[inline]
fn next_param(s: &mut &[u8]) -> (Option<u32>, u8) {
    let (mut n, mut digits) = (0u32, true);
    for (i, &b) in s.iter().enumerate() {
        match b {
            b'0'..=b'9' => n = n.saturating_mul(10).saturating_add((b - b'0') as u32),
            b';' | b':' => {
                *s = &s[i + 1..];
                return ((digits && i > 0).then_some(n), b);
            }
            _ => digits = false,
        }
    }
    let some = digits && !s.is_empty();
    *s = &[];
    (some.then_some(n), 0)
}

/// The style after `code`. A request to fill the line sets `fill`.
fn interpret(code: &[u8], prev: Style, fill: &mut Color) -> Style {
    let mut s = prev;
    let Some(mut params) = code.strip_prefix(b"\x1b[").and_then(|c| c.strip_suffix(b"m")) else {
        if code.ends_with(b"0K") || code.ends_with(b"[K") {
            *fill = prev.bg;
        }
        return s;
    };

    #[derive(Clone, Copy)]
    enum Target {
        Fg,
        Bg,
        Underline,
    }
    /// How far into `38;5;N` or `38;2;R;G;B` the parameters are.
    enum Expect {
        Code,
        Kind(Target),
        Index(Target),
        Rgb(Target, [u8; 3], usize),
    }
    let set = |s: &mut Style, target, color| match target {
        Target::Fg => s.fg = color,
        Target::Bg => s.bg = color,
        Target::Underline => {}
    };
    let mut expect = Expect::Code;
    let mut any = false;
    while !params.is_empty() {
        let (Some(n), sep) = next_param(&mut params) else { continue };
        any = true;
        expect = match expect {
            Expect::Code => match n {
                38 => Expect::Kind(Target::Fg),
                48 => Expect::Kind(Target::Bg),
                58 => Expect::Kind(Target::Underline),
                4 if sep == b':' => {
                    s.attr = s.attr.without(Attr::UNDERLINE_STYLE);
                    s.attr = match next_param(&mut params).0 {
                        Some(0) => s.attr.without(Attr::UNDERLINE),
                        Some(2) => s.attr | Attr::UNDERLINE | Attr::UNDERLINE_DOUBLE,
                        Some(3) => s.attr | Attr::UNDERLINE | Attr::UNDERLINE_CURLY,
                        Some(4) => s.attr | Attr::UNDERLINE | Attr::UNDERLINE_DOTTED,
                        Some(5) => s.attr | Attr::UNDERLINE | Attr::UNDERLINE_DASHED,
                        _ => s.attr | Attr::UNDERLINE,
                    };
                    Expect::Code
                }
                _ => {
                    apply(&mut s, n);
                    Expect::Code
                }
            },
            Expect::Kind(t) => match n {
                2 => Expect::Rgb(t, [0; 3], 0),
                5 => Expect::Index(t),
                _ => Expect::Code,
            },
            Expect::Index(t) => {
                set(&mut s, t, u8::try_from(n).map_or(Color::Default, Color::Indexed));
                Expect::Code
            }
            Expect::Rgb(t, mut rgb, i) => {
                rgb[i] = n as u8;
                if i < 2 {
                    Expect::Rgb(t, rgb, i + 1)
                } else {
                    set(&mut s, t, Color::Rgb(rgb[0], rgb[1], rgb[2]));
                    Expect::Code
                }
            }
        };
    }
    if !any {
        s = Style::default();
    }
    // A colour that breaks off half way.
    if let Expect::Kind(t) | Expect::Index(t) | Expect::Rgb(t, ..) = expect {
        set(&mut s, t, Color::Default);
    }
    s
}

/// Applies a parameter that stands for itself.
fn apply(s: &mut Style, n: u32) {
    match n {
        0 => *s = Style::default(),
        1 => s.attr = s.attr | Attr::BOLD,
        2 => s.attr = s.attr | Attr::DIM,
        3 => s.attr = s.attr | Attr::ITALIC,
        4 => s.attr = s.attr | Attr::UNDERLINE,
        5 => s.attr = s.attr | Attr::BLINK,
        7 => s.attr = s.attr | Attr::REVERSE,
        9 => s.attr = s.attr | Attr::STRIKE,
        22 => s.attr = s.attr.without(Attr::BOLD | Attr::DIM),
        23 => s.attr = s.attr.without(Attr::ITALIC),
        24 => s.attr = s.attr.without(Attr::UNDERLINE | Attr::UNDERLINE_STYLE),
        25 => s.attr = s.attr.without(Attr::BLINK),
        27 => s.attr = s.attr.without(Attr::REVERSE),
        29 => s.attr = s.attr.without(Attr::STRIKE),
        39 => s.fg = Color::Default,
        49 => s.bg = Color::Default,
        30..=37 => s.fg = Color::Indexed((n - 30) as u8),
        40..=47 => s.bg = Color::Indexed((n - 40) as u8),
        90..=97 => s.fg = Color::Indexed((n - 90 + 8) as u8),
        100..=107 => s.bg = Color::Indexed((n - 100 + 8) as u8),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..][..2], 16).unwrap()).collect()
    }

    fn show(s: &Span) -> String {
        let color = |c| match c {
            Color::Default => -1,
            Color::Indexed(i) => i as i32,
            Color::Rgb(r, g, b) => 1 << 24 | (r as i32) << 16 | (g as i32) << 8 | b as i32,
        };
        let a = s.style.attr;
        let mut attr: String =
            "bdiukrs".chars().zip(0..).filter(|(_, i)| a.0 >> i & 1 == 1).map(|x| x.0).collect();
        if a.0 & Attr::UNDERLINE_STYLE.0 != 0 {
            attr += &((a.0 & Attr::UNDERLINE_STYLE.0) >> 7).to_string();
        }
        if a.has(Attr::FULL_BG) {
            attr += "F";
        }
        format!("{},{},{},{},{attr}", s.start, s.end, color(s.style.fg), color(s.style.bg))
    }

    /// Text and colours that fzf 0.76.0 itself makes of random sequences, with
    /// the one difference that `strip` documents patched into its source.
    /// Each line of the file holds: number in a run of lines that share their
    /// state, input, visible text, spans. Set FZR_GOLDEN_ANSI to another file
    /// of the same format to check more cases.
    #[test]
    fn strips_like_fzf() {
        let file = std::env::var("FZR_GOLDEN_ANSI")
            .unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/ansi.tsv").into());
        let mut state = Style::default();
        let mut checked = 0;
        for line in std::fs::read_to_string(file).unwrap().lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f[0] == "0" {
                state = Style::default();
            }
            let (before, input) = (state, hex(f[1]));
            let (mut out, mut spans) = (b"kept".to_vec(), Vec::new());
            strip(&input, &mut state, &mut out, &mut spans);
            let got = spans.iter().map(show).collect::<Vec<_>>().join(" ");
            let input = String::from_utf8_lossy(&input);
            assert_eq!(out[4..], hex(f[2]), "text of {input:?}");
            assert_eq!(got, f[3], "spans of {input:?} after {before:?}");
            checked += 1;
        }
        assert!(checked > 1000, "only {checked} cases");
    }

    fn all(s: &str) -> (String, Vec<String>) {
        let (mut out, mut spans) = (Vec::new(), Vec::new());
        strip(s.as_bytes(), &mut Style::default(), &mut out, &mut spans);
        (String::from_utf8(out).unwrap(), spans.iter().map(show).collect())
    }

    #[test]
    fn typical_tool_output() {
        // ripgrep with colours
        let (text, spans) = all("\x1b[0m\x1b[35msrc/a.rs\x1b[0m:\x1b[0m\x1b[32m7\x1b[0m:let \x1b[0m\x1b[1m\x1b[31mx\x1b[0m");
        assert_eq!(text, "src/a.rs:7:let x");
        assert_eq!(spans, ["0,8,5,-1,", "9,10,2,-1,", "15,16,1,-1,b"]);
        // a link, as from `ls --hyperlink`
        let (text, spans) = all("\x1b]8;;file:///tmp/x\x1b\\x\x1b]8;;\x1b\\ y");
        assert_eq!((text.as_str(), spans.len()), ("x y", 0));
        // a man page: bold and underline by overstriking
        assert_eq!(all("N\x08NA\x08AM\x08M _\x08f").0, "NAM f");
    }

    #[test]
    fn is_plain_finds_all_that_strip_changes() {
        assert!(is_plain(b"a\tb\r\nc\x00\x7f\xff"));
        for i in [0, 1, 63, 64, 200] {
            for b in [0x08, 0x0e, 0x0f, 0x1b] {
                let mut t = vec![b'x'; 201];
                t[i] = b;
                assert!(!is_plain(&t));
            }
        }
    }
}
