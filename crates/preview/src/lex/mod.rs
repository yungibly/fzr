//! A small line-by-line highlighter. It knows how each language writes
//! comments, strings, numbers and names, not its grammar: enough to read by,
//! at a cost of a few nanoseconds per byte and nothing at start-up.
mod code;
mod config;
mod css;
mod detect;
mod langs;
mod markup;
mod prose;
mod shell;

use crate::theme::{Class, Theme};
use fzr_core::{Span, Style};

pub(crate) use detect::detect;
pub(crate) use langs::Lang;

/// What one level of a file is in the middle of at the start of a line.
/// Each lexer gives `kind` its own meaning; 0 is always "nothing special".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ctx {
    pub kind: u8,
    /// A nesting depth, a count of delimiters or flags.
    pub n: u8,
    /// Hash of a user-chosen terminator, or an indentation.
    pub tag: u32,
    pub nest: Nest,
}

impl Ctx {
    pub fn new(kind: u8, n: u8, tag: u32) -> Self {
        Ctx { kind, n, tag, nest: Nest::default() }
    }
}

/// Code inside strings inside code, over several lines: `${..}` in
/// JavaScript, `$(..)` in shells.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Nest {
    level: u8,
    /// Open brackets in the code at each level.
    depths: [u8; 4],
}

impl Nest {
    /// Enters code within a string. False if there are too many levels.
    fn enter(&mut self) -> bool {
        let Some(depth) = self.depths.get_mut(self.level as usize) else { return false };
        *depth = 0;
        self.level += 1;
        true
    }

    /// Whether this is code within a string.
    fn inside(&self) -> bool {
        self.level > 0
    }

    /// Open brackets in the innermost code.
    fn depth(&self) -> u8 {
        if self.level > 0 { self.depths[self.level as usize - 1] } else { 0 }
    }

    /// Counts an opening bracket.
    fn open(&mut self) {
        if self.level > 0 {
            let depth = &mut self.depths[self.level as usize - 1];
            *depth = depth.saturating_add(1);
        }
    }

    /// Counts a closing bracket. True if it is the one that ends the code, so
    /// that the string around it goes on.
    fn close(&mut self) -> bool {
        if self.level == 0 {
            return false;
        }
        let depth = &mut self.depths[self.level as usize - 1];
        if *depth > 0 {
            *depth -= 1;
            return false;
        }
        self.level -= 1;
        true
    }
}

/// Everything the lexer carries from one line to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct State {
    pub outer: Ctx,
    /// State of the embedded language, such as a code block in Markdown.
    pub inner: Ctx,
    /// Its index in the language table plus one; 0 if there is none.
    pub embedded: u8,
}

/// Which lexer handles a language, with its table.
#[derive(Clone, Copy)]
pub(crate) enum Syntax {
    Code(&'static code::Table),
    Shell(shell::Dialect),
    Make,
    Docker,
    Json,
    Yaml,
    /// TOML and every kind of INI file.
    Ini,
    /// Whether `//` starts a comment and rules nest.
    Css(bool),
    Markup(markup::Flavour),
    Markdown,
    Rst,
    Tex,
    Diff,
}

/// Collects styled ranges of the current line, left to right.
pub(crate) struct Paint<'a> {
    theme: &'a Theme,
    pub spans: Vec<Span>,
    /// Added to every offset, for lexers working on part of a line.
    base: usize,
}

impl<'a> Paint<'a> {
    pub fn new(theme: &'a Theme) -> Self {
        Paint { theme, spans: Vec::new(), base: 0 }
    }

    pub fn put(&mut self, start: usize, end: usize, class: Class) {
        let style = self.theme.style(class);
        if start >= end || style == Style::default() {
            return;
        }
        let (start, end) = ((start + self.base) as u32, (end + self.base) as u32);
        match self.spans.last_mut() {
            Some(s) if s.end == start && s.style == style => s.end = end,
            last => {
                debug_assert!(last.is_none_or(|s| s.end <= start), "spans out of order");
                self.spans.push(Span { start, end, style });
            }
        }
    }

    /// Runs `f` with offsets relative to `by`.
    pub fn shifted<R>(&mut self, by: usize, f: impl FnOnce(&mut Self) -> R) -> R {
        self.base += by;
        let r = f(self);
        self.base -= by;
        r
    }
}

impl Lang {
    /// The state at the top of a file.
    pub fn start(&self) -> State {
        let kind = match self.syntax {
            Syntax::Markdown => prose::START,
            _ => 0,
        };
        State { outer: Ctx { kind, ..Ctx::default() }, ..State::default() }
    }

    /// The likeliest state somewhere in a file.
    pub fn middle(&self) -> State {
        if self.name != "PHP" {
            return State::default();
        }
        let mut state = State::default();
        markup::enter_php(&mut state);
        state
    }

    /// Paints one line, given without its line break.
    pub fn line(&'static self, s: &[u8], state: &mut State, p: &mut Paint) {
        match self.syntax {
            Syntax::Code(code) => code::line(code, s, &mut state.outer, p),
            Syntax::Shell(dialect) => shell::line(s, &mut state.outer, dialect, p),
            Syntax::Make => shell::make(s, state, p),
            Syntax::Docker => shell::docker(s, state, p),
            Syntax::Json => config::json(s, &mut state.outer, p),
            Syntax::Yaml => config::yaml(s, &mut state.outer, p),
            Syntax::Ini => config::ini(s, &mut state.outer, p),
            Syntax::Css(nested) => css::line(s, nested, &mut state.outer, p),
            Syntax::Markup(flavour) => markup::line(s, flavour, state, p),
            Syntax::Markdown => prose::markdown(s, state, p),
            Syntax::Rst => prose::rst(s, &mut state.outer, p),
            Syntax::Tex => prose::tex(s, &mut state.outer, p),
            Syntax::Diff => prose::diff(s, p),
        }
    }
}

/// Paints a line of the language that `state.embedded` names. Should that
/// language embed another in turn, the third one's state does not survive the
/// end of the line, which costs some colour and nothing else.
fn embedded(s: &[u8], state: &mut State, p: &mut Paint) {
    if let Some(lang) = (state.embedded as usize).checked_sub(1).and_then(|i| langs::LANGS.get(i)) {
        let mut inner = State { outer: state.inner, ..State::default() };
        lang.line(s, &mut inner, p);
        state.inner = inner.outer;
    }
}

/// Starts embedding `lang`, or stops if there is none.
fn embed(lang: Option<&'static Lang>, state: &mut State) {
    state.inner = Ctx::default();
    state.embedded = 0;
    if let Some(lang) = lang {
        state.embedded = langs::index(lang) as u8 + 1;
    }
}

// Helpers shared by the lexers.

fn hash(s: &[u8]) -> u32 {
    s.iter().fold(0x811c_9dc5, |h, &b| (h ^ b as u32).wrapping_mul(0x0100_0193))
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

/// Length of the leading run of bytes for which `f` holds.
fn run(s: &[u8], mut f: impl FnMut(u8) -> bool) -> usize {
    s.iter().position(|&b| !f(b)).unwrap_or(s.len())
}

fn blank(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

fn indent(s: &[u8]) -> usize {
    run(s, blank)
}

fn trimmed(s: &[u8]) -> &[u8] {
    s.trim_ascii()
}

/// How far lexers look ahead for a partner that may not be there. Without a
/// limit, a long line full of opening brackets takes time by its square.
const AHEAD: usize = 1 << 10;

fn ahead(s: &[u8]) -> &[u8] {
    &s[..s.len().min(AHEAD)]
}

/// Length of the character that starts at `s[0]`; at least 1, and never
/// ends inside a well-formed character.
fn char_len(s: &[u8]) -> usize {
    1 + run(&s[1..], |b| b & 0xc0 == 0x80)
}

/// Length of the escape sequence at `s[0]`, a backslash.
fn escape_len(s: &[u8]) -> usize {
    let Some(&b) = s.get(1) else { return 1 };
    let hex = |from: usize, max: usize| from + run(&s[from..s.len().min(from + max)], |b| b.is_ascii_hexdigit());
    match b {
        b'x' => hex(2, 2),
        b'u' if s.get(2) == Some(&b'{') => match memchr::memchr(b'}', &s[..s.len().min(12)]) {
            Some(end) => end + 1,
            None => 2,
        },
        b'u' => hex(2, 4),
        b'U' => hex(2, 8),
        b'0'..=b'7' => 1 + run(&s[1..s.len().min(4)], |b| matches!(b, b'0'..=b'7')),
        _ => 1 + char_len(&s[1..]),
    }
}

/// Length of the number at `s[0]`, which is a digit or a point. Takes
/// suffixes and exponents along, but not the dots of a range or method call.
fn number_len(s: &[u8]) -> usize {
    let radix = s[0] == b'0' && s.len() > 1 && matches!(s[1] | 0x20, b'x' | b'b' | b'o');
    let mut i = 0;
    while i < s.len() {
        let b = s[i];
        let next = s.get(i + 1).copied().unwrap_or(0);
        let more = match b {
            // `1.` and `1.f`, but not `1..2` or `1.max(2)`.
            b'.' => {
                let suffix = matches!(next, b'f' | b'F') && !s.get(i + 2).is_some_and(|&b| is_word(b));
                !radix && next != b'.' && (suffix || !(next.is_ascii_alphabetic() || next == b'_'))
            }
            b'+' | b'-' => {
                let exponent = if radix { b'p' } else { b'e' };
                s[i - 1] | 0x20 == exponent && next.is_ascii_digit()
            }
            b'\'' => next.is_ascii_hexdigit() && s[i - 1].is_ascii_hexdigit(),
            _ => b.is_ascii_alphanumeric() || b == b'_',
        };
        if !more {
            break;
        }
        i += 1;
    }
    i.max(1)
}

/// Paints a string that opens at `at` and ends at the next `quote` on this
/// line, with backslash escapes if `escapes`. Returns where it ends.
fn string(s: &[u8], at: usize, escapes: bool, class: Class, p: &mut Paint) -> usize {
    let quote = s[at];
    let end = string_body(s, at, at + 1, quote, escapes, class, p);
    end.unwrap_or(s.len())
}

/// As `string`, but the opening quote is already past: `from` is where to
/// paint from and `i` where to look from. None if the line ends first.
fn string_body(
    s: &[u8],
    mut from: usize,
    mut i: usize,
    quote: u8,
    escapes: bool,
    class: Class,
    p: &mut Paint,
) -> Option<usize> {
    while i < s.len() {
        if s[i] == quote {
            p.put(from, i + 1, class);
            return Some(i + 1);
        }
        if escapes && s[i] == b'\\' {
            let n = escape_len(&s[i..]);
            p.put(from, i, class);
            p.put(i, i + n, Class::Escape);
            i += n;
            from = i;
            continue;
        }
        i += 1;
    }
    p.put(from, s.len(), class);
    None
}

#[cfg(test)]
mod tests;
