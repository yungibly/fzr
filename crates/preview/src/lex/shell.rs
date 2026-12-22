//! Shell scripts, and the files that hold shell commands: makefiles and
//! Dockerfiles.
use super::{Ctx, Nest, Paint, State, ahead, blank, escape_len, hash, indent, is_word, run, string_body, trimmed};
use crate::theme::Class;
use memchr::{memchr, memmem};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Dialect {
    Shell,
    /// A recipe: `$(name)` is a variable, and `$$` starts the shell's own.
    Make,
    Fish,
}

const SINGLE: u8 = 1;
const DOUBLE: u8 = 2;
/// Until a line that is the word with hash `Ctx::tag`.
const HERE: u8 = 3;
/// The previous line ended in a backslash, in the middle of a command.
const ARGUMENTS: u8 = 4;
/// Inside the parentheses of `name=(..)`.
const ARRAY: u8 = 5;

/// Flags in `Ctx::n` for `HERE`.
const TABS: u8 = 1;
const LITERAL: u8 = 2;

/// Keywords after which a command may follow, and those after which not.
const OPENERS: &[&[u8]] =
    &[b"if", b"then", b"else", b"elif", b"while", b"until", b"do", b"time", b"!", b"{", b"coproc"];
const KEYWORDS: &[&[u8]] = &[
    b"fi", b"done", b"esac", b"for", b"case", b"select", b"in", b"}", b"[[", b"]]", b"return", b"break",
    b"continue", b"exit", b"local", b"export", b"declare", b"typeset", b"readonly", b"unset", b"shift",
    b"source", b".", b"set", b"trap", b"eval", b"exec", b"alias", b"setopt", b"unsetopt", b"autoload",
];

/// The same for fish, where they differ.
const FISH_OPENERS: &[&[u8]] =
    &[b"if", b"else", b"while", b"begin", b"and", b"or", b"not", b"command", b"builtin", b"time", b"exec"];
const FISH_KEYWORDS: &[&[u8]] =
    &[b"end", b"for", b"in", b"switch", b"case", b"return", b"break", b"continue", b"exit", b"set", b"source"];

pub(super) fn line(s: &[u8], ctx: &mut Ctx, dialect: Dialect, p: &mut Paint) {
    let mut nest = ctx.nest;
    tokens(s, ctx, &mut nest, dialect, p);
    ctx.nest = nest;
}

/// `nest` is that of `ctx`, which is overwritten a few times on the way.
fn tokens(s: &[u8], ctx: &mut Ctx, nest: &mut Nest, dialect: Dialect, p: &mut Paint) {
    let mut i = 0;
    let mut command = ctx.kind == 0;
    let fish = dialect == Dialect::Fish;
    match ctx.kind {
        SINGLE => match string_body(s, 0, 0, b'\'', fish, Class::String, p) {
            Some(end) => i = end,
            None => return,
        },
        DOUBLE => match double(s, 0, 0, dialect, Some(nest), p) {
            Some((end, inside)) => (i, command) = (end, inside),
            None => return,
        },
        HERE => {
            let body = if ctx.n & TABS != 0 { s.trim_ascii_start() } else { s };
            if !body.is_empty() && hash(body.trim_ascii_end()) == ctx.tag {
                p.put(s.len() - body.len(), s.len(), Class::Escape);
                *ctx = Ctx::default();
            } else {
                here(s, ctx.n & LITERAL != 0, dialect, p);
            }
            return;
        }
        _ => {}
    }
    let mut pending = None;
    // Whether `in` is a keyword here, and the next word a function's name.
    let mut looping = false;
    let mut casing = false;
    let mut naming = false;
    // Until its closing parenthesis, `name=(..)` holds no commands.
    let mut array = ctx.kind == ARRAY;
    let mut parens = array as i32;
    let mut test = false;
    let (openers, keywords) =
        if fish { (FISH_OPENERS, FISH_KEYWORDS) } else { (OPENERS, KEYWORDS) };
    *ctx = Ctx::default();
    while i < s.len() {
        let b = s[i];
        let next = s.get(i + 1).copied().unwrap_or(0);
        match b {
            _ if b.is_ascii_whitespace() => i += 1,
            b'#' if i == 0 || blank(s[i - 1]) || matches!(s[i - 1], b';' | b'(' | b')') => {
                p.put(i, s.len(), Class::Comment);
                break;
            }
            b'\'' => {
                command = false;
                match string_body(s, i, i + 1, b'\'', fish, Class::String, p) {
                    Some(end) => i = end,
                    None => {
                        ctx.kind = SINGLE;
                        return;
                    }
                }
            }
            b'"' => match double(s, i, i + 1, dialect, Some(nest), p) {
                Some((end, inside)) => (i, command) = (end, inside),
                None => {
                    ctx.kind = DOUBLE;
                    return;
                }
            },
            b')' if nest.close() => {
                p.put(i, i + 1, Class::Variable);
                match double(s, i + 1, i + 1, dialect, Some(nest), p) {
                    Some((end, inside)) => (i, command) = (end, inside),
                    None => {
                        ctx.kind = DOUBLE;
                        return;
                    }
                }
            }
            b'$' if next == b'\'' => {
                command = false;
                match string_body(s, i, i + 2, b'\'', true, Class::String, p) {
                    Some(end) => i = end,
                    None => {
                        ctx.kind = SINGLE;
                        return;
                    }
                }
            }
            b'$' if next == b'(' && dialect != Dialect::Make => {
                // `$((..))` holds arithmetic, not a command.
                command = s.get(i + 2) != Some(&b'(');
                let n = if command { 1 } else { 2 };
                parens += n;
                (0..n).for_each(|_| nest.open());
                i += 1 + n as usize;
            }
            b'(' if next == b'(' => {
                parens += 2;
                (0..2).for_each(|_| nest.open());
                command = false;
                i += 2;
            }
            // `2>&1`
            b'&' if i > 0 && matches!(s[i - 1], b'>' | b'<') => i += 1,
            b'$' => {
                let n = variable_len(&s[i..], dialect);
                p.put(i, i + n, if n > 1 { Class::Variable } else { Class::Text });
                i += n;
                command = false;
            }
            b'\\' => {
                i += 1;
                if i < s.len() {
                    let n = super::char_len(&s[i..]);
                    p.put(i - 1, i + n, Class::Escape);
                    i += n;
                    command = false;
                }
            }
            b'<' if next == b'<' => {
                let mut at = i + 2;
                if s.get(at) == Some(&b'<') {
                    i += 3;
                    continue;
                }
                let tabs = s.get(at) == Some(&b'-');
                at += tabs as usize;
                at += indent(&s[at..]);
                let quote = s.get(at).copied().filter(|b| matches!(b, b'"' | b'\'' | b'\\'));
                at += quote.is_some() as usize;
                let word = run(&s[at..], |b| !b.is_ascii_whitespace() && !matches!(b, b'"' | b'\'' | b'>' | b'|' | b';' | b'&' | b')' | b'<' | b'('));
                // `1 << 2` inside arithmetic is a shift.
                if word == 0 || s[at].is_ascii_digit() || s[at] == b'$' {
                    i += 2;
                    continue;
                }
                let end = at + word + quote.is_some_and(|q| s.get(at + word) == Some(&q)) as usize;
                p.put(i, end, Class::Escape);
                let n = if tabs { TABS } else { 0 } | if quote.is_some() { LITERAL } else { 0 };
                pending.get_or_insert(Ctx::new(HERE, n, hash(&s[at..at + word])));
                i = end;
            }
            b'>' | b'<' => {
                i += 1;
                command = false;
            }
            b'|' | b'&' | b';' | b'(' | b')' | b'`' => {
                match b {
                    b'(' => {
                        parens += 1;
                        nest.open();
                    }
                    b')' => parens = (parens - 1).max(0),
                    b';' => test = false,
                    _ => {}
                }
                array &= parens > 0;
                command = !test && !array;
                looping = false;
                i += 1;
            }
            _ => {
                let end = i + run(&s[i..], |b| {
                    !b.is_ascii_whitespace()
                        && !matches!(b, b'|' | b'&' | b';' | b'(' | b')' | b'<' | b'>' | b'"' | b'\'' | b'$' | b'\\' | b'`' | b'=')
                });
                let end = end.max(i + 1);
                let w = &s[i..end];
                let after = s.get(end).copied().unwrap_or(0);
                let name = run(w, is_word);
                let assigns = after == b'='
                    && name > 0
                    && !w[0].is_ascii_digit()
                    && (name == w.len() || matches!(w[name], b'[' | b'+'));
                if naming {
                    p.put(i, end, Class::Function);
                    naming = false;
                    command = !fish;
                    i = end;
                    continue;
                }
                if assigns {
                    p.put(i, i + name, Class::Variable);
                    i = end + 1;
                    if s.get(i) == Some(&b'(') {
                        array = true;
                        parens += 1;
                        nest.open();
                        command = false;
                        i += 1;
                        continue;
                    }
                    // The value may be a word that looks like a command.
                    if s.get(i).is_some_and(|&b| !blank(b) && !matches!(b, b'"' | b'\'' | b'$' | b'(' | b'`' | b';')) {
                        i += run(&s[i..], |b| {
                            !b.is_ascii_whitespace() && !matches!(b, b'"' | b'\'' | b'$' | b'`' | b';' | b')' | b'|' | b'&' | b'\\')
                        });
                    }
                    continue;
                }
                if matches!(after, b'<' | b'>') && w.iter().all(u8::is_ascii_digit) {
                    // `2>file`
                    p.put(i, end, Class::Number);
                } else if command {
                    if w == b"function" {
                        p.put(i, end, Class::Keyword);
                        naming = true;
                    } else if openers.contains(&w) {
                        p.put(i, end, Class::Keyword);
                    } else if keywords.contains(&w) {
                        p.put(i, end, Class::Keyword);
                        looping = matches!(w, b"for" | b"case" | b"select");
                        casing = w == b"case";
                        test = w == b"[[";
                        command = w == b"in";
                    } else {
                        command = false;
                        // In `"$(..)"`, a parenthesis with more after it ends
                        // the command rather than a pattern.
                        let ends = |n: usize| nest.inside() && nest.depth() == 0 && !matches!(s.get(i + n), None | Some(b' '));
                        if parens == 0
                            && let Some(n) = pattern_len(&s[i..]).filter(|&n| !ends(n))
                        {
                            i += n;
                            command = true;
                            continue;
                        }
                        p.put(i, end, Class::Function);
                    }
                } else if looping && w == b"in" {
                    p.put(i, end, Class::Keyword);
                    looping = false;
                    let pattern = end + indent(&s[end..]);
                    if casing && let Some(n) = pattern_len(&s[pattern..]) {
                        i = pattern + n;
                        command = true;
                        continue;
                    }
                } else if test && w == b"]]" {
                    p.put(i, end, Class::Keyword);
                    test = false;
                } else if w[0] == b'-' && w.len() > 1 {
                    p.put(i, end, Class::Attribute);
                } else if w.iter().all(u8::is_ascii_digit) {
                    p.put(i, end, Class::Number);
                }
                i = end;
                if s.get(i) == Some(&b'=') {
                    i += 1;
                }
            }
        }
    }
    if let Some(here) = pending {
        *ctx = here;
    } else if array {
        ctx.kind = ARRAY;
    } else if s.ends_with(b"\\") && !s.ends_with(b"\\\\") {
        ctx.kind = if command { 0 } else { ARGUMENTS };
    }
}

/// Length of the patterns `a|b)` of a case at the start of `s`.
fn pattern_len(s: &[u8]) -> Option<usize> {
    let mut last = b'|';
    for (i, &b) in ahead(s).iter().enumerate() {
        match b {
            b')' => return Some(i + 1),
            b'(' | b';' | b'&' | b'<' | b'>' | b'"' | b'\'' | b'`' => return None,
            _ if blank(b) => {}
            // Words apart from each other make a command.
            _ if i > 0 && blank(s[i - 1]) && last != b'|' && b != b'|' => return None,
            _ => last = b,
        }
    }
    None
}

/// The inside of a double-quoted string from `i`, painted from `from`.
/// Returns where to go on and whether that is after a `$(` which does not
/// end on this line: `nest` has been told. None if the string goes on.
fn double(
    s: &[u8],
    mut from: usize,
    mut i: usize,
    dialect: Dialect,
    mut nest: Option<&mut Nest>,
    p: &mut Paint,
) -> Option<(usize, bool)> {
    while i < s.len() {
        let (n, class) = match s[i] {
            b'"' => {
                p.put(from, i + 1, Class::String);
                return Some((i + 1, false));
            }
            b'$' if dialect != Dialect::Make
                && s[i..].starts_with(b"$(")
                && balanced(&s[i..], b'(', b')').is_none()
                && nest.as_mut().is_some_and(|nest| nest.enter()) =>
            {
                p.put(from, i, Class::String);
                p.put(i, i + 2, Class::Variable);
                return Some((i + 2, true));
            }
            b'\\' => (escape_len(&s[i..]).min(2), Class::Escape),
            b'$' => (variable_len(&s[i..], dialect), Class::Variable),
            _ => (1, Class::String),
        };
        if n > 1 {
            p.put(from, i, Class::String);
            p.put(i, i + n, class);
            from = i + n;
        }
        i += n;
    }
    p.put(from, s.len(), Class::String);
    None
}

fn here(s: &[u8], literal: bool, dialect: Dialect, p: &mut Paint) {
    let mut from = 0;
    if !literal {
        for i in memchr::memchr_iter(b'$', s) {
            let n = if i < from { 1 } else { variable_len(&s[i..], dialect) };
            if n > 1 {
                p.put(from, i, Class::String);
                p.put(i, i + n, Class::Variable);
                from = i + n;
            }
        }
    }
    p.put(from, s.len(), Class::String);
}

/// Length of the expansion at `s[0]`, a dollar sign; 1 if there is none.
fn variable_len(s: &[u8], dialect: Dialect) -> usize {
    let make = dialect == Dialect::Make;
    match s.get(1) {
        Some(b'{') => balanced(s, b'{', b'}').unwrap_or(s.len()),
        Some(b'(') => balanced(s, b'(', b')').unwrap_or(s.len()),
        Some(b'$') if make => 1 + variable_len(&s[1..], Dialect::Shell),
        Some(b'@' | b'<' | b'^' | b'*' | b'?' | b'%' | b'+' | b'|') if make => 2,
        Some(b'@' | b'#' | b'?' | b'$' | b'!' | b'*' | b'-' | b'0'..=b'9') => 2,
        Some(&b) if is_word(b) => 1 + if make { 1 } else { run(&s[1..], is_word) },
        _ => 1,
    }
}

/// Length of `$(..)` or `${..}` at `s[0]`, if it ends on this line.
fn balanced(s: &[u8], open: u8, close: u8) -> Option<usize> {
    let mut depth = 0;
    for (i, &b) in s.iter().enumerate().skip(1) {
        if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

// `State::outer.kind` in makefiles.
/// The previous line of a rule or an assignment ended in a backslash.
const CONTINUED: u8 = 1;
/// So did a recipe line.
const RECIPE: u8 = 2;
/// Between `define` and `endef`.
const DEFINE: u8 = 3;

pub(super) fn make(s: &[u8], state: &mut State, p: &mut Paint) {
    let continued = s.ends_with(b"\\") && !s.ends_with(b"\\\\");
    let was = state.outer.kind;
    if was == RECIPE || (was != CONTINUED && s.starts_with(b"\t")) {
        let lead = indent(s);
        let signs = if was == RECIPE { 0 } else { run(&s[lead..], |b| matches!(b, b'@' | b'-' | b'+')) };
        p.put(lead, lead + signs, Class::Marker);
        let body = lead + signs;
        p.shifted(body, |p| line(&s[body..], &mut state.inner, Dialect::Make, p));
        state.outer.kind = if continued || state.inner.kind != 0 { RECIPE } else { 0 };
        if !continued && state.inner.kind != HERE {
            state.inner = Ctx::default();
            state.outer.kind = 0;
        }
        return;
    }
    let word = trimmed(s).split(|&b| blank(b) || b == b'(').next().unwrap_or(b"");
    if was == DEFINE {
        if word == b"endef" {
            state.outer.kind = 0;
        } else {
            text(s, 0, p);
            return;
        }
    }
    let lead = indent(s);
    let mut i = lead;
    if was != CONTINUED {
        let directive = matches!(
            word,
            b"ifeq" | b"ifneq" | b"ifdef" | b"ifndef" | b"else" | b"endif" | b"include" | b"-include"
                | b"sinclude" | b"define" | b"endef" | b"export" | b"unexport" | b"override" | b"undefine"
                | b"private" | b"vpath"
        );
        if directive {
            p.put(i, i + word.len(), Class::Keyword);
            i += word.len();
            if word == b"define" {
                state.outer.kind = DEFINE;
            }
        }
        // An assignment or a rule, whichever sign comes first outside `$()`.
        if let Some(at) = sign(&s[i..]).map(|n| i + n) {
            let assigns = s[at] == b'=' || matches!(s.get(at + 1), Some(b'='));
            if assigns || s[at] == b':' && s[at..].starts_with(b"::=") {
                let name = i + indent(&s[i..]);
                let end = name + trimmed(&s[name..at]).len();
                p.put(name, end.max(name), Class::Key);
            } else {
                targets(s, i, at, p);
            }
            i = at;
        }
    }
    text(s, i, p);
    if state.outer.kind != DEFINE {
        state.outer.kind = if continued { CONTINUED } else { 0 };
    }
}

/// Where the first `=`, `:=`, `?=`, `+=`, `!=` or `:` outside `$(..)` is.
fn sign(s: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'$' => i += variable_len(&s[i..], Dialect::Make) - 1,
            b'#' => return None,
            b'=' | b':' => return Some(i),
            b'?' | b'+' | b'!' if s.get(i + 1) == Some(&b'=') => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Paints rule targets in `from..to` with the variables among them.
fn targets(s: &[u8], from: usize, to: usize, p: &mut Paint) {
    let mut start = from;
    let mut i = from;
    while i < to {
        if s[i] == b'$' {
            let n = variable_len(&s[i..to], Dialect::Make);
            p.put(start, i, Class::Function);
            p.put(i, i + n, Class::Variable);
            i += n;
            start = i;
        } else {
            i += 1;
        }
    }
    p.put(start, to, Class::Function);
}

/// Text with make variables and perhaps a comment, from `i`.
fn text(s: &[u8], mut i: usize, p: &mut Paint) {
    while i < s.len() {
        match s[i] {
            b'#' if i == 0 || s[i - 1] != b'\\' => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            b'$' => {
                let n = variable_len(&s[i..], Dialect::Make);
                p.put(i, i + n, Class::Variable);
                i += n;
            }
            _ => i += 1,
        }
    }
}

const INSTRUCTIONS: &[&str] = &[
    "from", "run", "cmd", "entrypoint", "copy", "add", "env", "arg", "workdir", "user", "expose", "volume",
    "label", "onbuild", "stopsignal", "healthcheck", "shell", "maintainer",
];

/// `State::outer.kind`: 1 if a shell instruction goes on, 2 for others.
pub(super) fn docker(s: &[u8], state: &mut State, p: &mut Paint) {
    let lead = indent(s);
    // Comments may stand between the lines of one instruction.
    if s.get(lead) == Some(&b'#') && state.inner.kind != HERE {
        p.put(lead, s.len(), Class::Comment);
        return;
    }
    let mut i = 0;
    let mut kind = state.outer.kind;
    if kind == 0 {
        let word = |from: usize| from + run(&s[from..], is_word);
        let mut end = word(lead);
        let known = |w: &[u8]| INSTRUCTIONS.iter().any(|k| w.eq_ignore_ascii_case(k.as_bytes()));
        if !known(&s[lead..end]) {
            return;
        }
        p.put(lead, end, Class::Keyword);
        let mut start = lead;
        if s[lead..end].eq_ignore_ascii_case(b"onbuild") {
            start = end + indent(&s[end..]);
            end = word(start);
            p.put(start, end, Class::Keyword);
        }
        let shell = [&b"run"[..], b"cmd", b"entrypoint", b"healthcheck"]
            .iter()
            .any(|k| s[start..end].eq_ignore_ascii_case(k));
        kind = if shell { 1 } else { 2 };
        i = end;
        // `RUN --mount=type=cache ...`
        loop {
            let at = i + indent(&s[i..]);
            if !s[at..].starts_with(b"--") {
                break;
            }
            i = at + run(&s[at..], |b| !blank(b));
            p.put(at, i, Class::Attribute);
        }
    }
    let body = &s[i..];
    let here = state.inner.kind == HERE || (kind == 2 && memmem::find(body, b"<<").is_some());
    if here || (kind == 1 && trimmed(body).first() != Some(&b'[')) {
        p.shifted(i, |p| line(body, &mut state.inner, Dialect::Shell, p));
    } else {
        p.shifted(i, |p| arguments(body, p));
    }
    let goes_on = (s.ends_with(b"\\") && !s.ends_with(b"\\\\")) || state.inner.kind != 0;
    state.outer.kind = if goes_on { kind } else { 0 };
    if !goes_on {
        state.inner = Ctx::default();
    }
}

/// Arguments of an instruction that is not a command.
fn arguments(s: &[u8], p: &mut Paint) {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'"' => i = double(s, i, i + 1, Dialect::Shell, None, p).map_or(s.len(), |(end, _)| end),
            b'\'' if memchr(b'\'', &s[i + 1..]).is_some() => i = super::string(s, i, false, Class::String, p),
            b'$' => {
                let n = variable_len(&s[i..], Dialect::Shell);
                p.put(i, i + n, Class::Variable);
                i += n;
            }
            b if is_word(b) => {
                let end = i + run(&s[i..], |b| is_word(b) || matches!(b, b'-' | b'.' | b'/'));
                let class = match s.get(end) {
                    Some(b'=') => Class::Key,
                    _ if s[i..end].eq_ignore_ascii_case(b"as") => Class::Keyword,
                    _ if s[i..end].iter().all(u8::is_ascii_digit) => Class::Number,
                    _ => Class::Text,
                };
                p.put(i, end, class);
                i = end;
            }
            _ => i += 1,
        }
    }
}
