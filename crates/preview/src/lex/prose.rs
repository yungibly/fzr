//! Markdown, reStructuredText, TeX and patches.
use super::{Ctx, Paint, State, ahead, blank, detect, embed, embedded, indent, is_word, langs, run, trimmed};
use crate::theme::Class;
use memchr::{memchr, memmem};

/// The first line of a Markdown file, where front matter may start.
pub(super) const START: u8 = 1;
/// Inside a code block fenced by `Ctx::n` of the byte `Ctx::tag`.
const FENCE: u8 = 2;
/// Inside front matter fenced by the byte `Ctx::tag`.
const FRONT: u8 = 3;
const COMMENT: u8 = 4;

pub(super) fn markdown(s: &[u8], state: &mut State, p: &mut Paint) {
    let body = trimmed(s);
    let lead = indent(s);
    match state.outer.kind {
        START => {
            state.outer = Ctx::default();
            if body == b"---" || body == b"+++" {
                p.put(0, s.len(), Class::Marker);
                embed(langs::named(if body[0] == b'-' { "YAML" } else { "TOML" }), state);
                state.outer = Ctx { kind: FRONT, n: 0, tag: body[0] as u32 };
                return;
            }
        }
        FRONT => {
            if body.len() == 3 && body.iter().all(|&b| b as u32 == state.outer.tag) {
                p.put(0, s.len(), Class::Marker);
                *state = State::default();
            } else {
                embedded(s, state, p);
            }
            return;
        }
        FENCE => {
            let n = run(body, |b| b as u32 == state.outer.tag);
            if n >= state.outer.n as usize && n == body.len() {
                p.put(0, s.len(), Class::Marker);
                *state = State::default();
            } else if state.embedded != 0 {
                embedded(s, state, p);
            } else {
                p.put(0, s.len(), Class::Code);
            }
            return;
        }
        COMMENT => {
            let end = memmem::find(s, b"-->").map(|n| n + 3);
            p.put(0, end.unwrap_or(s.len()), Class::Comment);
            if let Some(end) = end {
                state.outer = Ctx::default();
                inline(s, end, p);
            }
            return;
        }
        _ => {}
    }
    let Some(&b) = body.first() else { return };
    let after = |n: usize| body.get(n).is_none_or(|&b| blank(b));
    match b {
        b'`' | b'~' if body.starts_with(&[b; 3]) => {
            let n = run(body, |c| c == b);
            // Inline code may also open with three backticks.
            if b == b'`' && memchr(b'`', &body[n..]).is_some() {
                return inline(s, 0, p);
            }
            p.put(lead, s.len(), Class::Marker);
            let word = trimmed(&body[n..]);
            let word = word.strip_prefix(b"{").unwrap_or(word);
            let word = word.strip_prefix(b".").unwrap_or(word);
            let word = &word[..run(word, |b| is_word(b) || matches!(b, b'+' | b'#' | b'-'))];
            embed(detect::by_word(word), state);
            state.outer = Ctx { kind: FENCE, n: n.min(255) as u8, tag: b as u32 };
        }
        b'#' if after(run(body, |b| b == b'#')) && run(body, |b| b == b'#') <= 6 => {
            p.put(lead, s.len(), Class::Heading);
        }
        b'=' | b'-' if body.len() > 2 && body.iter().all(|&c| c == b) => {
            p.put(lead, s.len(), if b == b'=' { Class::Heading } else { Class::Marker });
        }
        b'>' => {
            let n = run(body, |b| b == b'>' || b == b' ');
            p.put(lead, lead + n, Class::Marker);
            inline(s, lead + n, p);
        }
        b'-' | b'*' | b'+' if after(1) => {
            p.put(lead, lead + 1, Class::Marker);
            let mut from = lead + 1;
            let rest = s[from..].trim_ascii_start();
            if [&b"[ ]"[..], b"[x]", b"[X]"].iter().any(|b| rest.starts_with(b)) {
                let at = s.len() - rest.len();
                p.put(at, at + 3, Class::Marker);
                from = at + 3;
            }
            inline(s, from, p);
        }
        b'0'..=b'9' => {
            let n = run(body, |b| b.is_ascii_digit());
            let list = matches!(body.get(n), Some(b'.' | b')')) && after(n + 1);
            if list {
                p.put(lead, lead + n + 1, Class::Marker);
            }
            inline(s, if list { lead + n + 1 } else { 0 }, p);
        }
        _ => {
            if let Some(at) = memmem::find(s, b"<!--")
                && memmem::find(&s[at..], b"-->").is_none()
            {
                inline(&s[..at], 0, p);
                p.put(at, s.len(), Class::Comment);
                state.outer.kind = COMMENT;
                return;
            }
            inline(s, 0, p);
        }
    }
}

/// Emphasis, code, links and tags within a paragraph, from `i`.
fn inline(s: &[u8], mut i: usize, p: &mut Paint) {
    while i < s.len() {
        let b = s[i];
        let rest = &s[i..];
        let next = rest.get(1).copied().unwrap_or(b' ');
        let end = match b {
            b'\\' if next.is_ascii_punctuation() => {
                p.put(i, i + 2, Class::Escape);
                2
            }
            b'`' => {
                let n = run(rest, |b| b == b'`');
                let close = memmem::find_iter(&rest[n..], &rest[..n])
                    .find(|&at| rest.get(2 * n + at) != Some(&b'`'));
                match close {
                    Some(at) => {
                        p.put(i, i + 2 * n + at, Class::Code);
                        2 * n + at
                    }
                    None => n,
                }
            }
            b'*' | b'_' if (i == 0 || !is_word(s[i - 1]) || b == b'*') && !next.is_ascii_whitespace() => {
                let n = run(&rest[..rest.len().min(3)], |c| c == b);
                match emphasis_end(ahead(rest), n) {
                    Some(end) => {
                        p.put(i, i + end, if n == 1 { Class::Emphasis } else { Class::Strong });
                        end
                    }
                    None => n,
                }
            }
            b'[' => {
                let text = memchr(b']', rest).unwrap_or(0);
                let target = match rest.get(text + 1) {
                    Some(b'(') if text > 0 => memchr(b')', &rest[text..]),
                    Some(b'[') if text > 0 => memchr(b']', &rest[text + 1..]).map(|n| n + 1),
                    Some(b':') if text > 0 && trimmed(&s[..i]).is_empty() => Some(rest.len() - text - 1),
                    _ => None,
                };
                match target {
                    Some(n) => {
                        p.put(i + 1, i + text, Class::String);
                        p.put(i + text + 2, i + text + n + (rest[text + 1] == b':') as usize, Class::Link);
                        text + n + 1
                    }
                    None => 1,
                }
            }
            b'<' => match memchr(b'>', rest) {
                Some(end) if next.is_ascii_alphabetic() || matches!(next, b'/' | b'!') => {
                    let link = memmem::find(&rest[..end], b"://").is_some() && !rest[..end].contains(&b' ');
                    let class = match next {
                        b'!' => Class::Comment,
                        _ if link => Class::Link,
                        _ => Class::Tag,
                    };
                    p.put(i, i + end + 1, class);
                    end + 1
                }
                _ => 1,
            },
            b'h' if (i == 0 || !is_word(s[i - 1])) && (rest.starts_with(b"http://") || rest.starts_with(b"https://")) => {
                let mut end = run(rest, |b| !b.is_ascii_whitespace() && !matches!(b, b'<' | b'>' | b'"' | b')' | b']' | b'`' | b'|'));
                while matches!(rest[end - 1], b'.' | b',' | b';' | b':' | b'!' | b'?') {
                    end -= 1;
                }
                p.put(i, i + end, Class::Link);
                end
            }
            b'|' => {
                p.put(i, i + 1, Class::Marker);
                1
            }
            _ => 1,
        };
        i += end;
    }
}

/// Where emphasis opened by the `n` marks at `s[0]` ends.
fn emphasis_end(s: &[u8], n: usize) -> Option<usize> {
    let mark = s[0];
    let mut i = n;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 1,
            b'`' => i += memchr(b'`', &s[i + 1..]).map_or(0, |n| n + 1),
            b if b == mark && s[i..].starts_with(&s[..n]) && !s[i - 1].is_ascii_whitespace() && i > n - 1 => {
                let after = s.get(i + n).copied().unwrap_or(b' ');
                if after != mark && (mark == b'*' || !is_word(after)) && i > n {
                    return Some(i + n);
                }
                i += run(&s[i..], |b| b == mark) - 1;
            }
            _ => {}
        }
        i += 1;
    }
    None
}

pub(super) fn rst(s: &[u8], ctx: &mut Ctx, p: &mut Paint) {
    let lead = indent(s);
    let body = trimmed(s);
    let Some(&b) = body.first() else { return };
    // `Ctx::tag` is the indentation of a comment or literal block plus one.
    if ctx.kind == COMMENT {
        if lead >= ctx.tag as usize {
            p.put(lead, s.len(), Class::Comment);
            return;
        }
        *ctx = Ctx::default();
    }
    if body.len() > 2 && b.is_ascii_punctuation() && body.iter().all(|&c| c == b) {
        p.put(lead, s.len(), Class::Heading);
        return;
    }
    if body.starts_with(b".. ") || body == b".." {
        p.put(lead, lead + 2, Class::Marker);
        let rest = trimmed(&body[2..]);
        let at = s.len() - s[lead + 2..].trim_ascii_start().len();
        if let Some(n) = memmem::find(rest, b"::") {
            p.put(at, at + n + 2, Class::Keyword);
            inline_rst(s, at + n + 2, p);
        } else if matches!(rest.first(), Some(b'_' | b'[' | b'|')) {
            p.put(at, s.len(), Class::Link);
        } else {
            p.put(at, s.len(), Class::Comment);
            *ctx = Ctx { kind: COMMENT, n: 0, tag: lead as u32 + 1 };
        }
        return;
    }
    if b == b':'
        && let Some(n) = memchr(b':', &body[1..]).filter(|&n| n > 0 && body.get(n + 2).is_none_or(|&b| blank(b)))
    {
        p.put(lead, lead + n + 2, Class::Attribute);
        inline_rst(s, lead + n + 2, p);
        return;
    }
    if matches!(b, b'-' | b'*' | b'+') && body.get(1).is_some_and(|&b| blank(b)) {
        p.put(lead, lead + 1, Class::Marker);
        inline_rst(s, lead + 1, p);
        return;
    }
    inline_rst(s, lead, p);
}

fn inline_rst(s: &[u8], mut i: usize, p: &mut Paint) {
    while i < s.len() {
        let rest = &s[i..];
        let apart = i == 0 || !is_word(s[i - 1]);
        let closed = |mark: &[u8]| {
            memmem::find(&rest[mark.len()..], mark).filter(|&n| n > 0).map(|n| n + 2 * mark.len())
        };
        let (n, class) = if rest.starts_with(b"``") {
            (closed(b"``"), Class::Code)
        } else if rest[0] == b'`' {
            let end = closed(b"`").map(|n| n + run(&rest[n..], |b| b == b'_'));
            (end, Class::Link)
        } else if apart && rest.starts_with(b"**") {
            (closed(b"**"), Class::Strong)
        } else if apart && rest[0] == b'*' && rest.get(1).is_some_and(|b| !b.is_ascii_whitespace()) {
            (closed(b"*"), Class::Emphasis)
        } else if apart && rest[0] == b':' {
            // A role: `:ref:` before a backtick.
            let n = 1 + run(&ahead(rest)[1..], |b| is_word(b) || matches!(b, b'-' | b':' | b'.' | b'+'));
            ((n > 2 && rest[n - 1] == b':' && rest.get(n) == Some(&b'`')).then_some(n), Class::Keyword)
        } else {
            (None, Class::Text)
        };
        let n = n.unwrap_or(1);
        if n > 1 {
            p.put(i, i + n, class);
        }
        i += n;
    }
}

pub(super) fn tex(s: &[u8], ctx: &mut Ctx, p: &mut Paint) {
    let mut i = 0;
    // `Ctx::kind`: 1 inside `$$`, 2 in a verbatim environment.
    if ctx.kind == 2 {
        if !trimmed(s).starts_with(b"\\end{") {
            p.put(0, s.len(), Class::String);
            return;
        }
        ctx.kind = 0;
    }
    while i < s.len() {
        let b = s[i];
        let next = s.get(i + 1).copied().unwrap_or(0);
        match b {
            b'%' => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            b'\\' if next.is_ascii_alphabetic() || next == b'@' => {
                let end = i + 1 + run(&s[i + 1..], |b| b.is_ascii_alphabetic() || b == b'@');
                let end = end + (s.get(end) == Some(&b'*')) as usize;
                p.put(i, end, Class::Keyword);
                let command = &s[i + 1..end];
                i = end;
                if matches!(command, b"begin" | b"end") && s.get(end) == Some(&b'{') {
                    let close = memchr(b'}', &s[end..]).map_or(s.len(), |n| end + n);
                    p.put(end + 1, close, Class::Function);
                    let verbatim = matches!(&s[end + 1..close], b"verbatim" | b"lstlisting" | b"minted");
                    if command == b"begin" && verbatim {
                        ctx.kind = 2;
                    }
                    i = close;
                } else if command.starts_with(b"section") || command.starts_with(b"sub") || matches!(command, b"chapter" | b"title" | b"part") {
                    let open = memchr(b'{', &s[end..]).map_or(s.len(), |n| end + n + 1);
                    let mut depth = 1;
                    let inner = run(&s[open..], |b| {
                        depth += (b == b'{') as i32 - (b == b'}') as i32;
                        depth > 0
                    });
                    let close = open + inner;
                    p.put(open, close, Class::Heading);
                    i = close;
                }
            }
            b'\\' => {
                let n = 1 + s.get(i + 1).map_or(0, |_| super::char_len(&s[i + 1..]));
                p.put(i, i + n, Class::Escape);
                i += n;
            }
            b'$' => {
                let n = 1 + (next == b'$') as usize;
                let mut end = i + n;
                if ctx.kind == 1 {
                    ctx.kind = 0;
                } else {
                    while end < s.len() && s[end] != b'$' {
                        end += 1 + (s[end] == b'\\') as usize;
                    }
                    end = end.min(s.len());
                    if end == s.len() {
                        ctx.kind = (n == 2) as u8;
                    } else {
                        end += n.min(s.len() - end);
                    }
                }
                p.put(i, end, Class::String);
                i = end;
            }
            _ if ctx.kind == 1 => {
                let end = i + run(&s[i..], |b| !matches!(b, b'$' | b'%' | b'\\'));
                p.put(i, end, Class::String);
                i = end;
            }
            b'{' | b'}' | b'&' | b'~' => {
                p.put(i, i + 1, Class::Marker);
                i += 1;
            }
            _ => i += 1,
        }
    }
}

pub(super) fn diff(s: &[u8], p: &mut Paint) {
    let starts = |prefix: &str| s.starts_with(prefix.as_bytes());
    let class = match s.first() {
        None => return,
        Some(b'+') if starts("+++ ") => Class::Strong,
        Some(b'-') if starts("--- ") => Class::Strong,
        Some(b'+' | b'>') => Class::Insert,
        Some(b'-' | b'<') if s != b"---" && s != b"-- " => Class::Delete,
        Some(b'@') => {
            let end = memmem::find(&s[1..], b"@@").map_or(s.len(), |n| n + 3);
            p.put(0, end, Class::Hunk);
            return;
        }
        Some(b' ' | b'\t') => Class::Text,
        Some(b'\\') => Class::Comment,
        _ if ["diff ", "Index: ", "commit ", "Only in "].iter().any(|k| starts(k)) => Class::Heading,
        _ if ["index ", "new file", "deleted file", "old mode", "new mode", "similarity ", "rename ", "copy ", "Binary "].iter().any(|k| starts(k)) => Class::Comment,
        _ => {
            // Mail headers: `Subject: ...`.
            let n = run(s, |b| is_word(b) || b == b'-');
            if n > 0 && s.get(n) == Some(&b':') && s.get(n + 1) == Some(&b' ') {
                p.put(0, n + 1, Class::Key);
            }
            return;
        }
    };
    p.put(0, s.len(), class);
}
