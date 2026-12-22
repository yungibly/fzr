//! JSON, YAML, TOML and INI: files of keys and values.
use super::{Ctx, Paint, ahead, blank, indent, is_word, number_len, run, string, string_body, trimmed};
use crate::theme::Class;
use memchr::{memchr, memmem};

const CONSTANTS: &[&str] =
    &["true", "false", "null", "yes", "no", "on", "off", "none", "nan", "inf", "infinity"];

/// The class of a bare value, by what it looks like as a whole.
fn scalar(s: &[u8]) -> Class {
    let is = |c: &&str| s.eq_ignore_ascii_case(c.as_bytes());
    if CONSTANTS.iter().any(is) || s == b"~" {
        return Class::Constant;
    }
    let digits = s.strip_prefix(b"-").or(s.strip_prefix(b"+")).unwrap_or(s);
    // Dates, times and versions count as numbers too.
    let numeric = |&b: &u8| b.is_ascii_hexdigit() || matches!(b, b'.' | b'_' | b':' | b'-' | b'+' | b'x' | b'T' | b'Z');
    let starts = digits.first().is_some_and(u8::is_ascii_digit);
    let digits_only = digits.iter().filter(|b| b.is_ascii_alphabetic()).count() <= 2 || digits.starts_with(b"0x");
    if starts && digits_only && digits.iter().all(numeric) { Class::Number } else { Class::Text }
}

const COMMENT: u8 = 1;

pub(super) fn json(s: &[u8], ctx: &mut Ctx, p: &mut Paint) {
    let mut i = 0;
    while i < s.len() {
        if ctx.kind == COMMENT {
            let end = memmem::find(&s[i..], b"*/").map(|n| i + n + 2);
            p.put(i, end.unwrap_or(s.len()), Class::Comment);
            let Some(end) = end else { return };
            ctx.kind = 0;
            i = end;
            continue;
        }
        let b = s[i];
        match b {
            b'"' | b'\'' => {
                let close = quoted_end(s, i);
                let after = close + run(&s[close..], blank);
                let key = s.get(after) == Some(&b':');
                i = string(s, i, true, if key { Class::Key } else { Class::String }, p);
            }
            b'/' if s[i..].starts_with(b"/*") => ctx.kind = COMMENT,
            b'/' if s[i..].starts_with(b"//") => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            // Not JSON, but common in files that claim to be.
            b'#' => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            _ if b.is_ascii_digit() => {
                let end = i + number_len(&s[i..]);
                p.put(i, end, Class::Number);
                i = end;
            }
            _ if is_word(b) => {
                let end = i + run(&s[i..], |b| is_word(b) || b == b'$');
                let after = end + run(&s[end..], blank);
                let class = if s.get(after) == Some(&b':') { Class::Key } else { scalar(&s[i..end]) };
                p.put(i, end, class);
                i = end;
            }
            _ => i += 1,
        }
    }
}

/// Where the string that opens at `at` ends, without painting it.
fn quoted_end(s: &[u8], at: usize) -> usize {
    let mut i = at + 1;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 1,
            b if b == s[at] => return i + 1,
            _ => {}
        }
        i += 1;
    }
    s.len()
}

/// A `|` or `>` scalar under a key indented by `Ctx::tag`.
const BLOCK: u8 = 1;
const DOUBLE: u8 = 2;
const SINGLE: u8 = 3;

pub(super) fn yaml(s: &[u8], ctx: &mut Ctx, p: &mut Paint) {
    let lead = indent(s);
    let mut i = lead;
    match ctx.kind {
        BLOCK if lead == s.len() => return,
        BLOCK if lead > ctx.tag as usize || (ctx.n == 1 && lead == ctx.tag as usize) => {
            ctx.n = 0;
            p.put(lead, s.len(), Class::String);
            return;
        }
        BLOCK => *ctx = Ctx::default(),
        DOUBLE | SINGLE => {
            let quote = if ctx.kind == DOUBLE { b'"' } else { b'\'' };
            match string_body(s, 0, 0, quote, quote == b'"', Class::String, p) {
                None => return,
                Some(end) => i = end,
            }
            *ctx = Ctx::default();
        }
        _ => {}
    }
    if lead == 0 && i == 0 {
        if s.starts_with(b"%") || s == b"---" || s == b"..." {
            p.put(0, s.len(), Class::Preproc);
            return;
        }
        if s.starts_with(b"--- ") {
            p.put(0, 3, Class::Preproc);
            i = 4;
        }
    }
    // The indentation that a block scalar must exceed: that of the innermost
    // key, which `- ` pushes to the right.
    let mut parent = lead;
    // Where a new key or value may start.
    let mut fresh = true;
    let mut depth = 0;
    while i < s.len() {
        let b = s[i];
        let next = s.get(i + 1).copied().unwrap_or(b' ');
        match b {
            _ if blank(b) => i += 1,
            b'#' if i == 0 || blank(s[i - 1]) => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            b'-' | b'?' if fresh && depth == 0 && blank(next) => {
                p.put(i, i + 1, Class::Marker);
                i += 1;
                let from = i + indent(&s[i..]);
                if key_end(&s[from..], false).is_some() {
                    parent = from;
                }
            }
            b'[' | b'{' => {
                depth += 1;
                fresh = true;
                i += 1;
            }
            b']' | b'}' => {
                depth -= 1;
                fresh = false;
                i += 1;
            }
            b',' if depth > 0 => {
                fresh = true;
                i += 1;
            }
            b'&' | b'*' if fresh && !blank(next) => {
                let end = i + run(&s[i..], |b| !blank(b) && !matches!(b, b',' | b']' | b'}'));
                p.put(i, end, Class::Variable);
                i = end;
            }
            b'!' if fresh => {
                let end = i + run(&s[i..], |b| !blank(b));
                p.put(i, end, Class::Type);
                i = end;
            }
            b'|' | b'>' if fresh && depth == 0 => {
                let end = i + 1 + run(&s[i + 1..], |b| matches!(b, b'-' | b'+' | b'0'..=b'9'));
                p.put(i, end, Class::Marker);
                *ctx = Ctx::new(BLOCK, 0, parent as u32);
                i = end;
                fresh = false;
            }
            b'"' | b'\'' if fresh => {
                let close = if b == b'"' { quoted_end(s, i) } else { single_end(s, i) };
                let after = close + indent(&s[close..]);
                let key = s.get(after) == Some(&b':') && s.get(after + 1).is_none_or(|&b| blank(b) || depth > 0);
                let class = if key { Class::Key } else { Class::String };
                let closed = close > i + 1 && s[close - 1] == b;
                if b == b'"' {
                    string(s, i, true, class, p);
                } else {
                    p.put(i, close, class);
                }
                if !closed {
                    ctx.kind = if b == b'"' { DOUBLE } else { SINGLE };
                    return;
                }
                i = if key { after + 1 } else { close };
                fresh = key;
            }
            _ => {
                if let Some(end) = key_end(&s[i..], depth > 0).filter(|_| fresh) {
                    p.put(i, i + end, Class::Key);
                    i += end + 1;
                    continue;
                }
                let mut end = i;
                while end < s.len()
                    && !(depth > 0 && matches!(s[end], b',' | b']' | b'}'))
                    && !(s[end] == b'#' && blank(s[end - 1]))
                {
                    end += 1;
                }
                // A closing bracket or comma without an opening one.
                end = end.max(i + 1);
                let value = trimmed(&s[i..end]);
                p.put(i, i + value.len(), scalar(value));
                i = end;
                fresh = false;
            }
        }
    }
}

/// Length of the plain key at the start of `s`: up to a colon that is
/// followed by a blank.
fn key_end(s: &[u8], flow: bool) -> Option<usize> {
    for (i, &b) in ahead(s).iter().enumerate() {
        match b {
            b':' if s.get(i + 1).is_none_or(|&b| blank(b)) => return (i > 0).then_some(i),
            b'#' if i > 0 && blank(s[i - 1]) => return None,
            b'"' | b'\'' | b'[' | b'{' if i == 0 => return None,
            b',' | b'}' | b']' if flow => return None,
            _ => {}
        }
    }
    None
}

fn single_end(s: &[u8], at: usize) -> usize {
    let mut i = at + 1;
    while let Some(n) = memchr(b'\'', &s[i.min(s.len())..]) {
        i += n + 1;
        if s.get(i) != Some(&b'\'') {
            return i;
        }
        i += 1;
    }
    s.len()
}

const BASIC: u8 = 1;
const LITERAL: u8 = 2;

pub(super) fn ini(s: &[u8], ctx: &mut Ctx, p: &mut Paint) {
    let lead = indent(s);
    let mut i = lead;
    let mut value = false;
    if ctx.kind != 0 {
        let close: &[u8] = if ctx.kind == BASIC { b"\"\"\"" } else { b"'''" };
        let end = memmem::find(s, close).map(|n| n + 3);
        p.put(0, end.unwrap_or(s.len()), Class::String);
        let Some(end) = end else { return };
        *ctx = Ctx::default();
        i = end;
        value = true;
    } else {
        match s.get(i) {
            None => return,
            Some(b'#' | b';' | b'!') => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            // `[section]`, but not the end of a TOML array.
            Some(b'[') if memchr(b'=', s).is_none() && !s[i..].ends_with(b",") => {
                let end = memchr::memrchr(b']', s).map_or(s.len(), |n| n + 1);
                p.put(i, end, Class::Heading);
                i = end;
                value = true;
            }
            _ => {}
        }
        // The key is what comes before the first `=`, or `:` if there is none.
        let equals = memchr(b'=', &s[i..]);
        let sign = equals.or_else(|| memchr(b':', &s[i..]).filter(|_| lead == 0));
        if let Some(n) = sign.filter(|_| !value && !matches!(s[i], b'{' | b'"' | b'\'' | b'[') || quoted_key(&s[i..])) {
            let key = trimmed(&s[i..i + n]);
            let key = key.strip_suffix(b"+").unwrap_or(key);
            // `export NAME=value` in environment files.
            let export = if key.starts_with(b"export ") { 7 } else { 0 };
            p.put(i, i + export, Class::Keyword);
            p.put(i + export, i + key.len(), Class::Key);
            i += n + 1;
            value = true;
        }
    }
    if !value && !matches!(s.get(i), Some(b'"' | b'\'' | b'{' | b']' | b'[' | b'0'..=b'9' | b't' | b'f')) {
        return;
    }
    let mut lone = [false; 2];
    while i < s.len() {
        let b = s[i];
        match b {
            b'#' | b';' if i > 0 && blank(s[i - 1]) => {
                p.put(i, s.len(), Class::Comment);
                return;
            }
            b'"' | b'\'' => {
                let triple = [b; 3];
                if s[i..].starts_with(&triple) {
                    let end = memmem::find(&s[i + 3..], &triple).map(|n| i + n + 6);
                    p.put(i, end.unwrap_or(s.len()), Class::String);
                    let Some(end) = end else {
                        ctx.kind = if b == b'"' { BASIC } else { LITERAL };
                        return;
                    };
                    i = end;
                    continue;
                }
                // An apostrophe in plain text opens nothing. Nor do those after
                // it: the search for its end went over them.
                let alone = &mut lone[(b == b'"') as usize];
                *alone = *alone || quoted_end(s, i) == s.len() && (s.last() != Some(&b) || i + 1 == s.len());
                if *alone {
                    i += 1;
                    continue;
                }
                let end = quoted_end(s, i);
                let after = end + indent(&s[end..]);
                let class = if s.get(after) == Some(&b'=') { Class::Key } else { Class::String };
                i = string(s, i, b == b'"', class, p);
            }
            b'$' | b'%' => {
                // `${name}`, `$name`, `%(name)s` and `%name%`.
                let close = match s.get(i + 1) {
                    Some(b'{') => memchr(b'}', &s[i..]),
                    Some(b'(') => memchr(b')', &s[i..]),
                    _ if b == b'%' => memchr(b'%', &s[i + 1..]).map(|n| n + 1).filter(|&n| s[i + 1..i + n].iter().all(|&b| is_word(b))),
                    _ => Some(run(&s[i + 1..], is_word)),
                };
                let end = i + 1 + close.unwrap_or(0);
                p.put(i, if end > i + 1 { end } else { i }, Class::Variable);
                i = end;
            }
            _ if is_word(b) || b == b'-' || b == b'+' => {
                let end = i + 1 + run(&s[i + 1..], |b| is_word(b) || matches!(b, b'.' | b'-' | b':' | b'+' | b'/' | b'@'));
                let word = &s[i..end];
                let after = end + indent(&s[end..]);
                // Keys of inline tables.
                let class = if s.get(after) == Some(&b'=') { Class::Key } else { scalar(word) };
                p.put(i, end, class);
                i = end;
            }
            _ => i += 1,
        }
    }
}

/// Whether a line opens with a quoted key: `"a.b" = 1`.
fn quoted_key(s: &[u8]) -> bool {
    if !matches!(s.first(), Some(b'"' | b'\'')) {
        return false;
    }
    let end = quoted_end(s, 0);
    s.get(end + indent(&s[end..])) == Some(&b'=')
}
