//! CSS, SCSS and Less.
use super::{Ctx, Paint, blank, is_word, number_len, run, string};
use crate::theme::Class;
use memchr::memmem;

const COMMENT: u8 = 1;

/// `Ctx::n` counts open braces and `Ctx::tag` is 1 inside a declaration
/// that goes on from the line before.
pub(super) fn line(s: &[u8], nested: bool, ctx: &mut Ctx, p: &mut Paint) {
    let mut i = 0;
    // Until a colon says otherwise, text inside braces is a property.
    let mut value = ctx.tag == 1;
    let mut selector = is_selector(s, ctx.n, nested);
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
        let next = s.get(i + 1).copied().unwrap_or(0);
        let name = |from: usize| from + run(&s[from..], |b| is_word(b) || b == b'-');
        match b {
            b'/' if next == b'*' => ctx.kind = COMMENT,
            b'/' if next == b'/' && nested && (i == 0 || s[i - 1] != b':') => {
                p.put(i, s.len(), Class::Comment);
                break;
            }
            b'"' | b'\'' => i = string(s, i, true, Class::String, p),
            b'{' => {
                ctx.n = ctx.n.saturating_add(1);
                value = false;
                i += 1;
                selector = is_selector(&s[i..], ctx.n, nested);
            }
            b'}' => {
                ctx.n = ctx.n.saturating_sub(1);
                value = false;
                i += 1;
                selector = is_selector(&s[i..], ctx.n, nested);
            }
            b';' => {
                value = false;
                i += 1;
                selector = is_selector(&s[i..], ctx.n, nested);
            }
            b'@' => {
                let end = name(i + 1);
                // In Less, `@name` that is assigned or used is a variable.
                let after = end + run(&s[end..], blank);
                let variable = nested && (value || s.get(after) == Some(&b':'));
                p.put(i, end, if variable { Class::Variable } else { Class::Keyword });
                value |= !variable;
                i = end;
            }
            b'$' | b'-' if b == b'$' || next == b'-' => {
                let end = name(i + 1);
                p.put(i, end, Class::Variable);
                i = end;
            }
            b':' if selector => {
                let start = i + run(&s[i..], |b| b == b':');
                let end = name(start);
                p.put(i, end, Class::Keyword);
                i = end;
            }
            b':' => {
                value = true;
                i += 1;
            }
            b'.' | b'#' | b'&' | b'%' if selector => {
                let end = name(i + 1);
                p.put(i, end, if b == b'#' { Class::Constant } else { Class::Type });
                i = end;
            }
            b'#' if value && next.is_ascii_hexdigit() => {
                let end = name(i + 1);
                p.put(i, end, Class::Number);
                i = end;
            }
            b'!' if value => {
                let end = name(i + 1);
                p.put(i, end, Class::Keyword);
                i = end;
            }
            b'0'..=b'9' | b'.' | b'-' | b'+'
                if b.is_ascii_digit() || next.is_ascii_digit() || (b != b'.' && next == b'.') =>
            {
                let sign = matches!(b, b'-' | b'+') as usize;
                let mut end = i + sign + number_len(&s[i + sign..]);
                end += (s.get(end) == Some(&b'%')) as usize;
                p.put(i, end, Class::Number);
                i = end;
            }
            _ if is_word(b) || b == b'-' => {
                let end = name(i + 1);
                let class = if s.get(end) == Some(&b'(') {
                    Class::Function
                } else if selector {
                    Class::Tag
                } else if value {
                    Class::Text
                } else {
                    Class::Attribute
                };
                p.put(i, end, class);
                i = end;
            }
            _ => i += 1,
        }
    }
    let last = s.iter().rposition(|&b| !blank(b)).map_or(b';', |n| s[n]);
    ctx.tag = (value && ctx.n > 0 && !matches!(last, b';' | b'}' | b'{') && !nested) as u32;
}

/// Whether the text up to the next brace or semicolon selects elements.
fn is_selector(s: &[u8], depth: u8, nested: bool) -> bool {
    let end = s.iter().position(|b| matches!(b, b'{' | b';' | b'}'));
    let head = s.trim_ascii_start();
    if head.starts_with(b"@") {
        return false;
    }
    match end.map(|n| s[n]) {
        Some(b'{') => true,
        // One selector per line, with the brace further down.
        None => depth == 0 || (nested || depth == 1) && s.trim_ascii_end().ends_with(b",") && !memchr::memchr(b':', s).is_some_and(|n| s.get(n + 1).is_some_and(|&b| blank(b))),
        _ => false,
    }
}
