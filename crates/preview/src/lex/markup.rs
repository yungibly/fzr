//! HTML, XML and PHP templates.
use super::{Ctx, Paint, State, embed, embedded, hash, is_word, langs, run};
use crate::theme::Class;
use memchr::{memchr, memchr2, memmem};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Flavour {
    Xml,
    /// `<script>` and `<style>` hold other languages, and `<?php ?>` may
    /// occur.
    Html,
}

const COMMENT: u8 = 1;
const CDATA: u8 = 2;
/// Inside a tag, after its name. `Ctx::tag` is the hash of a name whose
/// contents are another language.
const TAG: u8 = 3;
/// Inside an attribute's value.
const DOUBLE: u8 = 4;
const SINGLE: u8 = 5;
/// Inside an element whose contents are another language.
const SCRIPT: u8 = 6;
const STYLE: u8 = 7;
const PHP: u8 = 8;

pub(super) fn line(s: &[u8], flavour: Flavour, state: &mut State, p: &mut Paint) {
    let mut i = 0;
    while i < s.len() || (i == 0 && s.is_empty()) {
        match state.outer.kind {
            COMMENT | CDATA => {
                let comment = state.outer.kind == COMMENT;
                let (close, class): (&[u8], _) =
                    if comment { (b"-->", Class::Comment) } else { (b"]]>", Class::String) };
                let end = memmem::find(&s[i..], close).map(|n| i + n + 3);
                p.put(i, end.unwrap_or(s.len()), class);
                let Some(end) = end else { return };
                state.outer = Ctx::default();
                i = end;
            }
            DOUBLE | SINGLE => {
                let quote = if state.outer.kind == DOUBLE { b'"' } else { b'\'' };
                let end = memchr(quote, &s[i..]).map(|n| i + n + 1);
                p.put(i, end.unwrap_or(s.len()), Class::String);
                let Some(end) = end else { return };
                state.outer.kind = TAG;
                i = end;
            }
            TAG => i = tag(s, i, state, p),
            SCRIPT | STYLE | PHP => {
                let close: &[u8] = match state.outer.kind {
                    SCRIPT => b"</script",
                    STYLE => b"</style",
                    _ => b"?>",
                };
                let end = find_nocase(&s[i..], close).map(|n| i + n);
                let body = &s[i..end.unwrap_or(s.len())];
                p.shifted(i, |p| embedded(body, state, p));
                let Some(end) = end else { return };
                if state.outer.kind == PHP {
                    p.put(end, end + 2, Class::Preproc);
                    i = end + 2;
                } else {
                    i = end;
                }
                embed(None, state);
                state.outer = Ctx::default();
            }
            _ => i = content(s, i, flavour, state, p),
        }
        if s.is_empty() {
            return;
        }
    }
}

pub(super) fn enter_php(state: &mut State) {
    embed(langs::named("PHP code"), state);
    state.outer.kind = PHP;
}

/// Text between tags, up to and including the name of the next tag.
fn content(s: &[u8], i: usize, flavour: Flavour, state: &mut State, p: &mut Paint) -> usize {
    let Some(n) = memchr2(b'<', b'&', &s[i..]) else { return s.len() };
    let i = i + n;
    if s[i] == b'&' {
        let end = i + 1 + run(&s[i + 1..], |b| b.is_ascii_alphanumeric() || b == b'#');
        if end > i + 1 && s.get(end) == Some(&b';') {
            p.put(i, end + 1, Class::Escape);
            return end + 1;
        }
        return i + 1;
    }
    let rest = &s[i..];
    if rest.starts_with(b"<!--") {
        state.outer.kind = COMMENT;
        p.put(i, i + 4, Class::Comment);
        return i + 4;
    }
    if rest.starts_with(b"<![CDATA[") {
        state.outer.kind = CDATA;
        p.put(i, i + 9, Class::String);
        return i + 9;
    }
    if flavour == Flavour::Html && (rest.starts_with(b"<?php") || rest.starts_with(b"<?=")) {
        let n = if rest[2] == b'=' { 3 } else { 5 };
        p.put(i, i + n, Class::Preproc);
        enter_php(state);
        return i + n;
    }
    let sign = 1 + matches!(rest.get(1), Some(b'/' | b'!' | b'?')) as usize;
    let end = i + sign + run(&rest[sign..], |b| is_word(b) || matches!(b, b'-' | b':' | b'.'));
    if end == i + sign {
        return i + 1;
    }
    p.put(i, end, if matches!(rest[1], b'!' | b'?') { Class::Preproc } else { Class::Tag });
    let name = s[i + sign..end].to_ascii_lowercase();
    state.outer.kind = TAG;
    if flavour == Flavour::Html && sign == 1 && matches!(&name[..], b"script" | b"style") {
        state.outer.tag = hash(&name);
        let lang = match &name[..] {
            b"script" => "JavaScript",
            _ => "CSS",
        };
        embed(langs::named(lang), state);
    }
    end
}

/// The inside of a tag. Stops after its end or at a quote.
fn tag(s: &[u8], mut i: usize, state: &mut State, p: &mut Paint) -> usize {
    while i < s.len() {
        match s[i] {
            b'>' => {
                let end = i + 1;
                p.put(i, end, Class::Tag);
                let closed = i > 0 && s[i - 1] == b'/';
                let tag = state.outer.tag;
                state.outer = Ctx::default();
                if tag != 0 && !closed {
                    state.outer.kind = if tag == hash(b"script") { SCRIPT } else { STYLE };
                } else {
                    embed(None, state);
                }
                return end;
            }
            b'/' | b'?' if s.get(i + 1) == Some(&b'>') => {
                p.put(i, i + 1, Class::Tag);
                i += 1;
            }
            b'"' | b'\'' => {
                state.outer.kind = if s[i] == b'"' { DOUBLE } else { SINGLE };
                p.put(i, i + 1, Class::String);
                return i + 1;
            }
            // A tag that was never closed; start over with the next one.
            b'<' => {
                state.outer = Ctx::default();
                return i;
            }
            b if is_word(b) || matches!(b, b'@' | b':' | b'#' | b'*') => {
                let end = i + 1 + run(&s[i + 1..], |b| is_word(b) || matches!(b, b'-' | b':' | b'.' | b'@' | b'%'));
                let value = i > 0 && s[i - 1] == b'=';
                if tag_language(&s[i..end]) && state.outer.tag == hash(b"script") {
                    embed(langs::named("TypeScript"), state);
                }
                p.put(i, end, if value { Class::String } else { Class::Attribute });
                i = end;
            }
            _ => i += 1,
        }
        // `lang="ts"`: look into the quotes while they are on this line.
        if state.outer.tag == hash(b"script") && s[..i].ends_with(b"lang=") && s[i..].starts_with(b"\"ts") {
            embed(langs::named("TypeScript"), state);
        }
    }
    i
}

fn tag_language(word: &[u8]) -> bool {
    word == b"ts"
}

fn find_nocase(s: &[u8], needle: &[u8]) -> Option<usize> {
    memchr::memchr_iter(needle[0], s)
        .find(|&i| s.get(i..i + needle.len()).is_some_and(|w| w.eq_ignore_ascii_case(needle)))
}
