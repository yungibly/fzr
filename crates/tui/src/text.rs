//! How wide text is on a terminal.
use std::sync::atomic::{AtomicBool, Ordering};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

static AMBIGUOUS_WIDE: AtomicBool = AtomicBool::new(false);

/// `--ambidouble`: characters of ambiguous width, such as box drawing, take
/// two columns. Applies to the whole process.
pub fn set_ambiguous_wide(wide: bool) {
    AMBIGUOUS_WIDE.store(wide, Ordering::Relaxed);
}

/// Text that shares its cells: a character and what combines with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cluster<'a> {
    /// Offset in bytes.
    pub start: usize,
    pub text: &'a str,
    /// Columns it takes: 0 (not drawn), 1 or 2.
    pub width: usize,
}

/// Longer clusters are cut here. Real ones have a few characters.
const MAX_CLUSTER: usize = 64;

pub fn clusters(text: &str) -> impl Iterator<Item = Cluster<'_>> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let (len, width) = next_cluster(&text[at..])?;
        let start = at;
        at += len;
        Some(Cluster { start, text: &text[start..at], width })
    })
}

/// Columns that `text` takes when drawn. Tabs count as one: expand them first.
/// Line breaks count as one too, as they are drawn as a symbol.
pub fn width(text: &str) -> usize {
    match plain_width(text) {
        Some(n) => n,
        None => clusters(text).map(|c| c.width).sum(),
    }
}

/// The longest prefix that fits in `max` columns: its bytes and its columns.
pub fn fit(text: &str, max: usize) -> (usize, usize) {
    let mut used = 0;
    let bytes = text.as_bytes();
    let n = bytes.iter().take(max + 1).take_while(|&&b| is_plain(b)).count();
    // The last one may combine with what follows.
    let mut at = if n == bytes.len() { n.min(max) } else { n.saturating_sub(1) };
    used += at;
    if at == bytes.len() || used == max && n == bytes.len() {
        return (at, used);
    }
    for c in clusters(&text[at..]) {
        if used + c.width > max {
            break;
        }
        used += c.width;
        at += c.text.len();
    }
    (at, used)
}

/// The longest suffix that fits in `max` columns: where it starts and its
/// columns.
pub fn fit_end(text: &str, max: usize) -> (usize, usize) {
    if let Some(n) = plain_width(text) {
        let used = n.min(max);
        return (n - used, used);
    }
    let all: Vec<_> = clusters(text).map(|c| (c.start, c.width)).collect();
    let (mut start, mut used) = (text.len(), 0);
    for (at, width) in all.into_iter().rev() {
        if used + width > max {
            break;
        }
        used += width;
        start = at;
    }
    (start, used)
}

pub(crate) fn is_plain(b: u8) -> bool {
    (b' '..=b'~').contains(&b)
}

fn plain_width(text: &str) -> Option<usize> {
    text.bytes().fold(true, |ok, b| ok & is_plain(b)).then_some(text.len())
}

fn char_width(c: char) -> usize {
    match c {
        ' '..='~' | '\t' | '\n' | '\r' => 1,
        // Direction marks and the like would affect text after them.
        '\u{200b}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}' | '\u{feff}' => 0,
        _ if AMBIGUOUS_WIDE.load(Ordering::Relaxed) => c.width_cjk().unwrap_or(0).min(2),
        _ => c.width().unwrap_or(0).min(2),
    }
}

/// Whether `c` draws onto the character before it.
pub(crate) fn combines(c: char) -> bool {
    c >= '\u{300}' && !c.is_control() && char_width(c) == 0 && !is_invisible(c)
}

fn is_invisible(c: char) -> bool {
    matches!(c, '\u{200b}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}' | '\u{feff}')
}

fn is_regional(c: char) -> bool {
    ('\u{1f1e6}'..='\u{1f1ff}').contains(&c)
}

/// Bytes and columns of the first cluster.
fn next_cluster(text: &str) -> Option<(usize, usize)> {
    let mut chars = text.chars();
    let first = chars.next()?;
    let mut len = first.len_utf8();
    let mut width = char_width(first);
    // Nothing below U+0300 combines, which settles nearly all text.
    if text.as_bytes().get(len).is_none_or(|&b| b < 0xcc) || first.is_control() || is_invisible(first) {
        return Some((len, width));
    }
    let (mut last, mut joined) = (first, false);
    for c in chars {
        let emoji = ('\u{1f3fb}'..='\u{1f3ff}').contains(&c) || last == '\u{200d}' && char_width(c) == 2;
        let flag = is_regional(first) && is_regional(c) && len == first.len_utf8();
        if !(combines(c) || flag || emoji && width == 2) || len + c.len_utf8() > MAX_CLUSTER {
            break;
        }
        len += c.len_utf8();
        last = c;
        joined = true;
    }
    // Emoji presentation widens some characters, and a flag is wider than its
    // first half.
    if joined && width == 1 && text[..len].width() == 2 {
        width = 2;
    }
    Some((len, width))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<(&str, usize)> {
        clusters(text).map(|c| (c.text, c.width)).collect()
    }

    #[test]
    fn groups_what_shares_a_cell() {
        assert_eq!(split("a\u{301}b"), [("a\u{301}", 1), ("b", 1)]);
        assert_eq!(split("한글"), [("한", 2), ("글", 2)]);
        assert_eq!(split("\u{1112}\u{1161}\u{11ab}x"), [("\u{1112}\u{1161}\u{11ab}", 2), ("x", 1)]);
        assert_eq!(split("👨\u{200d}👩\u{200d}👧!"), [("👨\u{200d}👩\u{200d}👧", 2), ("!", 1)]);
        assert_eq!(split("👍🏽👍"), [("👍🏽", 2), ("👍", 2)]);
        assert_eq!(split("🇫🇷🇩🇪🇺"), [("🇫🇷", 2), ("🇩🇪", 2), ("🇺", 1)]);
        assert_eq!(split("❤\u{fe0f}❤"), [("❤\u{fe0f}", 2), ("❤", 1)]);
        // Terminals draw these side by side even where fonts join them.
        assert_eq!(split("لا"), [("ل", 1), ("ا", 1)]);
        assert_eq!(split("a\u{202e}b\u{200b}"), [("a", 1), ("\u{202e}", 0), ("b", 1), ("\u{200b}", 0)]);
        assert_eq!(split("\u{1}\u{85}"), [("\u{1}", 0), ("\u{85}", 0)]);
    }

    #[test]
    fn a_cluster_cannot_grow_without_limit() {
        let zalgo = format!("a{}", "\u{301}".repeat(1000));
        assert!(clusters(&zalgo).all(|c| c.text.len() <= MAX_CLUSTER));
        assert_eq!(width(&zalgo), 1);
    }

    #[test]
    fn fits() {
        for text in ["", "abcdef", "日本語abc", "ab日本語", "e\u{301}e\u{301}e\u{301}", "abcde\u{301}f", "a🇫🇷b👍🏽c"] {
            let all: Vec<_> = clusters(text).collect();
            assert_eq!(width(text), all.iter().map(|c| c.width).sum::<usize>());
            for max in 0..12 {
                let (bytes, cols) = fit(text, max);
                assert_eq!(width(&text[..bytes]), cols, "{text} {max}");
                assert!(cols <= max);
                let next = clusters(&text[bytes..]).next();
                assert!(next.is_none_or(|c| cols + c.width > max), "{text} {max}");
                assert!(all.iter().any(|c| c.start == bytes) || bytes == text.len(), "{text} {max}");

                let (start, cols) = fit_end(text, max);
                assert_eq!(width(&text[start..]), cols, "{text} {max}");
                assert!(cols <= max);
                let before = all.iter().rev().find(|c| c.start < start);
                assert!(before.is_none_or(|c| cols + c.width > max), "{text} {max}");
            }
        }
    }
}
