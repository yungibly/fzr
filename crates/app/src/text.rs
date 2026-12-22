//! Small helpers on top of `fzr_tui::text`.
pub use fzr_tui::text::{clusters, fit, fit_end, width};
use std::borrow::Cow;

/// Bytes as text; invalid sequences become U+FFFD, as fzf shows them.
pub fn lossy(bytes: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(bytes)
}

/// `s` repeated to cover exactly `columns`, blank where it does not divide.
pub fn repeat(s: &str, columns: usize) -> String {
    let w = width(s);
    if w == 0 {
        return String::new();
    }
    let mut out = s.repeat(columns / w);
    out.push_str(&" ".repeat(columns % w));
    out
}

pub fn first_line(s: &str) -> &str {
    s.split('\n').next().unwrap_or("")
}

/// Replaces tabs with spaces up to the next tab stop. `column` is where the
/// text starts.
pub fn expand_tabs(s: &str, mut column: usize, tabstop: usize) -> Cow<'_, str> {
    if !s.contains('\t') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + tabstop);
    for (i, part) in s.split('\t').enumerate() {
        if i > 0 {
            let n = tabstop - column % tabstop;
            out.extend(std::iter::repeat_n(' ', n));
            column += n;
        }
        out.push_str(part);
        column += width(part);
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_and_tabs() {
        assert_eq!(repeat("─", 3), "───");
        assert_eq!(repeat("ab", 5), "abab ");
        assert_eq!(repeat("", 5), "");
        assert_eq!(expand_tabs("a\tb\t한\tc", 0, 4), "a   b   한  c");
        assert_eq!(expand_tabs("\tx", 3, 8), "     x");
    }
}
