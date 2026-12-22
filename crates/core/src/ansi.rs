//! ANSI escape sequences in input text.
use crate::style::{Span, Style};

/// Removes escape sequences from `line`, appending the visible bytes to `out`
/// and the resulting colours to `spans` (offsets relative to where `out` was
/// on entry). `state` carries the style across lines, as fzf does.
// Placeholder: the core owner implements it.
pub fn strip(line: &[u8], state: &mut Style, out: &mut Vec<u8>, spans: &mut Vec<Span>) {
    let _ = (state, spans);
    out.extend_from_slice(line);
}
