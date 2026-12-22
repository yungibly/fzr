use crate::load::Facts;
use fzr_core::Span;
use std::path::PathBuf;
use std::sync::Arc;

/// One line, ready to draw: no control characters, tabs expanded. Spans are
/// sorted, disjoint and on character boundaries; gaps have the default style.
/// Only text that brings its own colours may have an empty span with
/// `Attr::FULL_BG` at its end, which fills the rest of the row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line {
    pub text: String,
    pub spans: Vec<Span>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Request {
    /// Relative paths start at the working directory.
    pub path: PathBuf,
    /// The line to focus, counting from 1 as grep does.
    pub line: Option<usize>,
}

/// What a [`Doc`] describes. Line numbers make sense only for `Text`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Text,
    /// A description and the start of a hex dump.
    Binary,
    /// A listing.
    Directory,
    /// A remark: the file is empty.
    Empty,
    /// A remark: a pipe, socket or device, which is never opened.
    Special,
    /// The reason why there is nothing to show.
    Error,
}

/// A window of a file's lines. See the crate documentation.
#[derive(Clone, Debug, Default)]
pub struct Doc {
    pub lines: Vec<Line>,
    /// Whether the file goes on after the last of `lines`.
    pub truncated: bool,
    /// Index into `lines` of the line that `Request::line` names, if the
    /// window holds it.
    pub focus: Option<usize>,
    /// Number of the line that `lines[0]` holds, counting from 0.
    pub first: usize,
    pub kind: Kind,
    pub(crate) facts: Option<Arc<Facts>>,
}

impl Doc {
    /// A complete document made of `lines`, for text that is not a file.
    pub fn new(lines: Vec<Line>) -> Self {
        Doc { lines, ..Doc::default() }
    }

    /// The line with this number, counting from 0 at the top of the file.
    pub fn line(&self, number: usize) -> Option<&Line> {
        self.lines.get(number.checked_sub(self.first)?)
    }

    /// One more than the number of the last line held.
    pub fn end(&self) -> usize {
        self.first + self.lines.len()
    }

    /// Number of lines in the whole file. Not known at first for files that
    /// are longer than the window; `notify` runs when it becomes known.
    pub fn total(&self) -> Option<usize> {
        if !self.truncated {
            return Some(self.end());
        }
        self.facts.as_ref()?.total()
    }

    /// Name of the language used for highlighting.
    pub fn language(&self) -> Option<&'static str> {
        self.facts.as_ref()?.language()
    }

    /// Memory held by the lines, roughly.
    pub(crate) fn bytes(&self) -> usize {
        let line = |l: &Line| {
            size_of::<Line>() + l.text.capacity() + l.spans.capacity() * size_of::<Span>() + 16
        };
        size_of::<Doc>() + self.lines.iter().map(line).sum::<usize>()
    }
}
