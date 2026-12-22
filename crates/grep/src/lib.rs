//! Searches file contents as the user types. See DESIGN.md.
//!
//! A [`GrepSession`] reads all files into memory in the background, as far as
//! its budget allows. A search goes through that memory in the order of the
//! file list. When the query extends an earlier one, only the lines that
//! matched before are looked at. Results are shown before anything touches
//! the disk; the same call then looks for files that have changed since they
//! were read and corrects the results.
mod cells;
mod files;
mod items;
mod lines;
mod memo;
mod query;
mod scan;
mod session;
mod text;

pub use session::{GrepSession, Lister};

/// When upper and lower case are the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Case {
    /// Unless the query has an upper case letter.
    #[default]
    Smart,
    Ignore,
    Respect,
}

#[derive(Clone, Debug, Default)]
pub struct GrepOptions {
    /// The query is a regex rather than a literal string.
    pub regex: bool,
    pub case: Case,
    /// Matches must not be part of a longer word.
    pub word: bool,
    /// Lines shown for each file.
    pub max_per_file: Option<usize>,
}

/// What a search did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GrepStats {
    /// Items now in the store, not counting killed ones.
    pub matches: usize,
    /// Text files the results cover.
    pub files: usize,
    /// There were more matches than the session's limit.
    pub limited: bool,
    /// The search was cancelled, so results are missing.
    pub cancelled: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GrepError {
    /// The query is not a valid regex. The message fits on one line.
    Regex(String),
    /// There are no files to search.
    List(String),
}

impl std::fmt::Display for GrepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GrepError::Regex(m) => write!(f, "invalid regex: {m}"),
            GrepError::List(m) => write!(f, "cannot list files: {m}"),
        }
    }
}

impl std::error::Error for GrepError {}
