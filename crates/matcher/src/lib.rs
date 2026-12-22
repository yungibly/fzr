//! Search: which items match a query, and in which order. Matches, ranks and
//! highlights exactly as fzf does.
mod algo;
mod ascii;
mod chars;
mod chunk;
pub mod fields;
mod go_regex;
mod kernel;
mod pattern;
mod query;
mod rank;
mod results;
mod searcher;
#[cfg(test)]
#[path = "kernel/tests.rs"]
mod kernel_tests;
#[cfg(test)]
mod tests;
#[rustfmt::skip]
mod unicode_data;

pub use chars::to_valid;
pub use fields::{Delimiter, Range};
pub use fzr_core::kernel::Scheme;
pub use results::Results;
pub use searcher::Searcher;

/// When a search ignores case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Case {
    /// Unless the term contains an uppercase letter.
    #[default]
    Smart,
    Ignore,
    Respect,
}

/// What decides between items of equal score, in order; the item's position
/// always comes last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Criterion {
    /// Shorter items.
    Length,
    /// A shorter stretch of non-blank characters around the match.
    Chunk,
    /// A match in, and close to the start of, the file name.
    Pathname,
    /// A match closer to the beginning.
    Begin,
    /// A match closer to the end.
    End,
    /// Nothing further.
    Index,
}

impl Criterion {
    /// The criteria a scheme uses unless `--tiebreak` is given.
    pub fn defaults(scheme: Scheme) -> Vec<Criterion> {
        match scheme {
            Scheme::Default => vec![Criterion::Length],
            Scheme::Path => vec![Criterion::Pathname, Criterion::Length],
            Scheme::History => vec![],
        }
    }

    /// The value of `--tiebreak`.
    pub fn parse_list(s: &str) -> Result<Vec<Criterion>, String> {
        let mut list = Vec::new();
        for name in s.to_lowercase().split(',') {
            let c = match name {
                "length" => Criterion::Length,
                "chunk" => Criterion::Chunk,
                "pathname" => Criterion::Pathname,
                "begin" => Criterion::Begin,
                "end" => Criterion::End,
                "index" => Criterion::Index,
                _ => return Err(format!("invalid sort criterion: {name}")),
            };
            if list.contains(&c) {
                return Err(format!("duplicate sort criteria: {name}"));
            }
            if list.contains(&Criterion::Index) {
                return Err("index should be the last criterion".into());
            }
            list.push(c);
        }
        if list.iter().filter(|c| **c != Criterion::Index).count() > 3 {
            return Err(format!("at most 3 tiebreaks are allowed: {s}"));
        }
        Ok(list)
    }
}

/// How to search. The defaults are those of fzf.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub scheme: Scheme,
    /// `--exact`: terms are exact unless quoted.
    pub exact: bool,
    /// `--extended`: queries have the syntax described in fzf's manual.
    pub extended: bool,
    pub case: Case,
    /// `--literal`: do not treat accented letters as the plain ones.
    pub literal: bool,
    pub algo_v1: bool,
    pub sort: bool,
    /// Later items first.
    pub tac: bool,
    pub tiebreak: Vec<Criterion>,
    /// Fields to search; empty means the whole line.
    pub nth: Vec<Range>,
    pub delimiter: Delimiter,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            scheme: Scheme::Default,
            exact: false,
            extended: true,
            case: Case::Smart,
            literal: false,
            algo_v1: false,
            sort: true,
            tac: false,
            tiebreak: Criterion::defaults(Scheme::Default),
            nth: Vec::new(),
            delimiter: Delimiter::Awk,
        }
    }
}
