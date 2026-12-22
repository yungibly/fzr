//! The query language. Port of fzf's src/pattern.go (MIT, Copyright (c)
//! 2013-2026 Junegunn Choi).
use crate::algo::{Algo, Kind, Match, Needle, Scratch, Text};
use crate::chars;
use crate::{Case, Options};
use unicode_normalization::{UnicodeNormalization, is_nfc, is_nfd};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Term {
    pub kind: Kind,
    pub inverse: bool,
    pub text: Vec<u32>,
    /// The decomposed form of `text`, tried where `text` does not match.
    pub alt: Option<Vec<u32>>,
    pub case_sensitive: bool,
    pub normalize: bool,
}

impl Term {
    /// The needles to try in turn: the text and, if it differs, its
    /// decomposed form.
    pub fn needles(&self) -> impl Iterator<Item = Needle<'_>> {
        [Some(&self.text), self.alt.as_ref()].into_iter().flatten().map(|text| Needle {
            kind: self.kind,
            text,
            case_sensitive: self.case_sensitive,
            normalize: self.normalize,
        })
    }

    /// Whether every item that contains `self` also contains `other`, leaving
    /// `inverse` aside. May say no when the answer is yes.
    fn implies(&self, other: &Term) -> bool {
        use Kind::*;
        if other.case_sensitive && !self.case_sensitive || self.normalize && !other.normalize {
            return false;
        }
        // Where fuzzy terms alone tell characters from their lowercase forms.
        let is_peculiar = |c: &u32| *c >= 128 && !chars::is_lowercase_of_capitals(*c);
        if other.kind == Kind::Fuzzy && other.needles().any(|n| n.text.iter().any(is_peculiar)) {
            return false;
        }
        let covers = |a: &[u32], b: &[u32]| match (self.kind, other.kind) {
            (_, Fuzzy) => {
                let mut rest = a.iter();
                b.iter().all(|c| rest.any(|x| x == c))
            }
            (Exact | Boundary | Prefix | Suffix | Equal, Exact) => {
                a.windows(b.len()).any(|w| w == b)
            }
            (Prefix | Equal, Prefix) => a.starts_with(b),
            (Suffix | Equal, Suffix) => a.ends_with(b),
            (Boundary, Boundary) | (Equal, Equal) => a == b,
            _ => false,
        };
        self.needles().all(|a| other.needles().any(|b| covers(a.text, b.text)))
    }
}

/// Terms joined by `|`.
pub type TermSet = Vec<Term>;

/// A parsed query: an item matches if it matches every set. Equal patterns
/// select and score items equally.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pattern {
    pub sets: Vec<TermSet>,
}

/// The canonical composition of the query and whether to look for its
/// decomposition too. A query in neither form is left as it is, for instance
/// one with U+212B, which composition would replace.
fn compose(s: &str) -> (String, bool) {
    if s.is_ascii() || is_nfc(s) || is_nfd(s) { (s.nfc().collect(), true) } else { (s.into(), false) }
}

fn decomposed(s: &str) -> Option<Vec<u32>> {
    let d: Vec<u32> = if s.is_ascii() { return None } else { s.nfd().map(u32::from).collect() };
    (!d.iter().copied().eq(s.chars().map(u32::from))).then_some(d)
}

fn runes(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

fn lowercase(s: &str) -> String {
    s.chars().map(|c| char::from_u32(chars::to_lower(c as u32)).unwrap_or(c)).collect()
}

fn is_normalized(s: &str) -> bool {
    s.chars().all(|c| chars::normalize(c as u32) == c as u32)
}

fn is_case_sensitive(case: Case, text: &str, lower: &str) -> bool {
    case == Case::Respect || case == Case::Smart && text != lower
}

impl Pattern {
    pub fn parse(opts: &Options, query: &str) -> Pattern {
        if opts.extended {
            let mut q = query.trim_start_matches(' ');
            while q.ends_with(' ') && !q.ends_with("\\ ") {
                q = &q[..q.len() - 1];
            }
            return Pattern { sets: parse_terms(opts, q) };
        }
        let (query, both_forms) =
            if opts.literal { (query.into(), false) } else { compose(query) };
        let lower = lowercase(&query);
        let case_sensitive = is_case_sensitive(opts.case, &query, &lower);
        let normalize = !opts.literal && is_normalized(&lower);
        let text = if case_sensitive { query } else { lower };
        if text.is_empty() {
            return Pattern { sets: Vec::new() };
        }
        let term = Term {
            kind: if opts.exact { Kind::Exact } else { Kind::Fuzzy },
            inverse: false,
            text: runes(&text),
            alt: if both_forms { decomposed(&text) } else { None },
            case_sensitive,
            normalize,
        };
        Pattern { sets: vec![vec![term]] }
    }

    /// Matches everything, in the original order.
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// Results of a query with only inverse terms stay in the original order.
    pub fn is_sortable(&self) -> bool {
        self.sets.iter().flatten().any(|t| !t.inverse)
    }

    /// Whether every item this matches is also matched by `other`. May say no
    /// when the answer is yes.
    pub fn narrows(&self, other: &Pattern) -> bool {
        let term_implies = |a: &Term, b: &Term| match (a.inverse, b.inverse) {
            (false, false) => a.implies(b),
            (true, true) => b.implies(a),
            _ => false,
        };
        let set_implies =
            |a: &TermSet, b: &TermSet| a.iter().all(|x| b.iter().any(|y| term_implies(x, y)));
        other.sets.iter().all(|b| self.sets.iter().any(|a| set_implies(a, b)))
    }

    /// Matches one item, given as the parts to search and the position of each
    /// in the item. Appends the extent of each set's match to `spans` and
    /// returns the score. `pos` receives all matched characters, unordered;
    /// `exact_start` asks for the true start of fuzzy matches.
    pub fn find<T: Text>(
        &self,
        algo: &Algo,
        parts: &[(T, usize)],
        exact_start: bool,
        spans: &mut Vec<(usize, usize)>,
        mut pos: Option<&mut Vec<u32>>,
        scratch: &mut Scratch,
    ) -> Option<i64> {
        let mut buf = std::mem::take(&mut scratch.matched);
        let mut total = 0;
        for set in &self.sets {
            let mut matched = None;
            for term in set {
                let found = term.needles().find_map(|needle| {
                    parts.iter().find_map(|&(text, offset)| {
                        buf.clear();
                        let want = (exact_start || pos.is_some()).then_some(&mut buf);
                        algo.find(text, &needle, want, scratch).map(|m| (m, offset))
                    })
                });
                match found {
                    Some(_) if term.inverse => {}
                    Some((Match { start, end, score }, offset)) => {
                        matched = Some((start + offset, end + offset, score));
                        if let Some(pos) = pos.as_mut() {
                            if term.kind == Kind::Fuzzy {
                                pos.extend(buf.iter().map(|p| p + offset as u32));
                            } else {
                                pos.extend((start + offset) as u32..(end + offset) as u32);
                            }
                        }
                        break;
                    }
                    None if term.inverse => matched = Some((0, 0, 0)),
                    None => {}
                }
            }
            let Some((start, end, score)) = matched else {
                scratch.matched = buf;
                return None;
            };
            spans.push((start, end));
            total += score;
        }
        scratch.matched = buf;
        Some(total)
    }
}

fn parse_terms(opts: &Options, query: &str) -> Vec<TermSet> {
    // The query is composed so that what it is extended to while a character
    // is being typed in decomposed form still narrows the earlier results.
    let (query, both_forms) = if opts.literal { (query.into(), false) } else { compose(query) };
    let query = query.replace("\\ ", "\t");
    let mut sets = Vec::new();
    let mut set = TermSet::new();
    let (mut switch_set, mut after_bar) = (false, false);
    for token in query.split(' ').filter(|t| !t.is_empty()) {
        let token = token.replace('\t', " ");
        let lower = lowercase(&token);
        let case_sensitive = is_case_sensitive(opts.case, &token, &lower);
        let normalize = !opts.literal && is_normalized(&lower);
        let mut text = if case_sensitive { &token[..] } else { &lower[..] };
        let mut kind = if opts.exact { Kind::Exact } else { Kind::Fuzzy };

        if !set.is_empty() && !after_bar && text == "|" {
            switch_set = false;
            after_bar = true;
            continue;
        }
        after_bar = false;

        let inverse = text.starts_with('!');
        if inverse {
            kind = Kind::Exact;
            text = &text[1..];
        }
        if text != "$" && text.ends_with('$') {
            kind = Kind::Suffix;
            text = &text[..text.len() - 1];
        }
        if text.len() > 2 && text.starts_with('\'') && text.ends_with('\'') {
            kind = Kind::Boundary;
            text = &text[1..text.len() - 1];
        } else if text.starts_with('\'') {
            // Flips exactness.
            kind = if !opts.exact && !inverse { Kind::Exact } else { Kind::Fuzzy };
            text = &text[1..];
        } else if text.starts_with('^') {
            kind = if kind == Kind::Suffix { Kind::Equal } else { Kind::Prefix };
            text = &text[1..];
        }
        if text.is_empty() {
            continue;
        }
        if switch_set {
            sets.push(std::mem::take(&mut set));
        }
        let mut term_text = runes(text);
        if normalize {
            term_text.iter_mut().for_each(|c| *c = chars::normalize(*c));
        }
        set.push(Term {
            kind,
            inverse,
            text: term_text,
            alt: if both_forms { decomposed(text) } else { None },
            case_sensitive,
            normalize,
        });
        switch_set = true;
    }
    if !set.is_empty() {
        sets.push(set);
    }
    sets
}
