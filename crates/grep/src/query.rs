//! Turns a query into a search plan: a literal every matching line contains,
//! a regex, or both.
use regex_automata::meta::{self, Regex};
use regex_automata::{Input, Span};
use regex_syntax::ParserBuilder;
use regex_syntax::hir::{Class, ClassBytes, ClassBytesRange, ClassUnicode, ClassUnicodeRange};
use regex_syntax::hir::{Hir, HirKind, Look};
use std::ops::Range;
use std::sync::OnceLock;

use crate::scan::Needle;
use crate::{Case, GrepError, GrepOptions};

pub use regex_automata::meta::Cache;

/// Everything that decides which lines match.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Key {
    query: String,
    regex: bool,
    word: bool,
    ignore_case: bool,
}

pub struct Plan {
    key: Key,
    /// Occurs in every matching line, except in units with [`odd case`]
    /// letters if `folds_oddly`.
    ///
    /// [`odd case`]: crate::text::Unit::odd_case
    pub literal: Option<Needle>,
    /// Whether a line with the literal matches only if the regex says so.
    pub verify: bool,
    /// The literal has an `s` or `k`, for which it misses an exotic case.
    pub folds_oddly: bool,
    /// The regex looks for word boundaries, which its fast engines can do only
    /// in ASCII text.
    pub word_boundaries: bool,
    /// The regex, compiled when first needed.
    hir: Hir,
    regex: OnceLock<Regex>,
}

/// How the matches of one plan relate to those of another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Relation {
    Same,
    /// Every match of the new plan is on a line that the old one matched.
    Narrower,
    Unrelated,
}

impl Plan {
    /// None if nothing can match.
    pub fn new(query: &str, opts: &GrepOptions) -> Result<Option<Plan>, GrepError> {
        if query.is_empty() || !opts.regex && query.contains('\n') {
            return Ok(None);
        }
        let ignore_case = match opts.case {
            Case::Ignore => true,
            Case::Respect => false,
            Case::Smart if opts.regex => !has_uppercase_literal(query),
            Case::Smart => !query.chars().any(char::is_uppercase),
        };
        let pattern = if opts.regex { query } else { &regex_syntax::escape(query) };
        let mut hir = without_newline(parse(pattern, ignore_case)?)?;
        // For the literal, letters must not have become two-case classes yet.
        let plain = parse(pattern, false)?;
        let literal = required(&plain, ignore_case).map(|l| Needle::new(&l, ignore_case));
        let complete = match (&literal, plain.kind()) {
            (Some(l), HirKind::Literal(whole)) => l.len() == whole.0.len(),
            _ => false,
        };
        if opts.word {
            let (start, end) = (Look::WordStartHalfUnicode, Look::WordEndHalfUnicode);
            hir = Hir::concat(vec![Hir::look(start), hir, Hir::look(end)]);
        }
        let folds_oddly = ignore_case
            && literal.as_ref().is_some_and(|l| l.bytes().iter().any(|b| matches!(b, b's' | b'k')));
        let word_boundaries = hir.properties().look_set().contains_word_unicode();
        let key = Key { query: query.into(), regex: opts.regex, word: opts.word, ignore_case };
        let plan = Plan {
            key,
            literal,
            verify: !complete || opts.word,
            folds_oddly,
            word_boundaries,
            hir,
            regex: OnceLock::new(),
        };
        if opts.regex && plan.verify {
            // Find out now if it is too large.
            let _ = plan.regex.set(plan.compile()?);
        }
        Ok(Some(plan))
    }

    fn compile(&self) -> Result<Regex, GrepError> {
        meta::Builder::new()
            .configure(Regex::config().utf8_empty(false).nfa_size_limit(Some(20 << 20)))
            .build_from_hir(&self.hir)
            .map_err(|e| GrepError::Regex(one_line(&e.to_string())))
    }

    pub fn regex(&self) -> &Regex {
        // Only an escaped literal gets here uncompiled. It is as long as what
        // the user typed or pasted, so an error means a query of megabytes;
        // matching nothing is a fair answer to that.
        self.regex.get_or_init(|| {
            self.compile().unwrap_or_else(|_| {
                Regex::builder().build_from_hir(&Hir::fail()).expect("the empty class is valid")
            })
        })
    }

    /// First regex match inside `range` of `text`.
    pub fn regex_find(
        &self,
        cache: &mut Option<Cache>,
        text: &[u8],
        range: Range<usize>,
    ) -> Option<Range<usize>> {
        let regex = self.regex();
        let cache = cache.get_or_insert_with(|| regex.create_cache());
        let input = Input::new(text).span(Span::from(range));
        Some(regex.search_with(cache, &input)?.range())
    }

    pub fn relation(&self, old: &Plan) -> Relation {
        if self.key == old.key {
            return Relation::Same;
        }
        let (Some(new), Some(prev)) = (&self.literal, &old.literal) else {
            return Relation::Unrelated;
        };
        if old.verify || self.key.ignore_case && !old.key.ignore_case {
            return Relation::Unrelated;
        }
        let contains = if old.key.ignore_case && !self.key.ignore_case {
            memchr::memmem::find(&new.bytes().to_ascii_lowercase(), prev.bytes())
        } else {
            memchr::memmem::find(new.bytes(), prev.bytes())
        };
        if contains.is_some() { Relation::Narrower } else { Relation::Unrelated }
    }
}

fn parse(pattern: &str, ignore_case: bool) -> Result<Hir, GrepError> {
    ParserBuilder::new()
        .utf8(false)
        .multi_line(true)
        .case_insensitive(ignore_case)
        .build()
        .parse(pattern)
        .map_err(|e| {
            let (kind, span) = match &e {
                regex_syntax::Error::Parse(e) => (e.kind().to_string(), *e.span()),
                regex_syntax::Error::Translate(e) => (e.kind().to_string(), *e.span()),
                _ => return GrepError::Regex(one_line(&e.to_string())),
            };
            GrepError::Regex(format!("{kind} at column {}", span.start.column))
        })
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether the regex mentions an upper case letter as such, rather than in
/// something like `\S` or `\pL`.
fn has_uppercase_literal(pattern: &str) -> bool {
    use regex_syntax::ast::{Ast, ClassSetItem, Visitor, parse::Parser, visit};
    struct Find(bool);
    impl Visitor for Find {
        type Output = bool;
        type Err = ();
        fn finish(self) -> Result<bool, ()> {
            Ok(self.0)
        }
        fn visit_pre(&mut self, ast: &Ast) -> Result<(), ()> {
            if let Ast::Literal(l) = ast {
                self.0 |= l.c.is_uppercase();
            }
            Ok(())
        }
        fn visit_class_set_item_pre(&mut self, item: &ClassSetItem) -> Result<(), ()> {
            match item {
                ClassSetItem::Literal(l) => self.0 |= l.c.is_uppercase(),
                ClassSetItem::Range(r) => {
                    self.0 |= r.start.c.is_uppercase() || r.end.c.is_uppercase()
                }
                _ => {}
            }
            Ok(())
        }
    }
    Parser::new().parse(pattern).is_ok_and(|ast| visit(&ast, Find(false)) == Ok(true))
}

/// Makes sure that no match spans lines: classes such as `\s` lose the line
/// feed, and asking for one outright is an error.
fn without_newline(hir: Hir) -> Result<Hir, GrepError> {
    let error =
        || Err(GrepError::Regex("a line feed cannot match, lines are searched one by one".into()));
    let all = |v: Vec<Hir>| v.into_iter().map(without_newline).collect::<Result<Vec<_>, _>>();
    Ok(match hir.into_kind() {
        HirKind::Empty => Hir::empty(),
        HirKind::Look(look) => Hir::look(look),
        HirKind::Literal(l) if l.0.contains(&b'\n') => return error(),
        HirKind::Literal(l) => Hir::literal(l.0),
        HirKind::Class(Class::Unicode(mut c)) => {
            let never = c.ranges().is_empty();
            c.difference(&ClassUnicode::new([ClassUnicodeRange::new('\n', '\n')]));
            if c.ranges().is_empty() && !never {
                return error();
            }
            Hir::class(Class::Unicode(c))
        }
        HirKind::Class(Class::Bytes(mut c)) => {
            let never = c.ranges().is_empty();
            c.difference(&ClassBytes::new([ClassBytesRange::new(b'\n', b'\n')]));
            if c.ranges().is_empty() && !never {
                return error();
            }
            Hir::class(Class::Bytes(c))
        }
        HirKind::Repetition(mut r) => {
            r.sub = Box::new(without_newline(*r.sub)?);
            Hir::repetition(r)
        }
        HirKind::Capture(mut c) => {
            c.sub = Box::new(without_newline(*c.sub)?);
            Hir::capture(c)
        }
        HirKind::Concat(v) => Hir::concat(all(v)?),
        HirKind::Alternation(v) => Hir::alternation(all(v)?),
    })
}

/// The longest string that every match contains, if `hir` makes that plain.
fn required(hir: &Hir, ignore_case: bool) -> Option<Vec<u8>> {
    match hir.kind() {
        HirKind::Literal(l) if ignore_case => ascii_folding_run(&l.0),
        HirKind::Literal(l) => Some(l.0.to_vec()),
        HirKind::Capture(c) => required(&c.sub, ignore_case),
        HirKind::Repetition(r) if r.min > 0 => required(&r.sub, ignore_case),
        HirKind::Concat(v) => {
            v.iter().filter_map(|h| required(h, ignore_case)).max_by_key(|l| l.len())
        }
        _ => None,
    }
}

/// The longest part of `literal` for which ignoring case means ignoring it in
/// ASCII letters: other characters may not have case variants at all.
fn ascii_folding_run(literal: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(literal).ok()?;
    let fixed = |c: char| {
        let mut class = ClassUnicode::new([ClassUnicodeRange::new(c, c)]);
        class.try_case_fold_simple().is_ok() && class.ranges() == [ClassUnicodeRange::new(c, c)]
    };
    text.split(|c: char| !c.is_ascii() && !fixed(c))
        .max_by_key(|run| run.len())
        .filter(|run| !run.is_empty())
        .map(|run| run.as_bytes().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(regex: bool, case: Case, word: bool) -> GrepOptions {
        GrepOptions { regex, case, word, max_per_file: None }
    }
    fn plan(query: &str, regex: bool, case: Case) -> Plan {
        Plan::new(query, &opts(regex, case, false)).unwrap().unwrap()
    }
    fn literal(query: &str, regex: bool) -> (Option<String>, bool) {
        let p = plan(query, regex, Case::Smart);
        (p.literal.map(|l| String::from_utf8(l.bytes().to_vec()).unwrap()), p.verify)
    }

    #[test]
    fn literals() {
        let some = |s: &str| Some(s.to_string());
        assert_eq!(literal("a.b", false), (some("a.b"), false));
        assert_eq!(literal("a.bc", true), (some("bc"), true));
        assert_eq!(literal(r"a\.b", true), (some("a.b"), false));
        assert_eq!(literal(r"func\s+(new|with)_x", true), (some("func"), true));
        assert_eq!(literal(r"(foo)+x?", true), (some("foo"), true));
        assert_eq!(literal(r"(foo)*x?", true), (None, true));
        assert_eq!(literal("foo|bar", true), (None, true));
        assert_eq!(literal("(?i)Foo", true), (None, true));
        // 'ö' has an upper case; the ideographs do not.
        assert_eq!(literal("schön", false), (some("sch"), true));
        assert_eq!(literal("Schön", false), (some("Schön"), false));
        assert_eq!(literal("日本 go", false), (some("日本 go"), false));
        assert_eq!(literal("ö", false), (None, true));
    }

    #[test]
    fn smart_case() {
        let ignores = |q, regex| plan(q, regex, Case::Smart).key.ignore_case;
        assert!(ignores("foo", false) && !ignores("Foo", false) && !ignores("é É", false));
        assert!(ignores(r"foo\S\W\pL\B", true));
        assert!(!ignores(r"foo\SX", true) && !ignores("[A-Z]x", true) && !ignores(r"\x41", true));
        assert!(plan("Foo", false, Case::Ignore).key.ignore_case);
        assert!(!plan("foo", false, Case::Respect).key.ignore_case);
    }

    #[test]
    fn relations() {
        use Relation::*;
        let rel = |new: &Plan, old: &Plan| new.relation(old);
        let smart = |q| plan(q, false, Case::Smart);
        let regex = |q| plan(q, true, Case::Smart);
        assert_eq!(rel(&smart("foo"), &smart("foo")), Same);
        assert_eq!(rel(&smart("foo"), &smart("fo")), Narrower);
        assert_eq!(rel(&smart("foo"), &smart("oo")), Narrower);
        assert_eq!(rel(&smart("fo"), &smart("foo")), Unrelated);
        assert_eq!(rel(&smart("Foo"), &smart("foo")), Narrower);
        assert_eq!(rel(&smart("foo bar"), &smart("Foo")), Unrelated);
        assert_eq!(rel(&smart("fooB"), &smart("oo")), Narrower);
        assert_eq!(rel(&regex(r"foo\w+"), &smart("foo")), Narrower);
        assert_eq!(rel(&regex(r"foo\w+"), &regex("foo")), Narrower);
        // The old plan's matches are fewer than the lines with its literal.
        assert_eq!(rel(&regex(r"foo\w+x"), &regex(r"foo\w+")), Unrelated);
        assert_eq!(rel(&smart("schönes"), &smart("schön")), Unrelated);
        let word = |q| Plan::new(q, &opts(false, Case::Smart, true)).unwrap().unwrap();
        assert_eq!(rel(&word("foo"), &smart("foo")), Narrower);
        assert_eq!(rel(&smart("foo"), &word("foo")), Unrelated);
    }

    #[test]
    fn errors_fit_on_a_line() {
        for (q, want) in [
            ("foo(", "unclosed group at column 4"),
            ("a**b[", "unclosed character class at column 5"),
            (r"a\nb", "a line feed cannot match, lines are searched one by one"),
            (r"x\p{Foo}", "Unicode property not found at column 2"),
        ] {
            let Err(GrepError::Regex(e)) = Plan::new(q, &opts(true, Case::Smart, false)) else {
                panic!("{q} compiled")
            };
            assert_eq!(e, want, "{q}");
        }
        let huge = Plan::new(r"\w{5000}{50}", &opts(true, Case::Smart, false));
        assert!(matches!(huge, Err(GrepError::Regex(e)) if !e.contains('\n')));
    }
}
