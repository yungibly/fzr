//! Compiles Go regular expressions, as `--delimiter` takes them, with the
//! `regex` crate. The two dialects differ in what `\d`, `\s` and `\w` cover, in
//! which characters are special inside brackets, in how a stray `{` is read,
//! and in what counts as an error.
use regex::Regex;
use std::fmt::Write;

/// `None` if Go would reject the pattern.
pub fn compile(pattern: &str) -> Option<Regex> {
    let mut p = Parser { rest: pattern, out: String::new() };
    p.pattern()?;
    Regex::new(&p.out).ok()
}

struct Parser<'a> {
    rest: &'a str,
    out: String,
}

const DIGIT: &str = "0-9";
const SPACE: &str = r"\t\n\f\r ";
const WORD: &str = "0-9A-Za-z_";

impl<'a> Parser<'a> {
    fn eat(&mut self, prefix: &str) -> bool {
        let rest = self.rest.strip_prefix(prefix);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.rest.chars().next()?;
        self.rest = &self.rest[c.len_utf8()..];
        Some(c)
    }

    /// Splits off everything up to and including `end`.
    fn until(&mut self, end: &str) -> Option<&'a str> {
        let (head, tail) = self.rest.split_once(end)?;
        self.rest = tail;
        Some(head)
    }

    fn literal(&mut self, c: char) {
        if c.is_ascii_alphanumeric() {
            self.out.push(c);
        } else {
            write!(self.out, "\\x{{{:X}}}", c as u32).unwrap();
        }
    }

    fn pattern(&mut self) -> Option<()> {
        // Go does not let one repetition follow another directly.
        let mut repeated = false;
        while !self.rest.is_empty() {
            let mut repeats = false;
            if self.eat("\\Q") {
                let quoted = self.until("\\E").unwrap_or_else(|| std::mem::take(&mut self.rest));
                quoted.chars().for_each(|c| self.literal(c));
            } else if self.rest.starts_with('\\') {
                self.escape_outside_class()?;
            } else if self.eat("(?") {
                self.group()?;
            } else if self.eat("[") {
                self.class()?;
            } else if let Some(n) = self.repetition()? {
                if repeated {
                    return None;
                }
                repeats = true;
                self.out.push_str(&self.rest[..n]);
                self.rest = &self.rest[n..];
                if self.eat("?") {
                    self.out.push('?');
                }
            } else {
                match self.next()? {
                    c @ ('(' | ')' | '|' | '^' | '$' | '.') => self.out.push(c),
                    c => self.literal(c),
                }
            }
            repeated = repeats;
        }
        Some(())
    }

    /// Length of the repetition operator that comes next, if one does.
    fn repetition(&self) -> Option<Option<usize>> {
        if self.rest.starts_with(['*', '+', '?']) {
            return Some(Some(1));
        }
        let Some((inner, _)) = self.rest.strip_prefix('{').and_then(|r| r.split_once('}')) else {
            return Some(None);
        };
        let number = |s: &str| {
            let ok = s.bytes().all(|b| b.is_ascii_digit()) && !s.is_empty();
            (ok && (s.len() == 1 || !s.starts_with('0'))).then(|| s.parse().unwrap_or(u32::MAX))
        };
        let (min, max) = match inner.split_once(',') {
            None => (number(inner), number(inner)),
            Some((min, "")) => (number(min), Some(0)),
            Some((min, max)) => (number(min), number(max)),
        };
        let (Some(min), Some(max)) = (min, max) else { return Some(None) };
        let unbounded = inner.ends_with(',');
        if min > 1000 || max > 1000 || !unbounded && min > max {
            return None;
        }
        Some(Some(inner.len() + 2))
    }

    /// After `(?`: a named group, or flags.
    fn group(&mut self) -> Option<()> {
        self.out.push_str("(?");
        if self.eat("P<") || self.eat("<") {
            let name = self.until(">")?;
            write!(self.out, "P<{name}>").unwrap();
            return Some(());
        }
        loop {
            let c = self.next()?;
            if !matches!(c, 'i' | 'm' | 's' | 'U' | '-' | ':' | ')') {
                return None;
            }
            self.out.push(c);
            if matches!(c, ':' | ')') {
                return Some(());
            }
        }
    }

    fn escape_outside_class(&mut self) -> Option<()> {
        for (escape, rust) in
            [("\\A", r"\A"), ("\\z", r"\z"), ("\\b", r"(?-u:\b)"), ("\\B", r"(?-u:\B)")]
        {
            if self.eat(escape) {
                self.out.push_str(rust);
                return Some(());
            }
        }
        if let Some((set, negated)) = self.perl_class() {
            write!(self.out, "[{}{set}]", if negated { "^" } else { "" }).unwrap();
        } else if !self.unicode_class()? {
            let c = self.escaped_char()?;
            self.literal(c);
        }
        Some(())
    }

    fn perl_class(&mut self) -> Option<(&'static str, bool)> {
        [("\\d", DIGIT), ("\\s", SPACE), ("\\w", WORD), ("\\D", DIGIT), ("\\S", SPACE), ("\\W", WORD)]
            .into_iter()
            .find(|(escape, _)| self.eat(escape))
            .map(|(escape, set)| (set, escape.as_bytes()[1].is_ascii_uppercase()))
    }

    /// `\pN`, `\p{Greek}`, `\P{Greek}` or `\p{^Greek}`.
    fn unicode_class(&mut self) -> Option<bool> {
        let mut negated = self.rest.starts_with("\\P");
        if !self.eat("\\p") && !self.eat("\\P") {
            return Some(false);
        }
        let mut name = if self.eat("{") { self.until("}")? } else { &self.rest[..0] };
        if name.is_empty() {
            let start = self.rest;
            name = &start[..self.next()?.len_utf8()];
        }
        if let Some(rest) = name.strip_prefix('^') {
            (name, negated) = (rest, !negated);
        }
        write!(self.out, "\\{}{{{name}}}", if negated { 'P' } else { 'p' }).unwrap();
        Some(true)
    }

    fn escaped_char(&mut self) -> Option<char> {
        self.next();
        Some(match self.next()? {
            'a' => '\x07',
            'f' => '\x0C',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'v' => '\x0B',
            'x' => {
                let digits = if self.eat("{") {
                    self.until("}")?
                } else {
                    let two = self.rest.get(..2)?;
                    self.rest = &self.rest[2..];
                    two
                };
                if digits.starts_with('+') {
                    return None;
                }
                char::from_u32(u32::from_str_radix(digits, 16).ok()?)?
            }
            c @ '0'..='7' => {
                let digits = self.rest.bytes().take(2).take_while(|b| matches!(b, b'0'..=b'7')).count();
                if c != '0' && digits == 0 {
                    return None;
                }
                let value = u32::from_str_radix(&format!("{c}{}", &self.rest[..digits]), 8).ok()?;
                self.rest = &self.rest[digits..];
                char::from_u32(value)?
            }
            c if c.is_ascii() && !c.is_ascii_alphanumeric() => c,
            _ => return None,
        })
    }

    fn class_char(&mut self) -> Option<char> {
        if self.rest.starts_with('\\') { self.escaped_char() } else { self.next() }
    }

    /// After `[`.
    fn class(&mut self) -> Option<()> {
        self.out.push('[');
        if self.eat("^") {
            self.out.push('^');
        }
        let mut first = true;
        while first || !self.eat("]") {
            first = false;
            if self.rest.starts_with("[:")
                && let Some(end) = self.rest.find(":]")
            {
                const NAMES: &str = "alnum alpha ascii blank cntrl digit graph lower print punct \
                    space upper word xdigit";
                let name = self.rest[2..end].trim_start_matches('^');
                if end - 2 - name.len() > 1 || !NAMES.split(' ').any(|n| n == name) {
                    return None;
                }
                self.out.push_str(&self.rest[..end + 2]);
                self.rest = &self.rest[end + 2..];
            } else if let Some((set, negated)) = self.perl_class() {
                if negated {
                    write!(self.out, "[^{set}]").unwrap();
                } else {
                    self.out.push_str(set);
                }
            } else if !self.unicode_class()? {
                let low = self.class_char()?;
                self.literal(low);
                if self.rest.starts_with('-') && self.rest.len() > 1 && !self.rest.starts_with("-]") {
                    self.next();
                    let high = self.class_char()?;
                    if high < low {
                        return None;
                    }
                    self.out.push('-');
                    self.literal(high);
                }
            }
        }
        self.out.push(']');
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::compile;

    fn all(pattern: &str, text: &str) -> Vec<(usize, usize)> {
        let re = compile(pattern).unwrap_or_else(|| panic!("{pattern} rejected"));
        re.find_iter(text).map(|m| (m.start(), m.end())).collect()
    }

    #[test]
    fn dialect_differences() {
        // ASCII only, unlike in Rust.
        assert_eq!(all(r"\s+", "a \u{A0}\t\x0Bb"), [(1, 2), (4, 5)]);
        assert_eq!(all(r"[\s:]+", "a :\u{A0} b"), [(1, 3), (5, 6)]);
        assert_eq!(all(r"\w+", "aé1"), [(0, 1), (3, 4)]);
        assert_eq!(all(r"[^\W\d]+", "ab1_"), [(0, 2), (3, 4)]);
        // Brackets hold no operators and no nested classes.
        assert_eq!(all(r"[[&&~~-]+", "a[&-~b"), [(1, 5)]);
        assert_eq!(all(r"[]a]", "]b"), [(0, 1)]);
        assert_eq!(all(r"[[:digit:]-]+", "a1-2"), [(1, 4)]);
        // A brace that is no repetition is a character.
        assert_eq!(all(r"\s{x", "a {x"), [(1, 4)]);
        assert_eq!(all(r"-{2,}", "a---b-"), [(1, 4)]);
        assert_eq!(all(r"\Q[.\E+", "[..["), [(0, 3)]);
        assert_eq!(all(r"\x2c|\073|\x{20AC}|\.", "a,b;c€."), [(1, 2), (3, 4), (5, 8), (8, 9)]);
        assert_eq!(all(r"(?i)x+\b", "aXx xy"), [(1, 3)]);
        assert_eq!(all(r"\p{Greek}|\PL", "aβ1"), [(1, 3), (3, 4)]);
        assert_eq!(all(r"\<", "a<"), [(1, 2)]);
        // Empty matches never fall between the bytes of a character.
        assert_eq!(all("x*", "axé"), [(0, 0), (1, 2), (4, 4)]);
        assert_eq!(all(r"\B", "é "), [(0, 0), (2, 2), (3, 3)]);
    }

    #[test]
    fn rejected_like_go() {
        for p in ["a**", "a{2}{3}", "a{1001}", "a{3,2}", "(", "a)", "[", "[z-a]", r"\1", r"\y", "*a",
                  "(?x)a", "[[:foo:]]", "[~--]", r"\C", r"\x{110000}", "(?=a)"] {
            assert!(compile(p).is_none(), "{p}");
        }
    }
}
