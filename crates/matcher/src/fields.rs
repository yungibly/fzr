//! Fields of a line, for `--nth`, `--with-nth`, `--accept-nth` and `{1}`
//! placeholders. Port of fzf's src/tokenizer.go and of `nthTransformer` in
//! src/options.go (MIT, Copyright (c) 2013-2026 Junegunn Choi).
use crate::chars;
use regex::Regex;
use std::borrow::Cow;
use std::fmt;

/// A field range such as `2`, `-1`, `2..4` or `..3`. Fields count from 1, or
/// from the end if negative; 0 marks an open end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Range {
    begin: i64,
    end: i64,
}

impl Range {
    pub const FULL: Range = Range { begin: 0, end: 0 };

    fn new(begin: i64, end: i64) -> Range {
        Range {
            begin: if begin == 1 && end != 1 { 0 } else { begin },
            end: if end == -1 { 0 } else { end },
        }
    }

    pub fn parse(s: &str) -> Option<Range> {
        let number = |s: &str| s.parse::<i64>().ok().filter(|&n| n != 0);
        if s == ".." {
            Some(Range::FULL)
        } else if let Some(end) = s.strip_prefix("..") {
            Some(Range::new(0, number(end)?))
        } else if let Some(begin) = s.strip_suffix("..") {
            Some(Range::new(number(begin)?, 0))
        } else if let Some((begin, end)) = s.split_once("..") {
            let (begin, end) = (number(begin)?, number(end)?);
            (begin > 0 || end < 0).then(|| Range::new(begin, end))
        } else {
            number(s).map(|n| Range::new(n, n))
        }
    }

    /// Whether this is all of the line.
    pub fn is_full(&self) -> bool {
        *self == Range::FULL
    }

    /// Which of `count` fields are meant.
    pub fn resolve(&self, count: usize) -> std::ops::Range<usize> {
        let count = count as i64;
        let absolute = |n: i64| if n < 0 { n.saturating_add(count + 1) } else { n };
        let (begin, end) = match (self.begin, self.end) {
            (0, 0) => (1, count),
            (0, end) => (1, absolute(end)),
            (begin, 0) => (absolute(begin), count),
            (begin, end) => (absolute(begin), absolute(end)),
        };
        // A single field that does not exist selects nothing, while a range
        // selects the part of it that does.
        if self.begin == self.end && begin < 1 {
            return 0..0;
        }
        let (begin, end) = (begin.max(1), end.min(count));
        if begin > end { 0..0 } else { begin as usize - 1..end as usize }
    }
}

impl fmt::Display for Range {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match (self.begin, self.end) {
            (0, 0) => f.write_str(".."),
            (-1, 0) => f.write_str("-1"),
            (b, e) if b == e => write!(f, "{b}"),
            (0, e) => write!(f, "..{e}"),
            (b, 0) => write!(f, "{b}.."),
            (b, e) => write!(f, "{b}..{e}"),
        }
    }
}

fn is_ranges(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || matches!(b, b',' | b'-' | b'.'))
}

/// Parses a comma-separated list, as `--nth` takes it.
pub fn parse_ranges(s: &str) -> Result<Vec<Range>, String> {
    let ranges = if is_ranges(s) { s.split(',').map(Range::parse).collect() } else { None };
    ranges.ok_or_else(|| format!("invalid format: {s}"))
}

/// What separates fields.
#[derive(Clone, Debug, Default)]
pub enum Delimiter {
    /// Runs of blanks, which belong to the field before them. Blanks at the
    /// start of a line belong to none.
    #[default]
    Awk,
    Str(String),
    Regex(Regex),
}

impl PartialEq for Delimiter {
    fn eq(&self, other: &Delimiter) -> bool {
        match (self, other) {
            (Delimiter::Awk, Delimiter::Awk) => true,
            (Delimiter::Str(a), Delimiter::Str(b)) => a == b,
            (Delimiter::Regex(a), Delimiter::Regex(b)) => a.as_str() == b.as_str(),
            _ => false,
        }
    }
}

impl Delimiter {
    /// The value of `--delimiter`: a regular expression if it is a valid one
    /// longer than one character.
    pub fn parse(s: &str) -> Delimiter {
        let s = s.replace("\\t", "\t");
        let special = |c: char| r"\.+*?()|[]{}^$".contains(c);
        if s.chars().count() != 1
            && s.contains(special)
            && let Some(regex) = crate::go_regex::compile(&s)
        {
            return Delimiter::Regex(regex);
        }
        Delimiter::Str(s)
    }

    /// Splits `text` into fields, each with the delimiter that follows it.
    pub fn split(&self, text: &[u8], out: &mut Vec<std::ops::Range<usize>>) {
        out.clear();
        match self {
            Delimiter::Awk => {
                let blank = |b: &u8| matches!(b, b'\t' | b' ' | b'\n');
                let skip = |from: usize, blanks: bool| {
                    let n = text[from..].iter().position(|b| blank(b) != blanks);
                    n.map_or(text.len(), |n| from + n)
                };
                let mut begin = skip(0, true);
                while begin < text.len() {
                    let end = skip(skip(begin, false), true);
                    out.push(begin..end);
                    begin = end;
                }
            }
            Delimiter::Str(s) if s.is_empty() => {
                let mut begin = 0;
                while begin < text.len() {
                    let end = begin + chars::decode_one(&text[begin..]).1;
                    out.push(begin..end);
                    begin = end;
                }
            }
            Delimiter::Str(s) if !s.contains(char::REPLACEMENT_CHARACTER) => {
                let mut begin = 0;
                let mut cut = |end: usize| {
                    out.push(begin..end);
                    begin = end;
                };
                if let [b] = s.as_bytes() {
                    memchr::memchr_iter(*b, text).for_each(|at| cut(at + 1));
                } else {
                    memchr::memmem::find_iter(text, s).for_each(|at| cut(at + s.len()));
                }
                out.push(begin..text.len());
            }
            _ => {
                let valid = chars::to_valid(text);
                match self {
                    Delimiter::Regex(re) => {
                        let mut begin = 0;
                        for m in re.find_iter(&valid) {
                            out.push(begin..m.end());
                            begin = m.end();
                        }
                        if begin < valid.len() {
                            out.push(begin..valid.len());
                        }
                    }
                    _ => {
                        let s = self.str();
                        let mut begin = 0;
                        for (at, _) in valid.match_indices(s) {
                            out.push(begin..at + s.len());
                            begin = at + s.len();
                        }
                        out.push(begin..valid.len());
                    }
                }
                if let Cow::Owned(_) = valid {
                    let mut original = original_offsets(text);
                    for field in out {
                        *field = original(field.start)..original(field.end);
                    }
                }
            }
        }
    }

    fn str(&self) -> &str {
        match self {
            Delimiter::Str(s) => s,
            _ => "",
        }
    }

    /// `text` without the delimiter at its end.
    pub fn strip<'a>(&self, text: &'a [u8]) -> &'a [u8] {
        if *self == Delimiter::Awk {
            let spaces = match text.utf8_chunks().last() {
                Some(end) if end.invalid().is_empty() => {
                    end.valid().len() - end.valid().trim_end().len()
                }
                _ => 0,
            };
            return &text[..text.len() - spaces];
        }
        &text[..text.len() - self.trailing(text).len()]
    }

    /// The delimiter at the end of `text`; empty for [`Delimiter::Awk`].
    pub fn trailing<'a>(&self, text: &'a [u8]) -> &'a [u8] {
        let valid = match self {
            Delimiter::Regex(_) => chars::to_valid(text),
            Delimiter::Str(s) if s.contains(char::REPLACEMENT_CHARACTER) => chars::to_valid(text),
            Delimiter::Str(s) if text.ends_with(s.as_bytes()) => {
                return &text[text.len() - s.len()..];
            }
            _ => return &[],
        };
        let start = match self {
            Delimiter::Regex(re) => {
                re.find_iter(&valid).last().filter(|m| m.end() == valid.len()).map(|m| m.start())
            }
            _ => valid.strip_suffix(self.str()).map(|rest| rest.len()),
        };
        match (start, &valid) {
            (None, _) => &[],
            (Some(start), Cow::Borrowed(_)) => &text[start..],
            (Some(start), Cow::Owned(_)) => &text[original_offsets(text)(start)..],
        }
    }
}

/// Translates offsets into `to_valid(text)`, given in ascending order, to
/// offsets into `text`.
fn original_offsets(text: &[u8]) -> impl FnMut(usize) -> usize + '_ {
    let (mut at, mut valid_at) = (0, 0);
    move |offset| {
        while valid_at < offset {
            let (c, n) = chars::decode_one(&text[at..]);
            at += n;
            valid_at += char::from_u32(c).map_or(1, char::len_utf8);
        }
        at
    }
}

/// Appends the selected fields of `line`, one range after the other, as `{1}`
/// and `--with-nth 1` print them. Invalid UTF-8 comes out as U+FFFD.
pub fn join(line: &[u8], delimiter: &Delimiter, ranges: &[Range], out: &mut Vec<u8>) {
    let line = chars::to_valid(line);
    let mut fields = Vec::new();
    delimiter.split(line.as_bytes(), &mut fields);
    for r in ranges {
        for field in &fields[r.resolve(fields.len())] {
            out.extend_from_slice(&line.as_bytes()[field.clone()]);
        }
    }
}

/// The value of `--with-nth` or `--accept-nth`: field ranges, or a template
/// with ranges in braces and `{n}` for the item's index.
#[derive(Clone, Debug, PartialEq)]
pub struct Template {
    parts: Vec<Part>,
}

#[derive(Clone, Debug, PartialEq)]
enum Part {
    /// Printed with their last delimiter.
    Bare(Vec<Range>),
    /// Printed without it.
    Braced(Vec<Range>),
    Index,
    Literal(String),
}

impl Template {
    pub fn parse(s: &str) -> Result<Template, String> {
        if is_ranges(s) {
            return Ok(Template { parts: vec![Part::Bare(parse_ranges(s)?)] });
        }
        let mut parts = Vec::new();
        let (mut literal, mut placeholders) = (0, 0);
        let mut at = 0;
        while let Some(open) = s[at..].find('{').map(|i| at + i) {
            let inner = s[open + 1..].find('}').map(|n| &s[open + 1..open + 1 + n]);
            let Some(inner) = inner.filter(|i| *i == "n" || is_ranges(i)) else {
                at = open + 1;
                continue;
            };
            placeholders += 1;
            if literal < open {
                parts.push(Part::Literal(s[literal..open].into()));
            }
            if inner == "n" {
                parts.push(Part::Index);
            } else if let Ok(ranges) = parse_ranges(inner) {
                parts.push(Part::Braced(ranges));
            }
            at = open + inner.len() + 2;
            literal = at;
        }
        if placeholders == 0 {
            return Err(format!("template should include at least 1 placeholder: {s}"));
        }
        if literal < s.len() {
            parts.push(Part::Literal(s[literal..].into()));
        }
        Ok(Template { parts })
    }

    /// Fills in the template from fields the caller has split, which may have
    /// been changed since, for instance to carry colours over.
    pub fn render(
        &self,
        fields: &[&[u8]],
        index: Option<u32>,
        delimiter: &Delimiter,
        out: &mut Vec<u8>,
    ) {
        let push = |ranges: &[Range], out: &mut Vec<u8>| {
            for r in ranges {
                fields[r.resolve(fields.len())].iter().for_each(|f| out.extend_from_slice(f));
            }
        };
        for part in &self.parts {
            match part {
                Part::Bare(ranges) => push(ranges, out),
                Part::Braced(ranges) => {
                    let start = out.len();
                    push(ranges, out);
                    let len = delimiter.strip(&out[start..]).len();
                    out.truncate(start + len);
                }
                Part::Index => {
                    if let Some(index) = index {
                        out.extend_from_slice(index.to_string().as_bytes());
                    }
                }
                Part::Literal(s) => out.extend_from_slice(s.as_bytes()),
            }
        }
    }

    /// The text to display for a line with `--with-nth`, without the
    /// whitespace at its end, which fzf drops too.
    pub fn display(&self, line: &[u8], index: Option<u32>, d: &Delimiter, out: &mut Vec<u8>) {
        let start = out.len();
        self.fill(line, index, d, out);
        let len = Delimiter::Awk.strip(&out[start..]).len();
        out.truncate(start + len);
    }

    /// The text to print for an accepted line with `--accept-nth`.
    pub fn accept(&self, line: &[u8], index: Option<u32>, d: &Delimiter, out: &mut Vec<u8>) {
        let start = out.len();
        self.fill(line, index, d, out);
        let len = d.strip(&out[start..]).len();
        out.truncate(start + len);
    }

    fn fill(&self, line: &[u8], index: Option<u32>, d: &Delimiter, out: &mut Vec<u8>) {
        let line = chars::to_valid(line);
        let mut ranges = Vec::new();
        d.split(line.as_bytes(), &mut ranges);
        let fields: Vec<&[u8]> = ranges.into_iter().map(|r| &line.as_bytes()[r]).collect();
        self.render(&fields, index, d, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(line: &str, delimiter: &str, ranges: &str) -> String {
        let d = if delimiter.is_empty() { Delimiter::Awk } else { Delimiter::parse(delimiter) };
        let mut out = Vec::new();
        join(line.as_bytes(), &d, &parse_ranges(ranges).unwrap(), &mut out);
        String::from_utf8(out).unwrap()
    }

    fn split(line: &str, d: &Delimiter) -> Vec<String> {
        let mut out = Vec::new();
        d.split(line.as_bytes(), &mut out);
        out.into_iter().map(|r| line[r].to_string()).collect()
    }

    // From fzf's tokenizer_test.go.
    #[test]
    fn ranges() {
        for (s, shown) in [("..", ".."), ("3..", "3.."), ("3..5", "3..5"), ("-3..-5", "-3..-5"),
                           ("3", "3"), ("1..", ".."), ("1", "1"), ("1..3", "..3"), ("-1", "-1"),
                           ("2..-1", "2.."), ("..-2", "..-2")] {
            assert_eq!(Range::parse(s).unwrap().to_string(), shown, "{s}");
        }
        for s in ["1..3..5", "-3..3", "0", "", "1...3", "0..", "..0", "a", "1.", "-"] {
            assert_eq!(Range::parse(s), None, "{s}");
        }
        assert!(parse_ranges("1,,2").is_err());
        assert!(parse_ranges("1,2,").is_err());
    }

    #[test]
    fn splitting() {
        let line = "  abc: \n\t def:  ghi  ";
        assert_eq!(split(line, &Delimiter::Awk), ["abc: \n\t ", "def:  ", "ghi  "]);
        assert_eq!(split(line, &Delimiter::parse(":")), ["  abc:", " \n\t def:", "  ghi  "]);
        assert_eq!(split(line, &Delimiter::parse("\\s+")), ["  ", "abc: \n\t ", "def:  ", "ghi  "]);
        assert_eq!(split("a,b,", &Delimiter::parse(",")), ["a,", "b,", ""]);
        assert_eq!(split("a, b, ", &Delimiter::parse(", ")), ["a, ", "b, ", ""]);
        assert_eq!(split("a,b,", &Delimiter::parse(",+")), ["a,", "b,"]);
        assert_eq!(split("aé", &Delimiter::parse("")), ["a", "é"]);
        assert_eq!(split("", &Delimiter::parse(",")), [""]);
        assert!(split("", &Delimiter::Awk).is_empty());
        let mut out = Vec::new();
        for d in ["\u{FFFD}", ":+"] {
            Delimiter::parse(d).split(b"\xFFa:\xE2\x82b", &mut out);
            let want = if d == ":+" { vec![0..3, 3..6] } else { vec![0..1, 1..4, 4..5, 5..6] };
            assert_eq!(out, want);
        }
        assert_eq!(Delimiter::parse(",+").strip(b"\xFF,a,,"), b"\xFF,a");
        assert_eq!(Delimiter::Awk.strip("a\u{3000} ".as_bytes()), b"a");
        assert_eq!(Delimiter::Awk.strip(b" \xFF "), b" \xFF");
        assert!(matches!(Delimiter::parse("."), Delimiter::Str(_)));
        assert!(matches!(Delimiter::parse("a**"), Delimiter::Str(_)));
        assert_eq!(Delimiter::parse("\\t"), Delimiter::Str("\t".into()));
    }

    #[test]
    fn joining() {
        let line = "  abc:  def:  ghi:  jkl";
        assert_eq!(joined(line, "", "1,2,3"), "abc:  def:  ghi:  ");
        assert_eq!(joined(line, "", "1..2,3,2..,1"), "abc:  def:  ghi:  def:  ghi:  jklabc:  ");
        assert_eq!(joined(line, ":", "1..2,3,2..,1"), "  abc:  def:  ghi:  def:  ghi:  jkl  abc:");
        assert_eq!(joined(line, "", ".."), "abc:  def:  ghi:  jkl");
        assert_eq!(joined(line, "", "5,-5,-9..-4,3..2,-2"), "abc:  ghi:  ");
        assert_eq!(joined("", "", "1,-1,..,2.."), "");
    }

    #[test]
    fn templates() {
        let d = Delimiter::parse(",");
        let show = |t: &str, accept: bool| {
            let t = Template::parse(t).unwrap();
            let mut out = Vec::new();
            if accept {
                t.accept(b"a,b,c ,", Some(7), &d, &mut out);
            } else {
                t.display(b"a,b,c ,", Some(7), &d, &mut out);
            }
            String::from_utf8(out).unwrap()
        };
        assert_eq!(show("2,1", false), "b,a,");
        assert_eq!(show("2,1", true), "b,a");
        assert_eq!(show("{1}-{n} {x} {3,1} ", false), "a-7 {x} c ,a");
        assert_eq!(show("<{0}{2..}>", false), "<b,c >");
        assert!(Template::parse("{x}").is_err());
        assert!(Template::parse("1,x").is_err());
        assert!(Template::parse("0").is_err());
    }
}
