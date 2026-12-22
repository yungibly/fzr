//! Finds the matching lines of a unit.
use std::ops::Range;

use crate::query::{Cache, Plan};
use crate::text::{Part, Unit};

/// A matching line, as remembered for later queries.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Where the line starts in the unit's text.
    pub start: u32,
    /// Its number in the file.
    pub number: u32,
}

pub struct Line {
    pub hit: Hit,
    /// Index into `Unit::parts`.
    pub part: usize,
    /// End of the line in the unit's text, without the newline.
    pub end: usize,
    /// First match, in the unit's text.
    pub at: Range<usize>,
}

/// One plan applied to the text of one unit.
pub struct Scan<'a> {
    pub plan: &'a Plan,
    pub unit: &'a Unit,
    /// The unit's text and padding.
    pub text: &'a [u8],
    pub cache: &'a mut Option<Cache>,
}

impl Scan<'_> {
    /// Whether the literal can be relied on in this unit.
    pub fn literal_holds(plan: &Plan, unit: &Unit) -> bool {
        !(plan.folds_oddly && unit.odd_case)
    }

    /// All matching lines inside `ranges`, which consist of whole parts.
    pub fn all(&mut self, ranges: &[(usize, usize)], mut f: impl FnMut(&mut Self, Line)) {
        let literal = self.plan.literal.is_some() && Self::literal_holds(self.plan, self.unit);
        for &(start, end) in ranges {
            if literal {
                self.by_literal(start, end, &mut f);
            } else {
                self.by_regex(start, end, &mut f);
            }
        }
    }

    /// The matching lines among `hits`.
    pub fn among(&mut self, hits: &[Hit], mut f: impl FnMut(&mut Self, Line)) {
        let mut part = 0;
        for &hit in hits {
            let start = hit.start as usize;
            part = self.advance(part, start);
            let end = self.line_end(start);
            if let Some(at) = self.first(part, start..end) {
                f(self, Line { hit, part, end, at });
            }
        }
    }

    fn by_literal(&mut self, start: usize, end: usize, f: &mut impl FnMut(&mut Self, Line)) {
        let (plan, text) = (self.plan, self.text);
        let needle = plan.literal.as_ref().expect("checked by the caller");
        let mut part = self.unit.part_at(start);
        let mut count = LineCount::new(&self.unit.parts[part]);
        let mut pos = start;
        while let Some(found) = needle.find(text, pos, end) {
            let next = self.advance(part, found);
            if next != part {
                part = next;
                count = LineCount::new(&self.unit.parts[part]);
            }
            let from = pos.max(count.upto);
            let line = memchr::memrchr(b'\n', &text[from..found]).map_or(from, |p| from + p + 1);
            let line_end = self.line_end(found);
            pos = line_end + 1;
            let at = if plan.verify {
                self.regex_find(part, line..line_end)
            } else {
                Some(found..found + needle.len())
            };
            if let Some(at) = at {
                let hit = Hit { start: line as u32, number: count.number(text, line) };
                f(self, Line { hit, part, end: line_end, at });
            }
        }
    }

    fn by_regex(&mut self, start: usize, end: usize, f: &mut impl FnMut(&mut Self, Line)) {
        let text = self.text;
        for part in self.unit.part_at(start)..self.unit.parts.len() {
            let Part { start: pos, .. } = self.unit.parts[part];
            let (mut pos, part_end) = (pos as usize, self.unit.parts[part].end());
            if pos >= end {
                break;
            }
            let mut count = LineCount::new(&self.unit.parts[part]);
            // An empty match after the last newline is on no line.
            while pos < part_end
                && let Some(at) = self.regex_find(part, pos..part_end)
                && at.start < part_end
            {
                let line =
                    memchr::memrchr(b'\n', &text[pos..at.start]).map_or(pos, |p| pos + p + 1);
                let line_end = self.line_end(at.start);
                pos = line_end + 1;
                let hit = Hit { start: line as u32, number: count.number(text, line) };
                f(self, Line { hit, part, end: line_end, at });
            }
        }
    }

    /// First match inside `range`, which lies on one line of `part`.
    pub fn first(&mut self, part: usize, range: Range<usize>) -> Option<Range<usize>> {
        let plan = self.plan;
        match &plan.literal {
            Some(l) if Self::literal_holds(plan, self.unit) => {
                let at = l.find(self.text, range.start, range.end)?;
                if plan.verify { self.regex_find(part, range) } else { Some(at..at + l.len()) }
            }
            _ => self.regex_find(part, range),
        }
    }

    fn regex_find(&mut self, part: usize, range: Range<usize>) -> Option<Range<usize>> {
        // The regex sees one file, so that what looks at neighbouring
        // characters or for the start of the text works.
        let p = &self.unit.parts[part];
        let base = p.start as usize;
        let text = &self.text[base..p.end()];
        let at = self.plan.regex_find(self.cache, text, range.start - base..range.end - base)?;
        Some(at.start + base..at.end + base)
    }

    fn line_end(&self, at: usize) -> usize {
        at + memchr::memchr(b'\n', &self.text[at..self.unit.len]).expect("units end in a newline")
    }

    /// The part holding `at`, which is not before part `from`.
    fn advance(&self, mut from: usize, at: usize) -> usize {
        while self.unit.parts[from].end() <= at {
            from += 1;
        }
        from
    }
}

/// Counts lines as far as they are asked for.
struct LineCount {
    upto: usize,
    line: u32,
}

impl LineCount {
    fn new(part: &Part) -> LineCount {
        LineCount { upto: part.start as usize, line: part.first_line }
    }
    fn number(&mut self, text: &[u8], start: usize) -> u32 {
        self.line += memchr::memchr_iter(b'\n', &text[self.upto..start]).count() as u32;
        self.upto = start;
        self.line
    }
}
