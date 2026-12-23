//! Finds the matching lines of a unit.
use std::ops::Range;

use crate::query::{Cache, Plan};
use crate::text::{Part, Unit};

/// Running the regex on one line costs about as much as letting it search this
/// many bytes.
const LINE_COST: usize = 100;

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
                continue;
            }
            for (i, part) in self.unit.parts.iter().enumerate().skip(self.unit.part_at(start)) {
                if part.start as usize >= end {
                    break;
                }
                self.by_regex(i, part.start as usize, &mut LineCount::new(part), &mut f);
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
        // A literal that is on most lines, of which few match, does not help.
        // Then the regex searches whole files instead.
        let (mut failed, mut searched) = (0, 0);
        let mut suits_regex = None;
        while let Some(found) = needle.find(text, pos, end) {
            let next = self.advance(part, found);
            if next != part {
                part = next;
                count = LineCount::new(&self.unit.parts[part]);
                suits_regex = None;
            }
            let from = pos.max(count.upto);
            let part_end = self.unit.parts[part].end();
            if failed >= 16
                && failed * LINE_COST > searched
                && *suits_regex
                    .get_or_insert_with(|| !plan.word_boundaries || text[from..part_end].is_ascii())
            {
                self.by_regex(part, from, &mut count, f);
                pos = part_end;
                continue;
            }
            let line = memchr::memrchr(b'\n', &text[from..found]).map_or(from, |p| from + p + 1);
            let line_end = self.line_end(found);
            searched += line_end + 1 - pos;
            pos = line_end + 1;
            let at = if plan.verify {
                self.regex_find(part, line..line_end)
            } else {
                Some(found..found + needle.len())
            };
            if let Some(at) = at {
                let hit = Hit { start: line as u32, number: count.number_and_skip(text, line, line_end) };
                f(self, Line { hit, part, end: line_end, at });
            } else {
                failed += 1;
            }
        }
    }

    /// Searches `part` from the line at `pos` on.
    fn by_regex(
        &mut self,
        part: usize,
        mut pos: usize,
        count: &mut LineCount,
        f: &mut impl FnMut(&mut Self, Line),
    ) {
        let (text, end) = (self.text, self.unit.parts[part].end());
        // An empty match after the last newline is on no line.
        while pos < end
            && let Some(at) = self.regex_find(part, pos..end)
            && at.start < end
        {
            let line = memchr::memrchr(b'\n', &text[pos..at.start]).map_or(pos, |p| pos + p + 1);
            let line_end = self.line_end(at.start);
            pos = line_end + 1;
            let hit = Hit { start: line as u32, number: count.number_and_skip(text, line, line_end) };
            f(self, Line { hit, part, end: line_end, at });
        }
    }

    /// Calls `f` with every match inside `first.start..end` on `part`,
    /// starting with the already-found `first` match.
    pub fn for_each_in_line(
        &mut self,
        part: usize,
        end: usize,
        first: Range<usize>,
        mut f: impl FnMut(Range<usize>),
    ) {
        let plan = self.plan;
        let literal = plan.literal.as_ref().filter(|_| Self::literal_holds(plan, self.unit));
        if let Some(l) = literal
            && !plan.verify
        {
            let len = l.len();
            let mut m = first;
            loop {
                let next = m.end;
                f(m);
                if next + len > end {
                    break;
                }
                let Some(at) = l.find(self.text, next, end) else { break };
                m = at..at + len;
            }
            return;
        }
        let p = &self.unit.parts[part];
        let base = p.start as usize;
        let file_text = &self.text[base..p.end()];
        let regex = plan.regex();
        let cache = self.cache.get_or_insert_with(|| regex.create_cache());
        let mut input = regex_automata::Input::new(file_text);
        let mut m = first;
        loop {
            let next = if m.is_empty() { m.end + 1 } else { m.end };
            f(m);
            if next >= end {
                break;
            }
            if let Some(l) = literal
                && l.find(self.text, next, end).is_none()
            {
                break;
            }
            input.set_span(next - base..end - base);
            let Some(found) = regex.search_with(cache, &input) else { break };
            let r = found.range();
            m = r.start + base..r.end + base;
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
    fn number_and_skip(&mut self, text: &[u8], start: usize, line_end: usize) -> u32 {
        if start > self.upto {
            self.line += memchr::memchr_iter(b'\n', &text[self.upto..start]).count() as u32;
        }
        let num = self.line;
        self.line += 1;
        self.upto = line_end + 1;
        num
    }
}
