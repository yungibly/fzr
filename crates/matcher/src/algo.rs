//! Scalar port of fzf's src/algo/algo.go (MIT, Copyright (c) 2013-2026
//! Junegunn Choi): every kind of term, on any text, in both directions, with
//! match positions. The fast paths elsewhere must agree with it.
use crate::chars;
use fzr_core::kernel::*;

/// Characters of an item: bytes when it is ASCII, code points otherwise.
pub trait Text: Copy {
    fn len(&self) -> usize;
    fn at(&self, i: usize) -> u32;
    #[inline(always)]
    fn as_ascii_bytes(&self) -> Option<&[u8]> {
        None
    }
}
impl Text for &[u8] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[u8]>::len(self)
    }
    #[inline(always)]
    fn at(&self, i: usize) -> u32 {
        self[i] as u32
    }
    #[inline(always)]
    fn as_ascii_bytes(&self) -> Option<&[u8]> {
        Some(self)
    }
}
impl Text for &[u32] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[u32]>::len(self)
    }
    #[inline(always)]
    fn at(&self, i: usize) -> u32 {
        self[i]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Fuzzy,
    Exact,
    Boundary,
    Prefix,
    Suffix,
    Equal,
}

/// What to look for. `text` is not empty; it is lowercase unless
/// `case_sensitive`, and normalised if `normalize`.
#[derive(Clone, Copy, Debug)]
pub struct Needle<'a> {
    pub kind: Kind,
    pub text: &'a [u32],
    pub case_sensitive: bool,
    pub normalize: bool,
}

impl Needle<'_> {
    #[inline(always)]
    fn fold(&self, c: u32) -> u32 {
        if c < 128 {
            return if self.case_sensitive { c } else { (c as u8).to_ascii_lowercase() as u32 };
        }
        let c = if self.case_sensitive { c } else { chars::to_lower(c) };
        if self.normalize { chars::normalize(c) } else { c }
    }

    /// The same as fzf's dynamic programming algorithm does it, which leaves
    /// alone what has a lowercase form but is not a capital letter, like U+2163.
    #[inline(always)]
    fn fold_v2(&self, c: u32, class: u8) -> u32 {
        if c < 128 {
            return self.fold(c);
        }
        let c = if !self.case_sensitive && class == UPPER { chars::to_lower(c) } else { c };
        if self.normalize { chars::normalize(c) } else { c }
    }
}

/// A match, in characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub end: usize,
    pub score: i64,
}

/// Buffers of the dynamic programming algorithm.
#[derive(Default)]
pub struct Scratch {
    folded: Vec<u32>,
    folded_u8: Vec<u8>,
    bonus: Vec<i16>,
    /// First occurrence of each character of the needle, in order.
    first: Vec<usize>,
    /// Best score with the needle's row-th character at or before a column.
    score: Vec<i16>,
    /// Length of the consecutive run that ends at a cell.
    run: Vec<i16>,
    limit: Vec<(i32, i32)>,
    /// Matched characters of one term.
    pub matched: Vec<u32>,
}

pub struct Algo {
    pub tables: Tables,
    /// Bonus for the start of the text or a character after whitespace.
    pub white: i16,
    /// The highest bonus there is.
    top: i16,
    /// Prefer the first or the last of equally good matches.
    pub forward: bool,
    pub v1: bool,
}

impl Algo {
    pub fn new(scheme: Scheme, forward: bool, v1: bool) -> Algo {
        let tables = Tables::new(scheme);
        let white = tables.bonus[WHITE as usize][LOWER as usize];
        let top = tables.bonus.iter().flatten().fold(0, |a, &b| a.max(b));
        Algo { tables, white, top, forward, v1 }
    }

    #[inline(always)]
    pub fn class(&self, c: u32) -> u8 {
        if c < 128 { self.tables.class[c as usize] } else { chars::class(c) }
    }
    #[inline(always)]
    pub fn bonus(&self, prev: u8, class: u8) -> i16 {
        self.tables.bonus[prev as usize][class as usize]
    }
    #[inline(always)]
    fn bonus_at<T: Text>(&self, text: T, i: usize) -> i16 {
        if i == 0 {
            // Unlike fuzzy matching, not affected by `Tables::initial`.
            return self.white;
        }
        self.bonus(self.class(text.at(i - 1)), self.class(text.at(i)))
    }

    /// Finds the needle. With `pos`, appends the matched characters of a fuzzy
    /// match and makes `start` exact; other kinds match all of `start..end`.
    pub fn find<T: Text>(
        &self,
        text: T,
        needle: &Needle,
        pos: Option<&mut Vec<u32>>,
        s: &mut Scratch,
    ) -> Option<Match> {
        match needle.kind {
            Kind::Fuzzy if self.v1 => self.fuzzy_v1(text, needle, pos),
            Kind::Fuzzy => self.fuzzy_v2(text, needle, pos, s),
            Kind::Exact => self.exact(text, needle, false),
            Kind::Boundary => self.exact(text, needle, true),
            Kind::Prefix => self.prefix(text, needle),
            Kind::Suffix => self.suffix(text, needle),
            Kind::Equal => self.equal(text, needle),
        }
    }

    /// The optimal alignment, by dynamic programming.
    pub fn fuzzy_v2<T: Text>(
        &self,
        text: T,
        needle: &Needle,
        pos: Option<&mut Vec<u32>>,
        s: &mut Scratch,
    ) -> Option<Match> {
        let pat = needle.text;
        let (m, n) = (pat.len(), text.len());
        if m > n {
            return None;
        }
        if n * m > V2_MAX_CELLS || m > V2_MAX_PATTERN {
            return self.fuzzy_v1(text, needle, pos);
        }
        if m == 1 {
            return self.single(text, needle, pos);
        }
        if let Some(bytes) = text.as_ascii_bytes()
            && m <= 64
            && pat.iter().all(|&c| c < 128)
        {
            return self.fuzzy_v2_ascii(bytes, needle, pos, s);
        }
        s.folded.clear();
        s.bonus.clear();
        s.first.clear();
        // Classes, bonuses, and the first occurrence of each character.
        let mut prev = self.tables.initial;
        let mut last = 0;
        for i in 0..n {
            let c = text.at(i);
            let class = self.class(c);
            let c = needle.fold_v2(c, class);
            s.folded.push(c);
            s.bonus.push(self.bonus(prev, class));
            prev = class;
            if c == pat[s.first.len().min(m - 1)] {
                if s.first.len() < m {
                    s.first.push(i);
                }
                last = i;
            }
        }
        if s.first.len() < m {
            return None;
        }
        Some(self.align(pat, last, pos, s))
    }

    /// Fast ASCII specialisation of `fuzzy_v2`: locates the `[f0, last]` window
    /// with `memchr`, uses compact `u8` folding without `c < 128` checks, and
    /// avoids zero-filling the DP matrix.
    fn fuzzy_v2_ascii(
        &self,
        text: &[u8],
        needle: &Needle,
        pos: Option<&mut Vec<u32>>,
        s: &mut Scratch,
    ) -> Option<Match> {
        let m = needle.text.len();
        let mut pat = [0u8; 64];
        for (dst, &c) in pat[..m].iter_mut().zip(needle.text) {
            *dst = c as u8;
        }
        let pat = &pat[..m];
        let cs = needle.case_sensitive;
        let find_first = |c: u8, hay: &[u8]| {
            if !cs && c.is_ascii_lowercase() {
                memchr::memchr2(c, c - 32, hay)
            } else {
                memchr::memchr(c, hay)
            }
        };
        let find_last = |c: u8, hay: &[u8]| {
            if !cs && c.is_ascii_lowercase() {
                memchr::memrchr2(c, c - 32, hay)
            } else {
                memchr::memrchr(c, hay)
            }
        };
        let f0 = find_first(pat[0], text)?;
        let last = f0 + find_last(pat[m - 1], &text[f0..])?;
        if last + 1 - f0 < m {
            return None;
        }

        let width = last + 1 - f0;
        s.folded_u8.clear();
        s.folded_u8.reserve(width);
        s.bonus.clear();
        s.bonus.reserve(width);
        s.first.clear();
        s.first.push(f0);

        let class_tbl = &self.tables.class;
        let bonus_tbl = &self.tables.bonus;
        let mut prev = if f0 == 0 { self.tables.initial } else { class_tbl[text[f0 - 1] as usize] };
        let mut next_pat = 1usize;
        let mut want = pat[1];
        for (off, &b) in text[f0..=last].iter().enumerate() {
            let class = class_tbl[b as usize];
            let folded = if cs { b } else { b.to_ascii_lowercase() };
            s.folded_u8.push(folded);
            s.bonus.push(bonus_tbl[prev as usize][class as usize]);
            prev = class;
            if off > 0 && folded == want && next_pat < m {
                s.first.push(f0 + off);
                next_pat += 1;
                if next_pat < m {
                    want = pat[next_pat];
                }
            }
        }
        if next_pat < m {
            return None;
        }

        let need = width * m;
        if s.score.len() < need {
            s.score.resize(need, 0);
        }
        if s.run.len() < need {
            s.run.resize(need, 0);
        }
        let (mut left, mut in_gap) = (0i16, false);
        let p0 = pat[0];
        for k in 0..width {
            let hit = s.folded_u8[k] == p0;
            left = if hit {
                SCORE_MATCH + s.bonus[k] * FIRST_CHAR_MULTIPLIER
            } else {
                (left + if in_gap { GAP_EXTENSION } else { GAP_START }).max(0)
            };
            in_gap = !hit;
            s.score[k] = left;
            s.run[k] = hit as i16;
        }
        let (mut best, mut best_at) = (0i16, 0);
        let forward = self.forward;
        for i in 1..m {
            let f = s.first[i] - f0;
            let len = width - f;
            let pi = pat[i];
            let (above, row) = s.score.split_at_mut(i * width);
            let diag = &above[(i - 1) * width + f - 1..][..len];
            let row = &mut row[f..][..len];
            let (above_r, runs) = s.run.split_at_mut(i * width);
            let diag_run = &above_r[(i - 1) * width + f - 1..][..len];
            let runs = &mut runs[f..][..len];
            let folded = &s.folded_u8[f..][..len];
            let bonus = &s.bonus[f..][..len];
            let (mut left, mut in_gap) = (0i16, false);
            let is_last = i == m - 1;
            for k in 0..len {
                let gap = left + if in_gap { GAP_EXTENSION } else { GAP_START };
                let (mut hit, mut run) = (0, 0);
                if folded[k] == pi {
                    hit = diag[k] + SCORE_MATCH;
                    let mut b = bonus[k];
                    run = diag_run[k] + 1;
                    if run > 1 {
                        let start = s.bonus[f + k + 1 - run as usize];
                        if b >= BONUS_BOUNDARY && b > start {
                            run = 1;
                        } else {
                            b = b.max(BONUS_CONSECUTIVE).max(start);
                        }
                    }
                    if hit + b < gap {
                        hit += bonus[k];
                        run = 0;
                    } else {
                        hit += b;
                    }
                }
                runs[k] = run;
                in_gap = hit < gap;
                left = hit.max(gap).max(0);
                row[k] = left;
                if is_last && (left > best || !forward && left >= best) {
                    (best, best_at) = (left, f0 + f + k);
                }
            }
        }
        let start = match pos {
            None => f0,
            Some(pos) => trace(s, width, m, last, best_at, |j| pos.push(j as u32)),
        };
        Some(Match { start, end: best_at + 1, score: best as i64 })
    }

    /// The most that a match which begins at `from` or later can score with
    /// `fuzzy_v2`, or `None` if there is none.
    ///
    /// Matching the rest of the text on its own would not do: `align` gives up
    /// a consecutive run for a gap that scores more at that point, so what
    /// comes before can change the score of a match that it is no part of. But
    /// it never scores more than it would if gaps cost nothing and each
    /// character got the best bonus of the run that it may be in.
    pub fn limit_from<T: Text>(
        &self,
        text: T,
        from: usize,
        needle: &Needle,
        s: &mut Scratch,
    ) -> Option<i64> {
        const NONE: i32 = i32::MIN / 2;
        let m = needle.text.len();
        if let Some(bytes) = text.as_ascii_bytes()
            && m <= 64
            && needle.text.iter().all(|&c| c < 128)
        {
            let mut pat = [0u8; 64];
            let mut in_pat = [false; 128];
            for (dst, &c) in pat[..m].iter_mut().zip(needle.text) {
                *dst = c as u8;
                in_pat[c as usize] = true;
            }
            let pat = &pat[..m];
            let cs = needle.case_sensitive;
            let class_tbl = &self.tables.class;
            let bonus_tbl = &self.tables.bonus;
            let mut limit = [(NONE, 0i32); 64];
            let mut prev =
                if from == 0 { self.tables.initial } else { class_tbl[bytes[from - 1] as usize] };
            let mut any_run = false;
            for &b in &bytes[from..] {
                let class = class_tbl[b as usize];
                let folded = if cs { b } else { b.to_ascii_lowercase() };
                if !in_pat[folded as usize] {
                    prev = class;
                    if any_run {
                        for l in &mut limit[..m] {
                            l.1 = 0;
                        }
                        any_run = false;
                    }
                    continue;
                }
                let own = bonus_tbl[prev as usize][class as usize] as i32;
                prev = class;
                let mut now_run = false;
                for row in (0..m).rev() {
                    if folded != pat[row] {
                        limit[row].1 = 0;
                        continue;
                    }
                    let (score, run) = if row == 0 {
                        (own * FIRST_CHAR_MULTIPLIER as i32, own)
                    } else {
                        let (before, run) = limit[row - 1];
                        let bonus = own.max(run);
                        (before + bonus.max(BONUS_CONSECUTIVE as i32), bonus)
                    };
                    limit[row] = (limit[row].0.max(score + SCORE_MATCH as i32), run);
                    now_run |= run != 0;
                }
                any_run = now_run;
            }
            return Some(limit[m - 1].0 as i64).filter(|&lim| lim > 0);
        }
        // By row: the highest score so far, and the best bonus of a run that
        // ends at the current column.
        s.limit.clear();
        s.limit.resize(m, (NONE, 0));
        let mut prev = self.class_before(text, from);
        for i in from..text.len() {
            let c = text.at(i);
            let class = self.class(c);
            let c = needle.fold_v2(c, class);
            let own = self.bonus(prev, class) as i32;
            prev = class;
            for row in (0..m).rev() {
                if c != needle.text[row] {
                    s.limit[row].1 = 0;
                    continue;
                }
                let (score, run) = if row == 0 {
                    (own * FIRST_CHAR_MULTIPLIER as i32, own)
                } else {
                    let (before, run) = s.limit[row - 1];
                    let bonus = own.max(run);
                    (before + bonus.max(BONUS_CONSECUTIVE as i32), bonus)
                };
                s.limit[row] = (s.limit[row].0.max(score + SCORE_MATCH as i32), run);
            }
        }
        Some(s.limit[m - 1].0 as i64).filter(|&limit| limit > 0)
    }

    /// The class assumed or found before a character.
    #[inline(always)]
    fn class_before<T: Text>(&self, text: T, i: usize) -> u8 {
        if i == 0 { self.tables.initial } else { self.class(text.at(i - 1)) }
    }

    /// The best occurrence of a single character.
    fn single<T: Text>(
        &self,
        text: T,
        needle: &Needle,
        pos: Option<&mut Vec<u32>>,
    ) -> Option<Match> {
        let mut best = None;
        // Forwards, the first one at a boundary is good enough.
        let enough = if self.forward { BONUS_BOUNDARY } else { self.top };
        for k in 0..text.len() {
            let i = if self.forward { k } else { text.len() - 1 - k };
            let c = text.at(i);
            if needle.fold_v2(c, self.class(c)) != needle.text[0] {
                continue;
            }
            let bonus = self.bonus(self.class_before(text, i), self.class(c));
            if best.is_none_or(|(b, _)| bonus > b) {
                best = Some((bonus, i));
                if bonus >= enough {
                    break;
                }
            }
        }
        let (bonus, at) = best?;
        if let Some(pos) = pos {
            pos.push(at as u32);
        }
        let score = (SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER) as i64;
        Some(Match { start: at, end: at + 1, score })
    }

    /// Aligns `pat` with the text that `s` describes, up to position `last`.
    fn align(&self, pat: &[u32], last: usize, pos: Option<&mut Vec<u32>>, s: &mut Scratch) -> Match {
        let m = pat.len();
        let f0 = s.first[0];
        let width = last + 1 - f0;
        // Cells left of a row's first occurrence are never read.
        s.score.resize(width * m, 0);
        s.run.resize(width * m, 0);
        let (mut left, mut in_gap) = (0i16, false);
        for j in f0..=last {
            let hit = s.folded[j] == pat[0];
            left = if hit {
                SCORE_MATCH + s.bonus[j] * FIRST_CHAR_MULTIPLIER
            } else {
                (left + if in_gap { GAP_EXTENSION } else { GAP_START }).max(0)
            };
            in_gap = !hit;
            s.score[j - f0] = left;
            s.run[j - f0] = hit as i16;
        }
        let (mut best, mut best_at) = (0i16, 0);
        for i in 1..m {
            let f = s.first[i];
            let len = last + 1 - f;
            let (above, row) = s.score.split_at_mut(i * width);
            let diag = &above[(i - 1) * width + f - f0 - 1..][..len];
            let row = &mut row[f - f0..][..len];
            let (above, runs) = s.run.split_at_mut(i * width);
            let diag_run = &above[(i - 1) * width + f - f0 - 1..][..len];
            let runs = &mut runs[f - f0..][..len];
            let folded = &s.folded[f..][..len];
            let bonus = &s.bonus[f..][..len];
            let (mut left, mut in_gap) = (0i16, false);
            for k in 0..len {
                let gap = left + if in_gap { GAP_EXTENSION } else { GAP_START };
                let (mut hit, mut run) = (0, 0);
                if folded[k] == pat[i] {
                    hit = diag[k] + SCORE_MATCH;
                    let mut b = bonus[k];
                    run = diag_run[k] + 1;
                    if run > 1 {
                        let start = s.bonus[f + k + 1 - run as usize];
                        if b >= BONUS_BOUNDARY && b > start {
                            run = 1;
                        } else {
                            b = b.max(BONUS_CONSECUTIVE).max(start);
                        }
                    }
                    if hit + b < gap {
                        hit += bonus[k];
                        run = 0;
                    } else {
                        hit += b;
                    }
                }
                runs[k] = run;
                in_gap = hit < gap;
                left = hit.max(gap).max(0);
                row[k] = left;
                if i == m - 1 && (left > best || !self.forward && left >= best) {
                    (best, best_at) = (left, f + k);
                }
            }
        }
        let start = match pos {
            None => f0,
            Some(pos) => trace(s, width, m, last, best_at, |j| pos.push(j as u32)),
        };
        Match { start, end: best_at + 1, score: best as i64 }
    }

    /// The greedy algorithm: the shortest tail of the first match.
    pub fn fuzzy_v1<T: Text>(
        &self,
        text: T,
        needle: &Needle,
        pos: Option<&mut Vec<u32>>,
    ) -> Option<Match> {
        let (m, n) = (needle.text.len(), text.len());
        let flip = |i: usize, len: usize| if self.forward { i } else { len - i - 1 };
        let is = |i: usize, p: usize| needle.fold(text.at(flip(i, n))) == needle.text[flip(p, m)];
        let mut p = 0;
        let end = 1 + (0..n).find(|&i| {
            p += is(i, p) as usize;
            p == m
        })?;
        let start = (0..end).rev().find(|&i| {
            p -= is(i, p - 1) as usize;
            p == 0
        })?;
        let (start, end) = if self.forward { (start, end) } else { (n - end, n - start) };
        Some(Match { start, end, score: self.score(text, needle, start, end, pos) })
    }

    /// Scores a match that is known to lie in `start..end`.
    pub fn score<T: Text>(
        &self,
        text: T,
        needle: &Needle,
        start: usize,
        end: usize,
        mut pos: Option<&mut Vec<u32>>,
    ) -> i64 {
        let mut prev = self.class_before(text, start);
        let (mut p, mut score, mut in_gap, mut run, mut first) = (0, 0i64, false, 0, 0i16);
        for i in start..end {
            let c = text.at(i);
            let class = self.class(c);
            if needle.fold(c) == needle.text[p] {
                if let Some(pos) = pos.as_mut() {
                    pos.push(i as u32);
                }
                let mut bonus = self.bonus(prev, class);
                if run == 0 {
                    first = bonus;
                } else {
                    if bonus >= BONUS_BOUNDARY && bonus > first {
                        first = bonus;
                    }
                    bonus = bonus.max(first).max(BONUS_CONSECUTIVE);
                }
                let times = if p == 0 { FIRST_CHAR_MULTIPLIER } else { 1 };
                score += (SCORE_MATCH + bonus * times) as i64;
                (in_gap, run, p) = (false, run + 1, p + 1);
            } else {
                score += if in_gap { GAP_EXTENSION } else { GAP_START } as i64;
                (in_gap, run, first) = (true, 0, 0);
            }
            prev = class;
        }
        score
    }

    /// The occurrence whose first character has the best bonus, or the first
    /// one at a boundary. `whole_word` demands boundaries on both sides.
    fn exact<T: Text>(&self, text: T, needle: &Needle, whole_word: bool) -> Option<Match> {
        let (m, n) = (needle.text.len(), text.len());
        let is_edge = |i: usize| self.class(text.at(i)) <= DELIMITER;
        let mut best: Option<(i16, usize)> = None;
        for k in 0..(n + 1).checked_sub(m)? {
            let at = if self.forward { k } else { n - m - k };
            if (0..m).any(|i| needle.fold(text.at(at + i)) != needle.text[i]) {
                continue;
            }
            if whole_word && !((at == 0 || is_edge(at - 1)) && (at + m == n || is_edge(at + m))) {
                continue;
            }
            let bonus = self.bonus_at(text, at);
            if best.is_none_or(|b| bonus > b.0) {
                best = Some((bonus, at));
            }
            if bonus >= BONUS_BOUNDARY {
                break;
            }
        }
        let (bonus, start) = best?;
        let end = start + m;
        let score = if whole_word {
            let before = start > 0 && text.at(start - 1) == '_' as u32;
            let after = end < n && text.at(end) == '_' as u32;
            self.word_score(m, bonus, before, after)
        } else {
            self.score(text, needle, start, end, None)
        };
        Some(Match { start, end, score })
    }

    /// Score of a whole-word match; underscores on its sides count less than
    /// other boundaries.
    pub fn word_score(&self, m: usize, bonus: i16, before: bool, after: bool) -> i64 {
        let mut deduct = (bonus - BONUS_BOUNDARY) as i64 + 1;
        let mut score = bonus as i64;
        if before {
            score -= deduct + 1;
            deduct = 1;
        }
        if after {
            score -= deduct;
        }
        score + SCORE_MATCH as i64 * m as i64 + self.white as i64 * (m as i64 + 1)
    }

    pub fn equal_score(&self, m: usize) -> i64 {
        (SCORE_MATCH + self.white) as i64 * m as i64 + self.white as i64
    }

    fn matches_at<T: Text>(&self, text: T, needle: &Needle, at: usize) -> bool {
        needle.text.iter().enumerate().all(|(i, &c)| needle.fold(text.at(at + i)) == c)
    }

    fn prefix<T: Text>(&self, text: T, needle: &Needle) -> Option<Match> {
        let start = if chars::is_space(needle.text[0]) { 0 } else { leading_space(text) };
        let end = start + needle.text.len();
        if end > text.len() || !self.matches_at(text, needle, start) {
            return None;
        }
        Some(Match { start, end, score: self.score(text, needle, start, end, None) })
    }

    fn suffix<T: Text>(&self, text: T, needle: &Needle) -> Option<Match> {
        let m = needle.text.len();
        let space = if chars::is_space(needle.text[m - 1]) { 0 } else { trailing_space(text) };
        let end = text.len() - space;
        let start = end.checked_sub(m)?;
        if !self.matches_at(text, needle, start) {
            return None;
        }
        Some(Match { start, end, score: self.score(text, needle, start, end, None) })
    }

    fn equal<T: Text>(&self, text: T, needle: &Needle) -> Option<Match> {
        let m = needle.text.len();
        let start = if chars::is_space(needle.text[0]) { 0 } else { leading_space(text) };
        let end =
            text.len() - if chars::is_space(needle.text[m - 1]) { 0 } else { trailing_space(text) };
        if end < start || end - start != m || !self.matches_at(text, needle, start) {
            return None;
        }
        Some(Match { start, end, score: self.equal_score(m) })
    }
}

fn leading_space<T: Text>(text: T) -> usize {
    (0..text.len()).take_while(|&i| chars::is_space(text.at(i))).count()
}
fn trailing_space<T: Text>(text: T) -> usize {
    (0..text.len()).rev().take_while(|&i| chars::is_space(text.at(i))).count()
}

/// Walks back from the last matched column, reporting matched columns from
/// right to left. Returns the leftmost.
fn trace(s: &Scratch, width: usize, m: usize, last: usize, end: usize, mut hit: impl FnMut(usize)) -> usize {
    let f0 = s.first[0];
    let (mut i, mut j) = (m - 1, end);
    let mut prefer_match = true;
    loop {
        let cell = i * width + j - f0;
        let score = s.score[cell];
        let diag = if i > 0 && j >= s.first[i] { s.score[cell - width - 1] } else { 0 };
        let left = if j > s.first[i] { s.score[cell - 1] } else { 0 };
        let row = i;
        if score > diag && (score > left || score == left && prefer_match) {
            hit(j);
            if i == 0 {
                return j;
            }
            i -= 1;
        }
        prefer_match = s.run[cell] > 1
            || row + 1 < m && j < last && j + 1 >= s.first[row + 1] && s.run[cell + width + 1] > 0;
        j -= 1;
    }
}
