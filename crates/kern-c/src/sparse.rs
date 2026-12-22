//! Exact scoring of one item without SIMD, for whatever the batches do not
//! take. FuzzyMatchV2 only ever changes course at characters that occur in
//! the pattern, so instead of whole rows of its matrix this keeps, for each
//! row, the last place where a match was worth taking; every value between
//! two such places follows from the distance.
//! The scoring is that of fzf (MIT, Copyright (c) 2013-2026 Junegunn Choi).
use crate::plan::Plan;
use fzr_core::kernel::*;

/// The last match taken in a row of the matrix.
#[derive(Clone, Copy)]
struct Taken {
    pos: i32,
    score: i32,
    /// Bonus of the first character of the run that ends here.
    first: i32,
}
/// Far enough back that nothing is left of its score.
const NEVER: Taken = Taken { pos: i32::MIN / 2, score: 0, first: 0 };

#[derive(Default)]
pub struct Rows {
    taken: Vec<Taken>,
    /// Rows by the character they match: for each code, the last row; for
    /// each row, the next lower one plus one.
    last: Vec<u32>,
    lower: Vec<u32>,
}

impl Rows {
    /// Must be called before a new pattern's first item.
    pub fn prepare(&mut self, p: &Plan) {
        self.last.clear();
        self.last.resize(p.distinct.len() + 1, 0);
        self.lower.clear();
        for (i, &c) in p.pattern.iter().enumerate() {
            let last = &mut self.last[p.code[c as usize] as usize];
            self.lower.push(std::mem::replace(last, i as u32 + 1));
        }
    }

    /// The same as `reference_score` for any ASCII item.
    pub fn score(&mut self, p: &Plan, text: &[u8]) -> Option<u16> {
        let m = p.pattern.len();
        if text.len() < m {
            return None;
        }
        if text.len() > p.max_v2_len {
            return score_v1(p, text);
        }
        if m == 1 {
            return score_single(p, text);
        }
        self.taken.clear();
        self.taken.resize(m, NEVER);
        let mut best = None;
        // Rows below this one have matched somewhere.
        let mut open = 1;
        for (j, &b) in text.iter().enumerate() {
            let code = p.code[b as usize];
            if code == 0 {
                continue;
            }
            let bonus = p.bonus_at(text, j) as i32;
            let j = j as i32;
            let mut row = self.last[code as usize] as usize;
            while row > 0 {
                let i = row - 1;
                row = self.lower[i] as usize;
                if i >= open {
                    continue;
                }
                let (mut score, mut first) = (SCORE_MATCH as i32 + bonus, bonus);
                if i == 0 {
                    score += bonus;
                } else {
                    let t = self.taken[i - 1];
                    let gap = j - 1 - t.pos;
                    if gap == 0 {
                        if bonus < BONUS_BOUNDARY as i32 || bonus <= t.first {
                            first = t.first;
                            score += bonus.max(first).max(BONUS_CONSECUTIVE as i32) - bonus;
                        }
                        score += t.score;
                    } else {
                        score += after_gap(t.score, gap).max(0);
                    }
                    let own = self.taken[i];
                    if score < after_gap(own.score, j - own.pos) {
                        continue;
                    }
                }
                self.taken[i] = Taken { pos: j, score, first };
                open = open.max(i + 2);
                if i == m - 1 {
                    best = best.max(Some(score as u16));
                }
            }
        }
        best
    }
}

/// What is left of a score `gap >= 1` characters later.
#[inline(always)]
fn after_gap(score: i32, gap: i32) -> i32 {
    score + (GAP_START - GAP_EXTENSION) as i32 + GAP_EXTENSION as i32 * gap
}

fn score_single(p: &Plan, text: &[u8]) -> Option<u16> {
    let mut best = None;
    for (j, &b) in text.iter().enumerate() {
        if p.code[b as usize] != 0 {
            let bonus = p.bonus_at(text, j);
            best = best.max(Some((SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER) as u16));
            if bonus >= BONUS_BOUNDARY {
                break;
            }
        }
    }
    best
}

/// FuzzyMatchV1: the first match found, shortened from its end.
#[cold]
fn score_v1(p: &Plan, text: &[u8]) -> Option<u16> {
    let is = |b: u8, c: u8| p.code[b as usize] == p.code[c as usize];
    let mut end = 0;
    for &c in &p.pattern {
        end += text[end..].iter().position(|&b| is(b, c))? + 1;
    }
    let mut start = end;
    for &c in p.pattern.iter().rev() {
        start = text[..start].iter().rposition(|&b| is(b, c))?;
    }
    let (mut score, mut gap, mut first, mut pi) = (0i64, 1, 0, 0);
    for j in start..end {
        if !is(text[j], p.pattern[pi]) {
            score += if gap == 0 { GAP_START } else { GAP_EXTENSION } as i64;
            gap += 1;
            continue;
        }
        let mut bonus = p.bonus_at(text, j);
        if gap > 0 {
            first = bonus;
        } else {
            if bonus >= BONUS_BOUNDARY && bonus > first {
                first = bonus;
            }
            bonus = bonus.max(first).max(BONUS_CONSECUTIVE);
        }
        score += (SCORE_MATCH + if pi == 0 { bonus * FIRST_CHAR_MULTIPLIER } else { bonus }) as i64;
        gap = 0;
        pi += 1;
        if pi == p.pattern.len() {
            break;
        }
    }
    Some(score.clamp(0, 65535) as u16)
}
