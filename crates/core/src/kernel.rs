//! Contract between the matcher and the fuzzy scoring kernels, plus a plain
//! scalar reference. The scoring rules are those of fzf's FuzzyMatchV2 and
//! FuzzyMatchV1 (MIT, Copyright (c) 2013-2026 Junegunn Choi), for ASCII only.
use crate::chunk::Chunk;

pub const SCORE_MATCH: i16 = 16;
pub const GAP_START: i16 = -3;
pub const GAP_EXTENSION: i16 = -1;
pub const BONUS_BOUNDARY: i16 = 8;
pub const BONUS_NON_WORD: i16 = 8;
pub const BONUS_CAMEL123: i16 = 7;
pub const BONUS_CONSECUTIVE: i16 = 4;
pub const FIRST_CHAR_MULTIPLIER: i16 = 2;
/// fzf uses the greedy V1 algorithm when item length * pattern length is
/// above this, or the pattern is longer than `V2_MAX_PATTERN`.
pub const V2_MAX_CELLS: usize = 100 * 1024;
pub const V2_MAX_PATTERN: usize = 1000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scheme {
    #[default]
    Default,
    Path,
    History,
}

/// Character classes, in fzf's order.
pub const WHITE: u8 = 0;
pub const NON_WORD: u8 = 1;
pub const DELIMITER: u8 = 2;
pub const LOWER: u8 = 3;
pub const UPPER: u8 = 4;
pub const LETTER: u8 = 5;
pub const NUMBER: u8 = 6;

#[derive(Clone, Debug)]
pub struct Tables {
    /// Class of each ASCII character; entries from 128 are unused.
    pub class: [u8; 256],
    /// `bonus[previous class][class]`
    pub bonus: [[i16; 7]; 7],
    /// Class assumed before the first character.
    pub initial: u8,
}

impl Tables {
    pub fn new(scheme: Scheme) -> Tables {
        let (white, delim, delims, initial): (i16, i16, &[u8], u8) = match scheme {
            Scheme::Default => (10, 9, b"/,:;|", WHITE),
            Scheme::Path => (8, 9, b"/", DELIMITER),
            Scheme::History => (8, 8, b"/,:;|", WHITE),
        };
        let mut class = [NON_WORD; 256];
        for b in 0..128u8 {
            class[b as usize] = match b {
                b'a'..=b'z' => LOWER,
                b'A'..=b'Z' => UPPER,
                b'0'..=b'9' => NUMBER,
                b' ' | b'\t'..=b'\r' => WHITE,
                _ if delims.contains(&b) => DELIMITER,
                _ => NON_WORD,
            };
        }
        let mut bonus = [[0; 7]; 7];
        for prev in 0..7u8 {
            for cur in 0..7u8 {
                bonus[prev as usize][cur as usize] = match (prev, cur) {
                    (WHITE, NON_WORD..) => white,
                    (DELIMITER, NON_WORD..) => delim,
                    (NON_WORD, NON_WORD..) => BONUS_BOUNDARY,
                    (LOWER, UPPER) => BONUS_CAMEL123,
                    (p, NUMBER) if p != NUMBER => BONUS_CAMEL123,
                    (_, NON_WORD | DELIMITER) => BONUS_NON_WORD,
                    (_, WHITE) => white,
                    _ => 0,
                };
            }
        }
        Tables { class, bonus, initial }
    }
}

#[derive(Clone, Debug)]
pub struct FuzzyPattern {
    /// Non-empty, ASCII, and lowercase unless `case_sensitive`.
    pub bytes: Vec<u8>,
    pub case_sensitive: bool,
    pub tables: Tables,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    /// Position of the item within its chunk.
    pub item: u32,
    pub score: u16,
}

/// Scores every item of a chunk against one fuzzy term.
pub trait FuzzyKernel: Send + Sync + Sized {
    /// Reusable buffers, one per worker.
    type Scratch: Default + Send;
    fn new(pattern: &FuzzyPattern) -> Self;
    /// Appends one `Hit` per matching item to `out`, in increasing item order,
    /// with exactly the score `reference_score` gives. Skips items that are
    /// flagged `non_ascii` in the chunk's meta, items that are dead, and items
    /// whose bit is clear in `candidates` when it is given (same layout as
    /// `non_ascii`).
    fn run(
        &self,
        chunk: &Chunk,
        candidates: Option<&[u64]>,
        scratch: &mut Self::Scratch,
        out: &mut Vec<Hit>,
    );
}

fn fold(b: u8, p: &FuzzyPattern) -> u8 {
    if p.case_sensitive { b } else { b.to_ascii_lowercase() }
}

/// fzf's score for an ASCII item, or `None` if it does not match.
pub fn reference_score(p: &FuzzyPattern, text: &[u8]) -> Option<u16> {
    let (m, n) = (p.bytes.len(), text.len());
    if m > n {
        return None;
    }
    if n * m > V2_MAX_CELLS || m > V2_MAX_PATTERN {
        return reference_score_v1(p, text);
    }
    let t: Vec<u8> = text.iter().map(|&b| fold(b, p)).collect();
    let bonus = |i: usize| {
        let prev = if i == 0 { p.tables.initial } else { p.tables.class[text[i - 1] as usize] };
        p.tables.bonus[prev as usize][p.tables.class[text[i] as usize] as usize]
    };
    if m == 1 {
        // The first occurrence at a word boundary wins even if a later one
        // would score higher.
        let mut best = None;
        for i in (0..n).filter(|&i| t[i] == p.bytes[0]) {
            best = best.max(Some(SCORE_MATCH + bonus(i) * FIRST_CHAR_MULTIPLIER));
            if bonus(i) >= BONUS_BOUNDARY {
                break;
            }
        }
        return best.map(|s| s as u16);
    }
    // First occurrence of each pattern character, in order.
    let mut first = Vec::with_capacity(m);
    let mut at = 0;
    for &c in &p.bytes {
        at += t[at..].iter().position(|&b| b == c)? + 1;
        first.push(at - 1);
    }
    let end = t.iter().rposition(|&b| b == p.bytes[m - 1]).unwrap() + 1;
    let b: Vec<i16> = (0..end).map(bonus).collect();
    // h[j]: best score with the current pattern prefix ending at or before j.
    // c[j]: length of the consecutive run ending exactly at j, 0 if none.
    let (mut h, mut c) = (vec![0i16; end], vec![0usize; end]);
    for (i, &pc) in p.bytes.iter().enumerate() {
        let (mut h2, mut c2) = (vec![0i16; end], vec![0usize; end]);
        let (mut left, mut in_gap) = (0i16, false);
        for j in first[i]..end {
            let s2 = left + if in_gap { GAP_EXTENSION } else { GAP_START };
            let mut s1 = 0;
            if t[j] == pc {
                if i == 0 {
                    s1 = SCORE_MATCH + b[j] * FIRST_CHAR_MULTIPLIER;
                    c2[j] = 1;
                } else {
                    let mut run = c[j - 1] + 1;
                    let mut bb = b[j];
                    if run > 1 {
                        let fb = b[j + 1 - run];
                        if bb >= BONUS_BOUNDARY && bb > fb {
                            run = 1;
                        } else {
                            bb = bb.max(BONUS_CONSECUTIVE).max(fb);
                        }
                    }
                    s1 = h[j - 1] + SCORE_MATCH;
                    if s1 + bb < s2 {
                        s1 += b[j];
                        run = 0;
                    } else {
                        s1 += bb;
                    }
                    c2[j] = run;
                }
            }
            // Row 0 takes any occurrence, however good the gap score was.
            let matched = t[j] == pc;
            in_gap = if i == 0 { !matched } else { s1 < s2 };
            left = if i == 0 && matched { s1 } else { s1.max(s2).max(0) };
            h2[j] = left;
        }
        (h, c) = (h2, c2);
    }
    Some(h[first[m - 1]..].iter().copied().max().unwrap() as u16)
}

fn reference_score_v1(p: &FuzzyPattern, text: &[u8]) -> Option<u16> {
    let mut end = 0;
    for &c in &p.bytes {
        end += text[end..].iter().position(|&b| fold(b, p) == c)? + 1;
    }
    let mut start = end;
    for &c in p.bytes.iter().rev() {
        start = text[..start].iter().rposition(|&b| fold(b, p) == c)?;
    }
    let mut prev = if start == 0 { p.tables.initial } else { p.tables.class[text[start - 1] as usize] };
    let (mut score, mut in_gap, mut run, mut first_bonus, mut pi) = (0i64, false, 0, 0i16, 0);
    for &b in &text[start..end] {
        let class = p.tables.class[b as usize];
        if fold(b, p) == p.bytes[pi] {
            let mut bonus = p.tables.bonus[prev as usize][class as usize];
            if run == 0 {
                first_bonus = bonus;
            } else {
                if bonus >= BONUS_BOUNDARY && bonus > first_bonus {
                    first_bonus = bonus;
                }
                bonus = bonus.max(first_bonus).max(BONUS_CONSECUTIVE);
            }
            score += (SCORE_MATCH + if pi == 0 { bonus * FIRST_CHAR_MULTIPLIER } else { bonus }) as i64;
            (in_gap, run, pi) = (false, run + 1, pi + 1);
        } else {
            score += if in_gap { GAP_EXTENSION } else { GAP_START } as i64;
            (in_gap, run, first_bonus) = (true, 0, 0);
        }
        prev = class;
    }
    Some(score.clamp(0, 65535) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn score(pat: &str, text: &str) -> Option<u16> {
        let p = FuzzyPattern {
            bytes: pat.into(),
            case_sensitive: false,
            tables: Tables::new(Scheme::Default),
        };
        reference_score(&p, text.as_bytes())
    }
    // Expected values follow fzf's own algo_test.go.
    #[test]
    fn matches_fzf_test_cases() {
        assert_eq!(score("obz", "fooBarbaz1"), Some(16 * 3 + 7 - 3 - 3));
        assert_eq!(score("fbb", "foo bar baz"), Some(16 * 3 + 10 * 2 + 10 * 2 - 2 * 3 - 4));
        assert_eq!(score("rdoc", "/AutomatorDocument.icns"), Some(16 * 4 + 7 + 4 * 2));
        assert_eq!(score("12356", "abc123 456"), Some(16 * 5 + 7 * 2 + 7 * 2 + 4 - 3 - 1));
        assert_eq!(score("zzz", "foo"), None);
    }

    /// Scores produced by fzf 0.76.0 itself. Set FZR_GOLDEN to another file of
    /// the same format to check more cases.
    #[test]
    fn matches_scores_from_fzf() {
        let file = std::env::var("FZR_GOLDEN")
            .unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/scores.tsv").into());
        let mut checked = 0;
        for line in std::fs::read_to_string(file).unwrap().lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let [scheme, cs, pat, text, want] = f[..] else { panic!("bad line {line:?}") };
            let p = FuzzyPattern {
                bytes: pat.into(),
                case_sensitive: cs == "true",
                tables: Tables::new(match scheme {
                    "default" => Scheme::Default,
                    "path" => Scheme::Path,
                    _ => Scheme::History,
                }),
            };
            assert_eq!(reference_score(&p, text.as_bytes()), want.parse().ok(), "{line}");
            checked += 1;
        }
        assert!(checked > 1000, "only {checked} cases");
    }
}
