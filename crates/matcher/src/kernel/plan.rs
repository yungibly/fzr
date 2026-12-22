//! What the engine needs to know about a pattern, worked out once.
use super::engine::Line;
use super::simd::RunTables;
use fzr_core::kernel::*;

/// Longest pattern the vector code takes: indexes into it stay below 128.
pub const MAX_PATTERN: usize = 120;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fold {
    /// Case counts.
    No,
    /// The pattern is all letters, so setting bit 5 of the text is enough: no
    /// other character turns into a letter.
    Letters,
    Yes,
}

pub struct Plan {
    pub pattern: Vec<u8>,
    pub counts: Counts,
    pub fold: Fold,
    /// The pattern's characters by index, 16 to a table, followed by a byte
    /// that is never in the text.
    pub forward: Vec<[u8; 16]>,
    /// The same, counting from the end.
    pub backward: Vec<[u8; 16]>,
    /// NUL in the text would look like the end of the pattern.
    pub hide_nul: bool,
    /// `classes.0[c % 16] & classes.1[c / 8]` is a code for the class of c:
    /// below 16, or at least 128 for white space.
    pub classes: ([u8; 16], [u8; 16]),
    /// By that code, `before[previous] & after[current]` indexes `bonus`.
    /// Both are 0 for white space, which is what `Simd::lut` gives it.
    pub before: [u8; 16],
    pub after: [u8; 16],
    /// The bonus plus SCORE_MATCH.
    pub bonus: [u8; 16],
    pub run: RunTables,
    /// `before` by class.
    pub before_class: [u8; 7],
    /// The same for what is assumed ahead of an item, in every lane.
    pub before_item: Line,
}

// Tables for looking up classes and bonuses with 16-entry shuffles. A solver
// found them; `Plan::new` checks them against the scheme's own tables and
// gives up on the vector code if they disagree.

/// By class: white, non-word, delimiter, lower, upper, (letter), number.
const BEFORE: [u8; 7] = [0, 9, 12, 15, 11, 0, 7];
const AFTER: [u8; 7] = [0, 13, 13, 7, 14, 0, 15];

struct ClassCode {
    low: [u8; 16],
    high: [u8; 16],
    class: [u8; 16],
}
const N: u8 = NON_WORD;
const D: u8 = DELIMITER;
const L: u8 = LOWER;
const U: u8 = UPPER;
const X: u8 = NUMBER;
const CLASS_CODES: [ClassCode; 2] = [
    // Delimiters /,:;|
    ClassCode {
        low: [135, 14, 6, 6, 6, 6, 6, 6, 6, 134, 142, 141, 139, 133, 5, 15],
        high: [6, 143, 14, 15, 143, 7, 2, 11, 1, 0, 0, 1, 5, 12, 4, 13],
        class: [U, N, X, D, L, N, N, D, L, D, D, N, L, N, N, N],
    },
    // Delimiter /
    ClassCode {
        low: [139, 15, 15, 15, 15, 15, 15, 15, 15, 143, 142, 137, 137, 137, 9, 11],
        high: [9, 129, 9, 11, 129, 7, 2, 13, 5, 4, 0, 5, 14, 8, 8, 15],
        class: [U, N, X, D, U, U, N, N, L, N, N, N, N, X, L, L],
    },
];

/// Which occurrence of a pattern of one character gives an item its score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counts {
    /// The first at a word boundary, or else the best one.
    First,
    /// The last at a word boundary, or else the best one.
    Last,
    Best,
}

impl Counts {
    /// The bonus, plus SCORE_MATCH, from which on no later occurrence counts.
    pub fn decided(self) -> u8 {
        if self == Counts::First { (SCORE_MATCH + BONUS_BOUNDARY) as u8 } else { 127 }
    }
    /// The same from which on no earlier one does.
    pub fn restart(self) -> u8 {
        if self == Counts::Last { (SCORE_MATCH + BONUS_BOUNDARY) as u8 } else { 127 }
    }
}

impl Plan {
    /// None if the vector code cannot handle the pattern.
    pub fn new(p: &FuzzyPattern, counts: Counts) -> Option<Plan> {
        let m = p.bytes.len();
        let supported =
            |&b: &u8| (2..128).contains(&b) && (p.case_sensitive || !b.is_ascii_uppercase());
        if m > MAX_PATTERN || !p.bytes.iter().all(supported) {
            return None;
        }
        let code = CLASS_CODES.iter().find(|c| c.describes(&p.tables))?;
        let bonus = bonus_table(&p.tables)?;
        let tables = |bytes: &mut dyn Iterator<Item = &u8>| {
            let mut t = vec![[128; 16]; m.div_ceil(16)];
            bytes.enumerate().for_each(|(i, &b)| t[i / 16][i % 16] = b);
            t
        };
        Some(Plan {
            fold: if p.case_sensitive {
                Fold::No
            } else if p.bytes.iter().all(u8::is_ascii_lowercase) {
                Fold::Letters
            } else {
                Fold::Yes
            },
            forward: tables(&mut p.bytes.iter()),
            backward: tables(&mut p.bytes.iter().rev()),
            hide_nul: m.is_multiple_of(16),
            classes: (code.low, code.high),
            before: code.class.map(|c| BEFORE[c as usize]),
            after: code.class.map(|c| AFTER[c as usize]),
            run: RunTables::new(&bonus),
            bonus,
            before_class: BEFORE,
            before_item: Line([BEFORE[p.tables.initial as usize]; 64]),
            pattern: p.bytes.clone(),
            counts,
        })
    }
}

#[cfg(target_arch = "x86_64")]
impl Plan {
    /// The two parts of the index of a bonus that depend on an ASCII
    /// character: the one for the next character and its own.
    pub fn around(&self, c: u8) -> (u8, u8) {
        let code = self.classes.0[usize::from(c % 16)] & self.classes.1[usize::from(c / 8)];
        let i = usize::from(code);
        if i < 16 { (self.before[i], self.after[i]) } else { (0, 0) }
    }
}

impl ClassCode {
    fn describes(&self, t: &Tables) -> bool {
        (0..128).all(|c| {
            let v = self.low[c % 16] & self.high[c / 8];
            let class = if v < 16 { self.class[v as usize] } else { WHITE };
            !(16..128).contains(&v) && class == t.class[c]
        })
    }
}

fn bonus_table(t: &Tables) -> Option<[u8; 16]> {
    let classes = || (0..7).filter(|&c| c != LETTER as usize);
    let mut table = [None; 16];
    for prev in classes() {
        for cur in classes() {
            let b = t.bonus[prev][cur];
            let slot = &mut table[usize::from(BEFORE[prev] & AFTER[cur])];
            // The engine relies on this set of values, see `simd::RunTables`.
            if ![0, 7, 8, 9, 10].contains(&b) || slot.is_some_and(|s| s != b) {
                return None;
            }
            *slot = Some(b);
        }
    }
    Some(table.map(|b| (SCORE_MATCH + b.unwrap_or(0)) as u8))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(p: &FuzzyPattern) -> Option<Plan> {
        Plan::new(p, Counts::First)
    }

    #[test]
    fn every_scheme_has_a_plan() {
        for scheme in [Scheme::Default, Scheme::Path, Scheme::History] {
            let p = |bytes: &[u8]| FuzzyPattern {
                bytes: bytes.into(),
                case_sensitive: false,
                tables: Tables::new(scheme),
            };
            assert!(plan(&p(b"abc")).is_some(), "{scheme:?}");
            assert!(plan(&p(&[b'a'; MAX_PATTERN])).is_some());
            assert!(plan(&p(&[b'a'; MAX_PATTERN + 1])).is_none());
            assert!(plan(&p(b"a\x01")).is_none());
            assert!(plan(&p(b"aB")).is_none());
        }
    }

    #[test]
    fn unknown_tables_are_refused() {
        let mut tables = Tables::new(Scheme::Default);
        tables.class[b'#' as usize] = DELIMITER;
        let p = FuzzyPattern { bytes: b"a".into(), case_sensitive: false, tables };
        assert!(plan(&p).is_none());
        let mut tables = Tables::new(Scheme::Default);
        tables.bonus[LOWER as usize][UPPER as usize] = 6;
        let p = FuzzyPattern { bytes: b"a".into(), case_sensitive: false, tables };
        assert!(plan(&p).is_none());
    }
}
