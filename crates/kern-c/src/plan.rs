//! Everything about a pattern that does not depend on the items.
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;

/// Codes given to the pattern's distinct characters; code 0 is every other.
pub const MAX_CODES: usize = 15;

pub struct Plan {
    /// Lowercase unless `case_sensitive`.
    pub pattern: Vec<u8>,
    pub case_sensitive: bool,
    pub tables: Tables,
    /// Characters of the pattern as [`signature_bit`]s.
    pub sig: u64,
    /// Distinct characters of the pattern, in order of appearance.
    pub distinct: Vec<u8>,
    /// Index in `distinct` plus one of each byte, or 0. Folds case if the
    /// pattern does; all 0 if there are more than 255 of them.
    pub code: [u8; 256],
    /// Items longer than this are scored by fzf's V1 algorithm.
    pub max_v2_len: usize,
}

impl Plan {
    pub fn new(p: &FuzzyPattern) -> Plan {
        let mut distinct = Vec::new();
        let mut code = [0; 256];
        for &c in &p.bytes {
            debug_assert!(c.is_ascii());
            if code[c as usize] == 0 {
                distinct.push(c);
                code[c as usize] = distinct.len() as u8;
                if !p.case_sensitive && c.is_ascii_lowercase() {
                    code[c.to_ascii_uppercase() as usize] = distinct.len() as u8;
                }
            }
        }
        let m = p.bytes.len();
        Plan {
            sig: p.bytes.iter().fold(0, |s, &b| s | signature_bit(b)),
            max_v2_len: if m > V2_MAX_PATTERN { 0 } else { V2_MAX_CELLS / m.max(1) },
            pattern: p.bytes.clone(),
            case_sensitive: p.case_sensitive,
            tables: p.tables.clone(),
            distinct,
            code,
        }
    }
    /// Bonus of a character with this one before it.
    #[inline(always)]
    pub fn bonus(&self, prev: u8, cur: u8) -> i16 {
        let class = |b: u8| self.tables.class[b as usize] as usize;
        self.tables.bonus[class(prev)][class(cur)]
    }
    /// Bonus of the character at `i`.
    #[inline(always)]
    pub fn bonus_at(&self, text: &[u8], i: usize) -> i16 {
        let class = |b: u8| self.tables.class[b as usize] as usize;
        let prev = if i == 0 { self.tables.initial as usize } else { class(text[i - 1]) };
        self.tables.bonus[prev][class(text[i])]
    }
}
