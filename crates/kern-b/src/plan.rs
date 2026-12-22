//! What a pattern needs, worked out once.
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;

#[derive(Clone, Debug)]
pub struct Plan {
    pub pattern: FuzzyPattern,
    /// The distinct characters.
    pub chars: Vec<u8>,
    /// For each row, the index of its character in `chars`.
    pub rows: Vec<u8>,
    /// Signature bits an item must have to match.
    pub sig: u64,
    /// `class * 8` of each byte.
    pub class8: [u8; 256],
    /// `class * 8` of what is assumed before an item.
    pub initial8: u8,
    /// `pair[class8[previous] + class]`: the bonus.
    pub pair: [u8; 64],
}

impl Plan {
    pub fn new(p: &FuzzyPattern) -> Plan {
        let mut chars = p.bytes.clone();
        chars.sort();
        chars.dedup();
        let mut pair = [0; 64];
        for (prev, row) in p.tables.bonus.iter().enumerate() {
            for (cur, &b) in row.iter().enumerate() {
                pair[prev * 8 + cur] = b as u8;
            }
        }
        Plan {
            rows: p
                .bytes
                .iter()
                .map(|b| chars.iter().position(|c| c == b).unwrap() as u8)
                .collect(),
            chars,
            sig: p.bytes.iter().fold(0, |a, &b| a | signature_bit(b)),
            class8: p.tables.class.map(|c| c * 8),
            initial8: p.tables.initial * 8,
            pair,
            pattern: p.clone(),
        }
    }
    /// Whether a pattern character also matches its upper case form.
    #[inline(always)]
    pub fn folds(&self, c: u8) -> bool {
        !self.pattern.case_sensitive && c.is_ascii_lowercase()
    }
}
