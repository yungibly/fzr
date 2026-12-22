//! What a pattern needs, worked out once.
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;

/// A byte repeated, to load as a vector.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Splat(pub [u8; 64]);

#[derive(Clone, Debug)]
pub struct Plan {
    pub pattern: FuzzyPattern,
    /// The distinct characters: first the `letters` that match both cases,
    /// which a text byte `b` is if `b | 0x20` equals them, then the others.
    pub chars: Vec<Splat>,
    pub letters: usize,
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
        let letter = |b: u8| !p.case_sensitive && b.is_ascii_lowercase();
        let mut chars = p.bytes.clone();
        chars.sort_by_key(|&b| (!letter(b), b));
        chars.dedup();
        let row = |b| chars.iter().position(|c| c == b).unwrap() as u8;
        let mut pair = [0; 64];
        for (prev, row) in p.tables.bonus.iter().enumerate() {
            for (cur, &b) in row.iter().enumerate() {
                pair[prev * 8 + cur] = b as u8;
            }
        }
        Plan {
            rows: p.bytes.iter().map(row).collect(),
            letters: chars.iter().filter(|&&b| letter(b)).count(),
            chars: chars.iter().map(|&b| Splat([b; 64])).collect(),
            sig: p.bytes.iter().fold(0, |a, &b| a | signature_bit(b)),
            class8: p.tables.class.map(|c| c * 8),
            initial8: p.tables.initial * 8,
            pair,
            pattern: p.clone(),
        }
    }
}
