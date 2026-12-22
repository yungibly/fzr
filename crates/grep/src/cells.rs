//! A small index of text that is not kept in memory. It tells which files
//! cannot contain a string, so that a search reads only the others.
//!
//! The text is divided into at most 64 cells. For each hash of a trigram, one
//! `u64` says in which cells it occurs.
use crate::text::Part;

const BUCKETS: usize = 1 << 13;
/// Trigrams of a needle that are looked up, so matches may cross into the
/// next cell by this much.
const REACH: usize = 32;

pub struct Cells {
    /// Where each cell starts in the text.
    starts: Vec<u32>,
    len: usize,
    masks: Box<[u64]>,
}

/// Hash of the first three bytes of `b`, ignoring ASCII case. Setting the case
/// bit of other bytes too merges some of them, which costs only precision.
#[inline]
fn hash(b: &[u8]) -> usize {
    let w = u32::from_le_bytes([b[0], b[1], b[2], 0]) | 0x20_2020;
    (w.wrapping_mul(0x9e37_79b1) >> (32 - BUCKETS.trailing_zeros())) as usize
}

impl Cells {
    /// Memory used by each index.
    pub const BYTES: usize = BUCKETS * 8;

    pub fn new(text: &[u8], parts: &[Part]) -> Cells {
        let size = text.len() / 64 + 1;
        let mut starts = vec![0u32];
        if let [_] = parts {
            starts.extend((1..text.len().div_ceil(size)).map(|i| (i * size) as u32));
        } else {
            // Files are read as a whole, so no cell should hold part of one.
            for p in &parts[1..] {
                if (p.start - starts.last().unwrap()) as usize >= size {
                    starts.push(p.start);
                }
            }
        }
        let mut masks = vec![0u64; BUCKETS].into_boxed_slice();
        for (i, &start) in starts.iter().enumerate() {
            let end =
                starts.get(i + 1).map_or(text.len(), |&e| (e as usize + REACH).min(text.len()));
            for w in text[start as usize..end].windows(3) {
                masks[hash(w)] |= 1 << i;
            }
        }
        Cells { starts, len: text.len(), masks }
    }

    /// Byte ranges outside of which no line contains `needle`.
    pub fn candidates(&self, needle: &[u8]) -> Vec<(usize, usize)> {
        let mut mask = !0u64 >> (64 - self.starts.len());
        for w in needle.windows(3).take(REACH - 2) {
            mask &= self.masks[hash(w)];
        }
        let start = |i: usize| self.starts.get(i).map_or(self.len, |&s| s as usize);
        (0..self.starts.len())
            .filter(|i| mask >> i & 1 == 1)
            .map(|i| (start(i), start(i + 1)))
            .collect()
    }
}
