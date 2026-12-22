//! What a search returns.
use crate::chunk::Part;
use crate::query::Query;
use crate::rank::{self, Histogram, Key, Matches};
use fzr_core::{Cancel, Chunk, Pool};
use std::sync::{Arc, OnceLock};

/// The matches of a query, best first. Sorting is put off until it is needed,
/// and does not go further than needed.
pub struct Results {
    pub(crate) query: Arc<Query>,
    pub(crate) pool: Arc<Pool>,
    pub(crate) chunks: Vec<Arc<Chunk>>,
    pub(crate) order: Order,
    pub(crate) len: usize,
}

pub(crate) enum Order {
    /// By rank.
    Ranked {
        parts: Vec<Arc<Part>>,
        scores: Arc<Histogram>,
        /// The best [`HEAD`] matches.
        head: Vec<Key>,
        /// The best [`MORE`] matches.
        more: OnceLock<Vec<Key>>,
        all: OnceLock<Vec<u32>>,
    },
    /// By position. `starts` counts the matches before each chunk; all items
    /// of a chunk match if it has no part.
    Original { parts: Vec<Option<Arc<Part>>>, starts: Vec<u32> },
}

/// Enough for any screen.
pub(crate) const HEAD: usize = 512;
/// Enough for a good deal of scrolling.
const MORE: usize = 16 << 10;

impl Results {
    pub(crate) fn original(
        query: Arc<Query>,
        pool: Arc<Pool>,
        chunks: Vec<Arc<Chunk>>,
        parts: Vec<Option<Arc<Part>>>,
    ) -> Results {
        let mut len = 0;
        let starts = chunks
            .iter()
            .zip(&parts)
            .map(|(chunk, part)| {
                let start = len;
                len += part.as_ref().map_or(chunk.len() as u32, |p| p.count);
                start
            })
            .collect();
        Results { query, pool, chunks, order: Order::Original { parts, starts }, len: len as usize }
    }

    /// Number of matches.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn tac(&self) -> bool {
        self.query.config.opts.tac
    }

    /// Global index of the item at `rank`, counted from 0 for the best.
    pub fn get(&self, rank: usize) -> Option<u32> {
        if rank >= self.len {
            return None;
        }
        Some(match &self.order {
            Order::Ranked { head, .. } if rank < head.len() => rank::index(head[rank], self.tac()),
            Order::Ranked { parts, scores, more, .. } if rank < MORE => {
                let best = || {
                    let (m, never) = (self.matches(parts), Cancel::new());
                    rank::best(&m, &[], &|_| false, scores, MORE, &self.pool, &never).unwrap()
                };
                rank::index(more.get_or_init(best)[rank], self.tac())
            }
            Order::Ranked { .. } => self.sorted()?[rank],
            Order::Original { parts, starts } => {
                let n = if self.tac() { self.len - 1 - rank } else { rank } as u32;
                let c = starts.partition_point(|&s| s <= n) - 1;
                let n = (n - starts[c]) as usize;
                self.chunks[c].base() + parts[c].as_ref().map_or(n, |p| p.nth(n)) as u32
            }
        })
    }

    /// Calls `f` with the global index of every match, best first.
    pub fn write_sorted(&self, f: &mut dyn FnMut(u32)) {
        if let Some(sorted) = self.sorted() {
            return sorted.iter().for_each(|&i| f(i));
        }
        let Order::Original { parts, .. } = &self.order else { unreachable!() };
        let mut chunk = |c: usize| {
            let (base, part) = (self.chunks[c].base(), &parts[c]);
            match (part, self.tac()) {
                (None, false) => (0..self.chunks[c].len()).for_each(|i| f(base + i as u32)),
                (None, true) => (0..self.chunks[c].len()).rev().for_each(|i| f(base + i as u32)),
                (Some(p), false) => crate::chunk::for_each_bit(&p.bits, |i| f(base + i as u32)),
                (Some(p), true) => (0..p.bits.len() * 64)
                    .rev()
                    .filter(|&i| p.has(i))
                    .for_each(|i| f(base + i as u32)),
            }
        };
        if self.tac() {
            (0..self.chunks.len()).rev().for_each(&mut chunk);
        } else {
            (0..self.chunks.len()).for_each(&mut chunk);
        }
    }

    /// The indexes of all matches, best first, or `None` if the results are
    /// in the original order and need no sorting.
    pub fn sorted(&self) -> Option<&[u32]> {
        match &self.order {
            Order::Ranked { parts, all, .. } => {
                Some(all.get_or_init(|| rank::all(&self.matches(parts), &self.pool)))
            }
            Order::Original { .. } => None,
        }
    }

    /// Whether the item with this global index is a match.
    pub fn contains(&self, index: u32) -> bool {
        let Some(c) = self.chunks.partition_point(|c| c.base() <= index).checked_sub(1) else {
            return false;
        };
        let i = (index - self.chunks[c].base()) as usize;
        match &self.order {
            Order::Ranked { parts, .. } => parts[c].has(i),
            Order::Original { parts, .. } => {
                i < self.chunks[c].len() && parts[c].as_ref().is_none_or(|p| p.has(i))
            }
        }
    }

    /// The rank of an item. Sorts everything if the item is not near the top.
    pub fn rank_of(&self, index: u32) -> Option<usize> {
        if !self.contains(index) {
            return None;
        }
        match &self.order {
            Order::Ranked { head, .. } => head
                .iter()
                .position(|&k| rank::index(k, self.tac()) == index)
                .or_else(|| self.sorted()?.iter().position(|&i| i == index)),
            Order::Original { parts, starts } => {
                let c = self.chunks.partition_point(|c| c.base() <= index) - 1;
                let i = (index - self.chunks[c].base()) as usize;
                let before = parts[c].as_ref().map_or(i, |p| {
                    let ones: u32 = p.bits[..i / 64].iter().map(|w| w.count_ones()).sum();
                    (ones + (p.bits[i / 64] & ((1 << (i % 64)) - 1)).count_ones()) as usize
                });
                let n = starts[c] as usize + before;
                Some(if self.tac() { self.len - 1 - n } else { n })
            }
        }
    }

    /// Byte ranges of `text` to highlight for the query of these results,
    /// sorted and disjoint.
    pub fn positions(&self, text: &[u8]) -> Vec<(u32, u32)> {
        self.query.positions(text)
    }

    fn matches<'a>(&'a self, parts: &'a [Arc<Part>]) -> Matches<'a> {
        Matches { query: &self.query, chunks: &self.chunks, parts, views: &[] }
    }
}
