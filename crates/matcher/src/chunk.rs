//! Runs a query over one chunk of items.
use crate::algo::Kind;
use crate::chars;
use crate::fields::Delimiter;
use crate::kernel::Kernel;
use crate::query::{Fast, FastTerm, ItemScratch, Query, select};
use fzr_core::kernel::*;
use fzr_core::{Cancel, Chunk, ChunkBuilder, Store};
use std::sync::Arc;

/// The matches of one chunk.
#[derive(Default)]
pub struct Part {
    /// One bit per item, or nothing at all if there are no matches.
    pub bits: Box<[u64]>,
    /// The score of each match, in order; empty if the query does not rank.
    pub scores: Box<[u16]>,
    pub count: u32,
    /// The highest score.
    pub best: u16,
    /// A score did not fit into 16 bits, so it cannot be added to others.
    pub inexact: bool,
    /// `Chunk::dead_count` when this was computed.
    pub dead: usize,
}

impl Part {
    pub fn bytes(&self) -> usize {
        size_of::<Part>() + self.bits.len() * 8 + self.scores.len() * 2
    }

    pub fn has(&self, item: usize) -> bool {
        self.bits.get(item / 64).is_some_and(|w| w >> (item % 64) & 1 == 1)
    }

    /// Position in the chunk of the `n`-th match.
    pub fn nth(&self, mut n: usize) -> usize {
        for (w, &word) in self.bits.iter().enumerate() {
            let ones = word.count_ones() as usize;
            if n < ones {
                let word = (0..n).fold(word, |w, _| w & (w - 1));
                return w * 64 + word.trailing_zeros() as usize;
            }
            n -= ones;
        }
        panic!("no such match")
    }

    /// The same matches without items that have been killed since.
    pub fn without_dead(&self, chunk: &Chunk) -> Part {
        let dead = chunk.dead_count();
        let mut scores = Vec::with_capacity(self.scores.len());
        let mut bits = self.bits.to_vec();
        let mut n = 0;
        for_each_bit(&self.bits, |i| {
            if chunk.is_dead(i) {
                bits[i / 64] &= !(1 << (i % 64));
            } else if let Some(&s) = self.scores.get(n) {
                scores.push(s);
            }
            n += 1;
        });
        Part { dead, inexact: self.inexact, ..Part::new(&bits, scores) }
    }

    fn new(bits: &[u64], scores: Vec<u16>) -> Part {
        let count = bits.iter().map(|w| w.count_ones()).sum();
        if count == 0 {
            return Part::default();
        }
        Part {
            bits: bits.into(),
            count,
            best: scores.iter().copied().max().unwrap_or(0),
            scores: scores.into(),
            inexact: false,
            dead: 0,
        }
    }
}

#[inline]
pub fn for_each_bit(bits: &[u64], mut f: impl FnMut(usize)) {
    for (w, &word) in bits.iter().enumerate() {
        let mut word = word;
        while word != 0 {
            f(w * 64 + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}

/// What a chunk's items look like to the search. Built on first use.
pub struct View {
    /// Length of the longest item.
    longest: usize,
    /// With `--nth`, one chunk per range, with the same items reduced to what
    /// that range selects.
    fields: Vec<Arc<Chunk>>,
}

impl View {
    pub fn new(chunk: &Chunk, query: &Query) -> View {
        let opts = &query.config.opts;
        let longest = chunk.items().iter().map(|s| s.len).max().unwrap_or(0) as usize;
        let mut parts: Vec<ChunkBuilder> = opts.nth.iter().map(|_| ChunkBuilder::new()).collect();
        if !parts.is_empty() {
            let mut fields = Vec::new();
            for i in 0..chunk.len() {
                let text = chunk.text(i);
                let valid = match opts.delimiter {
                    Delimiter::Regex(_) => chars::to_valid(text),
                    _ => "".into(),
                };
                let text = if valid.is_empty() { text } else { valid.as_bytes() };
                opts.delimiter.split(text, &mut fields);
                for (part, range) in parts.iter_mut().zip(select(text, &fields, opts)) {
                    part.push(&text[range]);
                }
            }
        }
        let build = |b| Store::new().push(b);
        View { longest, fields: parts.into_iter().map(build).collect() }
    }

    pub fn bytes(&self) -> usize {
        self.fields.iter().map(|c| c.raw().len() + c.len() * 24).sum::<usize>() + size_of::<View>()
    }
}

/// Buffers of one worker thread.
#[derive(Default)]
pub struct Worker {
    kernel: <Kernel as FuzzyKernel>::Scratch,
    hits: Vec<Hit>,
    pub item: ItemScratch,
    /// Items that match all sets so far, and those that match the current one.
    candidates: Vec<u64>,
    matched: Vec<u64>,
    /// Items the current set has yet to be decided for, and a mask over them.
    rest: Vec<u64>,
    mask: Vec<u64>,
    /// Scores by item: of the current set, and the sum of earlier ones.
    set_score: Vec<i32>,
    total: Vec<i32>,
}

/// A set of terms whose scores for the chunk are known from an earlier query.
pub type KnownSets<'a> = [Option<&'a Part>];

/// Finds the matches of `query` among the items of `base`, or among all.
/// Returns `None` if cancelled.
pub fn search(
    query: &Query,
    chunk: &Chunk,
    view: &View,
    base: Option<&Part>,
    known: &KnownSets,
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<Part> {
    let dead = chunk.dead_count();
    if base.is_some_and(|b| b.count == 0) {
        return Some(Part { dead, ..Part::default() });
    }
    let words = chunk.len().div_ceil(64);
    w.candidates.clear();
    match base {
        Some(base) => w.candidates.extend_from_slice(&base.bits),
        None => {
            w.candidates.resize(words, !0);
            if chunk.len() % 64 != 0 {
                w.candidates[words - 1] = (1 << (chunk.len() % 64)) - 1;
            }
        }
    }
    if dead > 0 {
        for (i, word) in w.candidates.iter_mut().enumerate() {
            for bit in 0..64.min(chunk.len() - i * 64) {
                *word &= !((chunk.is_dead(i * 64 + bit) as u64) << bit);
            }
        }
    }
    let ranked = query.is_ranked();
    let part = match &query.sets[..] {
        [set] if let Some(kernel) = alone(set) && view.is_simple(chunk, set[0].term.text.len()) => {
            // The common case: all of it can be left to the kernel.
            w.hits.clear();
            let all = base.is_none() && dead == 0;
            kernel.run(chunk, (!all).then_some(&w.candidates), &mut w.kernel, &mut w.hits);
            w.matched.clear();
            w.matched.resize(words, 0);
            w.hits.iter().for_each(|h| w.matched[h.item as usize / 64] |= 1 << (h.item % 64));
            let scores = if ranked { w.hits.iter().map(|h| h.score).collect() } else { Vec::new() };
            Part::new(&w.matched, scores)
        }
        _ => search_sets(query, chunk, view, known, w, cancel)?,
    };
    if cancel.is_cancelled() {
        return None;
    }
    Some(Part { dead, ..part })
}

/// The kernel of a query that is a single fuzzy term.
fn alone(set: &[FastTerm]) -> Option<&Kernel> {
    match set {
        [FastTerm { term, fast: Fast::Kernel(k) }] if !term.inverse => Some(k),
        _ => None,
    }
}

impl View {
    /// Whether a kernel can deal with every item of the chunk.
    fn is_simple(&self, chunk: &Chunk, needle: usize) -> bool {
        self.fields.is_empty()
            && fits_v2(self.longest, needle)
            && chunk.meta().non_ascii.iter().all(|&w| w == 0)
    }
}

/// Whether fzf uses the dynamic programming algorithm. Longer items go to the
/// scalar code, whose scores for them can be negative and depend on the
/// direction of the search.
fn fits_v2(text: usize, needle: usize) -> bool {
    text * needle <= V2_MAX_CELLS && needle <= V2_MAX_PATTERN
}

fn search_sets(
    query: &Query,
    chunk: &Chunk,
    view: &View,
    known: &KnownSets,
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<Part> {
    let words = w.candidates.len();
    let ranked = query.is_ranked();
    w.total.clear();
    w.total.resize(chunk.len(), 0);
    w.set_score.resize(chunk.len().max(w.set_score.len()), 0);
    let mut order: Vec<usize> = (0..query.sets.len()).collect();
    order.sort_by_key(|&s| (known.get(s).is_none_or(|k| k.is_none()), cost(&query.sets[s])));
    for s in order {
        w.matched.clear();
        if let Some(Some(known)) = known.get(s) {
            if known.count == 0 {
                return Some(Part::default());
            }
            w.matched.extend(w.candidates.iter().zip(&known.bits).map(|(a, b)| a & b));
            let mut before = 0;
            for (i, (&all, &wanted)) in known.bits.iter().zip(&w.matched).enumerate() {
                for_each_bit(&[wanted], |bit| {
                    let rank = before + (all & ((1 << bit) - 1)).count_ones() as usize;
                    w.total[i * 64 + bit] += known.scores[rank] as i32;
                });
                before += all.count_ones() as usize;
            }
            std::mem::swap(&mut w.candidates, &mut w.matched);
            continue;
        }
        w.matched.resize(words, 0);
        search_set(query, &query.sets[s], chunk, view, ranked, w, cancel)?;
        std::mem::swap(&mut w.candidates, &mut w.matched);
        if w.candidates.iter().all(|&w| w == 0) {
            return Some(Part::default());
        }
        if query.sets.len() == 1 {
            std::mem::swap(&mut w.total, &mut w.set_score);
        } else if ranked {
            let (total, scores) = (&mut w.total, &w.set_score);
            for_each_bit(&w.candidates, |i| total[i] = total[i].saturating_add(scores[i]));
        }
    }
    let mut scores = Vec::new();
    let mut inexact = false;
    if ranked {
        for_each_bit(&w.candidates, |i| {
            let score = w.total[i].clamp(0, u16::MAX as i32);
            inexact |= score != w.total[i];
            scores.push(score as u16);
        });
    }
    Some(Part { inexact, ..Part::new(&w.candidates, scores) })
}

/// Sets that are cheap to test and likely to leave little go first.
fn cost(set: &[FastTerm]) -> (usize, std::cmp::Reverse<usize>) {
    let fuzzy = set.iter().any(|t| t.term.kind == Kind::Fuzzy);
    let class = match (set, fuzzy) {
        ([t], _) if t.term.inverse => 3,
        ([_], false) => 0,
        ([_], true) => 1,
        _ => 2,
    };
    (class, std::cmp::Reverse(set.iter().map(|t| t.term.text.len()).min().unwrap_or(0)))
}

/// Leaves the candidates that match in `w.matched` and their scores in
/// `w.set_score`.
fn search_set(
    query: &Query,
    set: &[FastTerm],
    chunk: &Chunk,
    view: &View,
    ranked: bool,
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<()> {
    let single = [chunk];
    let fields: Vec<&Chunk> = view.fields.iter().map(|c| &**c).collect();
    let texts = if fields.is_empty() { &single[..] } else { &fields };
    let mut undecided = std::mem::take(&mut w.rest);
    undecided.clear();
    undecided.extend_from_slice(&w.candidates);
    for t in set {
        // Terms are tried in turn until one matches. An inverse term that does
        // not match selects the item, but a later term may still score it.
        let mut left = undecided.clone();
        for needle in 0..1 + t.term.alt.is_some() as usize {
            for text in texts {
                let scored = ranked && !t.term.inverse;
                search_term(query, t, needle, text, view, &mut left, scored, w, cancel)?;
            }
        }
        for i in 0..undecided.len() {
            let found = undecided[i] & !left[i];
            if t.term.inverse {
                let selected = left[i] & !w.matched[i];
                w.matched[i] |= left[i];
                for_each_bit(&[selected], |bit| w.set_score[i * 64 + bit] = 0);
            } else {
                w.matched[i] |= found;
                undecided[i] = left[i];
            }
        }
    }
    w.rest = undecided;
    Some(())
}

/// Searches the items in `left` for one needle of a term, clears the bits of
/// those that match and notes their scores.
#[allow(clippy::too_many_arguments)]
fn search_term(
    query: &Query,
    t: &FastTerm,
    needle: usize,
    text: &Chunk,
    view: &View,
    left: &mut [u64],
    scored: bool,
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<()> {
    if cancel.is_cancelled() {
        return None;
    }
    let algo = &query.config.algo;
    let non_ascii = &text.meta().non_ascii;
    let mut mask = std::mem::take(&mut w.mask);
    let set_score = &mut w.set_score;
    let mut hit = |i: usize, score: i64, left: &mut [u64]| {
        left[i / 64] &= !(1 << (i % 64));
        if scored {
            set_score[i] = score.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
    };
    let needle = t.term.needles().nth(needle)?;

    // Items the fast paths do not decide are left for the loop at the end.
    let mut ascii_left = false;
    match &t.fast {
        Fast::Never => {}
        Fast::Kernel(kernel) => {
            mask.clear();
            mask.extend(left.iter().zip(non_ascii).map(|(l, n)| l & !n));
            if !fits_v2(view.longest, needle.text.len()) {
                for (i, item) in text.items().iter().enumerate() {
                    if !fits_v2(item.len as usize, needle.text.len()) {
                        ascii_left = true;
                        mask[i / 64] &= !(1 << (i % 64));
                    }
                }
            }
            w.hits.clear();
            kernel.run(text, Some(&mask), &mut w.kernel, &mut w.hits);
            w.hits.iter().for_each(|h| hit(h.item as usize, h.score as i64, left));
        }
        Fast::Scan(scan) => {
            mask.clear();
            mask.extend(left.iter().zip(non_ascii).map(|(l, n)| l & !n));
            scan.scan(algo, text, &mask, scored, &mut |i, score| hit(i, score, left));
        }
        Fast::Single(_) => ascii_left = true,
    }
    let sig = match t.fast {
        Fast::Single(sig) => sig,
        _ => 0,
    };
    let sigs = &text.meta().sig;
    for i in 0..left.len() {
        let ascii = if ascii_left { left[i] & !non_ascii[i] } else { 0 };
        let wide = left[i] & non_ascii[i];
        if ascii | wide != 0 && cancel.is_cancelled() {
            return None;
        }
        for_each_bit(&[ascii], |bit| {
            let at = i * 64 + bit;
            let item = text.text(at);
            let done = matches!(t.fast, Fast::Kernel(_)) && fits_v2(item.len(), needle.text.len());
            if !done
                && sig & !sigs[at] == 0
                && let Some(m) = algo.find(item, &needle, None, &mut w.item.algo)
            {
                hit(at, m.score, left);
            }
        });
        for_each_bit(&[wide], |bit| {
            chars::decode(text.text(i * 64 + bit), &mut w.item.runes);
            if let Some(m) = algo.find(&w.item.runes[..], &needle, None, &mut w.item.algo) {
                hit(i * 64 + bit, m.score, left);
            }
        });
    }
    w.mask = mask;
    Some(())
}
