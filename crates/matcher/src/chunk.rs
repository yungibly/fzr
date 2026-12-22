//! Runs a query over one chunk of items.
use crate::algo::Kind;
use crate::ascii::keep_containing;
use crate::chars;
use crate::kernel::Kernel;
use crate::query::{Fast, FastSet, FastTerm, ItemScratch, Query, select};
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;
use fzr_core::{Cancel, Chunk, ChunkBuilder, Store};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};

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

    /// Calls `f` with each match and its score.
    pub fn for_each(&self, mut f: impl FnMut(usize, u16)) {
        let mut scores = self.scores.iter();
        for_each_bit(&self.bits, |i| f(i, scores.next().copied().unwrap_or(0)));
    }

    /// The same matches without items that have been killed since.
    pub fn without_dead(&self, chunk: &Chunk) -> Part {
        let dead = chunk.dead_count();
        let mut bits = self.bits.to_vec();
        let mut scores = Vec::with_capacity(self.scores.len());
        self.for_each(|i, score| {
            if chunk.is_dead(i) {
                bits[i / 64] &= !(1 << (i % 64));
            } else if !self.scores.is_empty() {
                scores.push(score);
            }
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
            best: scores.iter().fold(0, |a, &b| a.max(b)),
            scores: scores.into(),
            inexact: false,
            dead: 0,
        }
    }
}

#[inline(always)]
pub fn for_each_bit(bits: &[u64], mut f: impl FnMut(usize)) {
    for (w, &word) in bits.iter().enumerate() {
        let mut word = word;
        while word != 0 {
            f(w * 64 + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}

fn count_ones(bits: &[u64]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

/// What the search needs to know about a chunk, apart from its `Meta`. Built on
/// first use.
pub struct View {
    /// Length of the longest item.
    longest: usize,
    /// Items with characters outside ASCII that can match ASCII ones.
    folds: Vec<u64>,
    /// With `--nth`, one chunk per range, with the same items reduced to what
    /// that range selects.
    fields: Vec<Arc<Chunk>>,
    names: OnceLock<Names>,
}

impl View {
    /// Returns `None` if cancelled.
    pub fn new(chunk: &Chunk, query: &Query, cancel: &Cancel) -> Option<View> {
        let longest = chunk.items().iter().map(|s| s.len).max().unwrap_or(0) as usize;
        let non_ascii = &chunk.meta().non_ascii;
        let mut folds = vec![0; non_ascii.len()];
        for_each_bit(non_ascii, |i| {
            let folds_any = !cancel.is_cancelled() && chars::any_becomes_ascii(chunk.text(i));
            folds[i / 64] |= (folds_any as u64) << (i % 64);
        });

        let opts = &query.config.opts;
        let mut parts: Vec<ChunkBuilder> = opts.nth.iter().map(|_| ChunkBuilder::new()).collect();
        if !parts.is_empty() {
            let mut fields = Vec::new();
            for i in 0..chunk.len() {
                if cancel.is_cancelled() {
                    return None;
                }
                let text = chunk.text(i);
                opts.delimiter.split(text, &mut fields);
                for (part, range) in parts.iter_mut().zip(select(text, &fields, opts)) {
                    part.push(&text[range]);
                }
            }
        }
        let build = |b| Store::new().push(b);
        let fields = parts.into_iter().map(build).collect();
        let view = View { longest, folds, fields, names: OnceLock::new() };
        (!cancel.is_cancelled()).then_some(view)
    }

    pub fn bytes(&self) -> usize {
        let fields: usize = self.fields.iter().map(|c| c.raw().len() + c.len() * 24).sum();
        // Counts `names` whether it is there or not.
        size_of::<View>() + self.folds.len() * (8 + 64 * 8) + fields
    }

    pub fn names(&self) -> &Names {
        let items = self.folds.len() * 64;
        self.names.get_or_init(|| Names((0..items).map(|_| AtomicU64::new(0)).collect()))
    }

    /// Whether a kernel can deal with every item of the chunk.
    fn is_simple(&self, chunk: &Chunk, needle: usize) -> bool {
        self.fields.is_empty()
            && fits_v2(self.longest, needle)
            && chunk.meta().non_ascii.iter().all(|&w| w == 0)
    }
}

/// The characters in the file name of each item, as in `Meta::sig`, for items
/// that somebody has asked about; zero for the others.
pub struct Names(Box<[AtomicU64]>);

static SIGNATURE_BITS: LazyLock<[u64; 256]> =
    LazyLock::new(|| std::array::from_fn(|b| signature_bit(b as u8)));

impl Names {
    /// Whether an item has a slash and lacks one of the characters in `sig`
    /// from its last slash on.
    pub fn lacks(&self, sig: u64, chunk: &Chunk, i: usize) -> bool {
        let known = &self.0[i];
        let mut name = known.load(Ordering::Relaxed);
        if name == 0 {
            let text = chunk.text(i);
            name = match memchr::memrchr2(b'/', b'\\', text) {
                Some(slash) if text.is_ascii() => {
                    let bits = &*SIGNATURE_BITS;
                    text[slash..].iter().fold(0, |sig, &b| sig | bits[b as usize])
                }
                _ => !0,
            };
            known.store(name, Ordering::Relaxed);
        }
        sig & !name != 0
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
    /// Items for which no term of the current set has settled the outcome,
    /// and those of them that the current term does not match.
    undecided: Vec<u64>,
    left: Vec<u64>,
    /// Items to be handled by a kernel or scan.
    mask: Vec<u64>,
    /// Scores by item: of the current set, and the sum of earlier ones.
    set_score: Vec<i32>,
    total: Vec<i32>,
}

/// Finds the matches of `query` among the items of `base`, or among all.
/// `known` may hold results of queries that consist of one of the sets only.
/// Returns `None` if cancelled.
pub fn search(
    query: &Query,
    chunk: &Chunk,
    view: &View,
    base: Option<&Part>,
    known: &[Option<&Part>],
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<Part> {
    // Read first, so that items killed from now on are noticed next time.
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
            if !chunk.len().is_multiple_of(64) {
                w.candidates[words - 1] = (1 << (chunk.len() % 64)) - 1;
            }
        }
    }
    if dead > 0 {
        for i in 0..chunk.len() {
            w.candidates[i / 64] &= !((chunk.is_dead(i) as u64) << (i % 64));
        }
    }
    let part = match &query.sets[..] {
        [set] if let Some(kernel) = set.alone() && view.is_simple(chunk, set.terms[0].term.text.len()) => {
            // The common case: all of it can be left to the kernel.
            w.hits.clear();
            let all = base.is_none() && dead == 0;
            kernel.run(chunk, (!all).then_some(&w.candidates), &mut w.kernel, &mut w.hits);
            w.matched.clear();
            w.matched.resize(words, 0);
            w.hits.iter().for_each(|h| w.matched[h.item as usize / 64] |= 1 << (h.item % 64));
            let ranked = query.is_ranked();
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

/// Whether fzf uses the dynamic programming algorithm. Longer items go to the
/// scalar code: their scores can be negative, and depend on the direction of
/// the search.
fn fits_v2(text: usize, needle: usize) -> bool {
    text * needle <= V2_MAX_CELLS && needle <= V2_MAX_PATTERN
}

/// Tests one set after the other, each on the items that are left.
fn search_sets(
    query: &Query,
    chunk: &Chunk,
    view: &View,
    known: &[Option<&Part>],
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<Part> {
    let ranked = query.is_ranked();
    let meta = chunk.meta();
    keep_containing(query.sig, &meta.sig, &meta.non_ascii, &mut w.candidates);
    w.total.clear();
    w.total.resize(chunk.len(), 0);
    if w.set_score.len() < chunk.len() {
        w.set_score.resize(chunk.len(), 0);
    }

    let known = |s: usize| known.get(s).copied().flatten();
    let mut order: Vec<usize> = (0..query.sets.len()).collect();
    let urgency = |s: usize| if known(s).is_some() { -1.0 } else { query.sets[s].urgency() };
    order.sort_by(|&a, &b| urgency(a).total_cmp(&urgency(b)));
    for (nth, s) in order.into_iter().enumerate() {
        let before = count_ones(&w.candidates);
        if before == 0 {
            break;
        }
        w.matched.clear();
        if let Some(known) = known(s) {
            w.matched.extend(w.candidates.iter().zip(&known.bits).map(|(a, b)| a & b));
            w.matched.resize(w.candidates.len(), 0);
            let mut rank = 0;
            for (i, (&all, &wanted)) in known.bits.iter().zip(&w.matched).enumerate() {
                for_each_bit(&[wanted], |bit| {
                    let rank = rank + (all & ((1 << bit) - 1)).count_ones() as usize;
                    // There are no scores if the terms are inverse.
                    w.total[i * 64 + bit] += known.scores.get(rank).map_or(0, |&s| s as i32);
                });
                rank += all.count_ones() as usize;
            }
            std::mem::swap(&mut w.candidates, &mut w.matched);
            continue;
        }
        w.matched.resize(w.candidates.len(), 0);
        search_set(query, &query.sets[s], chunk, view, ranked, w, cancel)?;
        std::mem::swap(&mut w.candidates, &mut w.matched);
        query.sets[s].note(before, count_ones(&w.candidates));
        if ranked {
            if nth == 0 && query.sets.len() == 1 {
                std::mem::swap(&mut w.total, &mut w.set_score);
            } else {
                let (total, scores) = (&mut w.total, &w.set_score);
                for_each_bit(&w.candidates, |i| total[i] = total[i].saturating_add(scores[i]));
            }
        }
    }
    let mut scores = Vec::new();
    let mut inexact = false;
    if ranked {
        scores.reserve_exact(count_ones(&w.candidates));
        for_each_bit(&w.candidates, |i| {
            let score = w.total[i].clamp(0, u16::MAX as i32);
            inexact |= score != w.total[i];
            scores.push(score as u16);
        });
    }
    Some(Part { inexact, ..Part::new(&w.candidates, scores) })
}

/// Leaves the candidates that match in `w.matched`, which must be all zeros,
/// and their scores in `w.set_score`.
fn search_set(
    query: &Query,
    set: &FastSet,
    chunk: &Chunk,
    view: &View,
    ranked: bool,
    w: &mut Worker,
    cancel: &Cancel,
) -> Option<()> {
    let whole = [chunk];
    let fields: Vec<&Chunk> = view.fields.iter().map(|c| &**c).collect();
    let texts = if fields.is_empty() { &whole[..] } else { &fields };
    let mut undecided = std::mem::take(&mut w.undecided);
    let mut left = std::mem::take(&mut w.left);
    undecided.clone_from(&w.candidates);
    let mut complete = Some(());
    for t in &set.terms {
        // Terms are tried in turn until one matches. An inverse term that does
        // not match selects the item, but a later term may still score it.
        left.clone_from(&undecided);
        for needle in 0..1 + t.term.alt.is_some() as usize {
            for text in texts {
                let scored = ranked && !t.term.inverse;
                complete = complete
                    .and_then(|_| search_term(query, t, needle, text, view, &mut left, scored, w, cancel));
            }
        }
        for i in 0..undecided.len() {
            if t.term.inverse {
                let selected = left[i] & !w.matched[i];
                w.matched[i] |= left[i];
                for_each_bit(&[selected], |bit| w.set_score[i * 64 + bit] = 0);
            } else {
                w.matched[i] |= undecided[i] & !left[i];
                undecided[i] = left[i];
            }
        }
    }
    (w.undecided, w.left) = (undecided, left);
    complete
}

/// Searches the items in `left` for one needle of a term, clears the bits of
/// those that match and, if `scored`, notes their scores.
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
    let non_ascii = &text.meta().non_ascii[..];
    let set_score = &mut w.set_score[..text.len()];
    let mut hit = |i: usize, score: i64, left: &mut [u64]| {
        left[i / 64] &= !(1 << (i % 64));
        if scored {
            set_score[i] = score.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
    };
    let sieve = &t.sieves[needle];
    let needle = t.term.needles().nth(needle)?;
    let fits = |item: usize| fits_v2(text.items()[item].len as usize, needle.text.len());

    // Items the fast paths do not decide are left for the loop at the end.
    let mut ascii_left = false;
    let mask = &mut w.mask;
    mask.clear();
    mask.extend(left.iter().zip(non_ascii).map(|(l, n)| l & !n));
    // fzf scores fuzzy matches in long items by other rules.
    let limited = needle.kind == Kind::Fuzzy || matches!(t.fast, Fast::Kernel(_));
    if limited && !fits_v2(view.longest, needle.text.len()) {
        ascii_left = true;
        (0..text.len()).filter(|&i| !fits(i)).for_each(|i| mask[i / 64] &= !(1 << (i % 64)));
    }
    match &t.fast {
        Fast::Never => ascii_left = false,
        Fast::Kernel(kernel) => {
            w.hits.clear();
            kernel.run(text, Some(mask), &mut w.kernel, &mut w.hits);
            w.hits.iter().for_each(|h| hit(h.item as usize, h.score as i64, left));
        }
        Fast::Twice(kernel, scan) if scored => {
            w.hits.clear();
            kernel.run(text, Some(mask), &mut w.kernel, &mut w.hits);
            mask.fill(0);
            let score = |bonus: i16| (SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER) as u16;
            let unsure = score(BONUS_BOUNDARY)..score(scan.top_bonus(algo));
            for h in &w.hits {
                if unsure.contains(&h.score) {
                    mask[h.item as usize / 64] |= 1 << (h.item % 64);
                } else {
                    hit(h.item as usize, h.score as i64, left);
                }
            }
            scan.scan(algo, text, mask, scored, &mut |i, score| hit(i, score, left));
        }
        Fast::Scan(scan) | Fast::Twice(_, scan) => {
            scan.scan(algo, text, mask, scored, &mut |i, score| hit(i, score, left));
        }
        Fast::Single => ascii_left = true,
    }
    let sigs = &text.meta().sig;
    for i in 0..left.len() {
        let ascii = if ascii_left { left[i] & !non_ascii[i] } else { 0 };
        let wide = left[i] & non_ascii[i];
        for_each_bit(&[ascii], |bit| {
            let item = i * 64 + bit;
            let skip = !matches!(t.fast, Fast::Single) && fits(item) || cancel.is_cancelled();
            if !skip && let Some(m) = algo.find(text.text(item), &needle, None, &mut w.item.algo) {
                hit(item, m.score, left);
            }
        });
        for_each_bit(&[wide], |bit| {
            let item = i * 64 + bit;
            let folds = view.folds[i] >> bit & 1 == 1;
            if cancel.is_cancelled() || !sieve.passes(text.text(item), sigs[item], folds) {
                return;
            }
            chars::decode(text.text(item), &mut w.item.runes);
            if let Some(m) = algo.find(&w.item.runes[..], &needle, None, &mut w.item.algo) {
                hit(item, m.score, left);
            }
        });
    }
    (!cancel.is_cancelled()).then_some(())
}

/// Rough time to test an item for a term, relative to other kinds of terms.
pub fn cost(kind: Kind, fast: &Fast) -> f32 {
    match (kind, fast) {
        (Kind::Prefix | Kind::Suffix | Kind::Equal, _) => 1.0,
        (_, Fast::Scan(_)) => 2.0,
        (_, Fast::Kernel(_) | Fast::Twice(..)) => 6.0,
        (_, Fast::Never) => 1.0,
        (_, Fast::Single) => 40.0,
    }
}
