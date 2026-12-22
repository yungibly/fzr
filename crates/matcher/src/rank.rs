//! Orders matches: by score, then by the criteria of `--tiebreak`, then by
//! position. Only as many are sorted as somebody asks for.
use crate::algo::{Kind, Text};
use crate::chunk::{Part, for_each_bit};
use crate::query::{Fast, ItemScratch, Query};
use crate::{Criterion, chars};
use fzr_core::{Chunk, Pool};
use std::sync::{Arc, Mutex};

/// The matches of a query, chunk by chunk.
pub struct Matches<'a> {
    pub query: &'a Query,
    pub chunks: &'a [Arc<Chunk>],
    pub parts: &'a [Arc<Part>],
}

/// Sort keys, best first: the inverted score, the criteria and the position,
/// from high to low bits: 16, 48 and 32 bits.
pub type Key = u128;
const SCORE_SHIFT: u32 = 80;

pub fn index(key: Key, tac: bool) -> u32 {
    if tac { !(key as u32) } else { key as u32 }
}

/// The inverted score in the place it has in a key.
fn score_key(score: u16) -> Key {
    ((u16::MAX - score) as Key) << SCORE_SHIFT
}

impl Query {
    fn criteria(&self) -> impl Iterator<Item = Criterion> {
        self.config.opts.tiebreak.iter().copied().filter(|&c| c != Criterion::Index)
    }

    /// The values of all criteria after the score, 16 bits each, most
    /// significant first. Lower is better.
    fn tiebreak(&self, chunk: &Chunk, i: usize, s: &mut ItemScratch) -> u64 {
        let ascii = chunk.meta().non_ascii[i / 64] >> (i % 64) & 1 == 0;
        let trim_len = chunk.meta().trim_len[i];
        let mut key = 0;
        let mut spans = None;
        let mut shift = 48;
        for criterion in self.criteria() {
            shift -= 16;
            let value = match criterion {
                Criterion::Length => trim_len,
                Criterion::Pathname if ascii && self.misses_file_name(chunk.text(i)) => u16::MAX,
                _ => {
                    let text = chunk.text(i);
                    let spans = spans.get_or_insert_with(|| self.spans(text, s));
                    if ascii {
                        value(criterion, text, trim_len, spans)
                    } else {
                        chars::decode(text, &mut s.runes);
                        value(criterion, &s.runes[..], trim_len, spans)
                    }
                }
            };
            key |= (value as u64) << shift;
        }
        key
    }

    /// Whether the only term cannot match within the file name. Settles the
    /// pathname criterion for most items without aligning the term.
    fn misses_file_name(&self, text: &[u8]) -> bool {
        let ([set], true) = (&self.sets[..], self.config.opts.nth.is_empty()) else { return false };
        let [t] = &set[..] else { return false };
        if matches!(t.fast, Fast::Never) || t.term.inverse {
            return false;
        }
        let Some(slash) = memchr::memrchr2(b'/', b'\\', text) else { return false };
        let mut rest = text[slash..].iter();
        let fold = |b: u8| if t.term.case_sensitive { b } else { b.to_ascii_lowercase() };
        !t.term.text.iter().all(|&c| rest.any(|&b| fold(b) as u32 == c))
    }

    /// First beginning, first end and last end of the terms' matches.
    fn spans(&self, text: &[u8], s: &mut ItemScratch) -> Option<Spans> {
        let mut spans = Vec::with_capacity(self.sets.len());
        self.find(text, &mut spans, None, s);
        let valid = || spans.iter().filter(|(begin, end)| begin < end);
        // fzf loses track beyond this column, except for the simplest queries.
        let limit = if self.is_direct() { usize::MAX } else { u16::MAX as usize };
        Some(Spans {
            begin: valid().map(|s| s.0).min()?.min(limit),
            first_end: valid().map(|s| s.1).min()?.min(limit),
            end: valid().map(|s| s.1).max()?,
        })
    }

    /// Whether this is what fzf calls a direct query: a single fuzzy term.
    fn is_direct(&self) -> bool {
        let opts = &self.config.opts;
        let term = match &self.pattern.sets[..] {
            [set] if opts.extended && opts.nth.is_empty() => &set[..],
            _ => &[],
        };
        matches!(term, [t] if t.kind == Kind::Fuzzy && !t.inverse && t.alt.is_none())
    }
}

fn value<T: Text>(criterion: Criterion, text: T, trim_len: u16, spans: &Option<Spans>) -> u16 {
    let saturate = |v: usize| v.min(u16::MAX as usize) as u16;
    let Some(Spans { begin, first_end, end }) = *spans else { return u16::MAX };
    let n = text.len();
    let space = |i: &usize| chars::is_space(text.at(*i));
    let indent = || (0..n).find(|&i| i == begin || !space(&i)).unwrap_or(n.max(1) - 1);
    match criterion {
        Criterion::Chunk => {
            let from = (0..begin).rev().find(space).map_or(0, |i| i + 1);
            let to = (end..n).find(space).unwrap_or(n);
            saturate(to.saturating_sub(from))
        }
        Criterion::Pathname => {
            let slash = |&i: &usize| matches!(text.at(i), 0x2F | 0x5C);
            match (0..n).rev().find(slash) {
                None => saturate(begin + 1),
                Some(slash) if slash <= begin => saturate(begin - slash),
                Some(_) => u16::MAX,
            }
        }
        Criterion::Begin => saturate(first_end.saturating_sub(indent())),
        Criterion::End => {
            let most = u16::MAX as i64;
            (most - most * (end as i64 - indent() as i64) / (trim_len as i64 + 1)).clamp(0, most) as u16
        }
        Criterion::Length | Criterion::Index => unreachable!("not about the match"),
    }
}

struct Spans {
    begin: usize,
    first_end: usize,
    end: usize,
}

/// Keeps the `limit` lowest keys it is given.
struct Best {
    keys: Vec<Key>,
    limit: usize,
    /// Keys from here on are not among the lowest.
    bound: Key,
}

impl Best {
    fn new(limit: usize) -> Best {
        Best { keys: Vec::new(), limit, bound: Key::MAX }
    }
    #[inline]
    fn push(&mut self, key: Key) {
        if key < self.bound {
            self.keys.push(key);
            if self.keys.len() >= self.limit * 2 + 64 {
                self.trim();
            }
        }
    }
    fn trim(&mut self) {
        if self.keys.len() > self.limit {
            self.keys.select_nth_unstable(self.limit - 1);
            self.keys.truncate(self.limit);
            self.bound = self.keys[self.limit - 1];
        }
    }
}

/// How many matches have each score.
#[derive(Clone, Default)]
pub struct Histogram(Vec<u32>);

impl Histogram {
    pub fn add(&mut self, part: &Part) {
        if part.count > 0 && self.0.len() <= part.best as usize {
            self.0.resize(part.best as usize + 1, 0);
        }
        part.scores.iter().for_each(|&s| self.0[s as usize] += 1);
    }
    pub fn merge(&mut self, other: &Histogram) {
        if self.0.len() < other.0.len() {
            self.0.resize(other.0.len(), 0);
        }
        self.0.iter_mut().zip(&other.0).for_each(|(a, b)| *a += b);
    }
    pub fn clear(&mut self) {
        self.0.clear();
    }
    /// The highest score that at least `n` matches reach.
    fn cutoff(&self, n: usize) -> u16 {
        let mut seen = 0;
        let reached = |&score: &usize| {
            seen += self.0[score] as usize;
            seen >= n
        };
        (0..self.0.len()).rev().find(reached).unwrap_or(0) as u16
    }
}

/// The keys of the best `limit` matches, sorted. `head` has those of the parts
/// for which `done` is true. `scores` covers all parts.
pub fn best(
    m: &Matches,
    head: &[Key],
    done: &(dyn Fn(usize) -> bool + Sync),
    scores: &Histogram,
    limit: usize,
    pool: &Pool,
) -> Vec<Key> {
    let cutoff = scores.cutoff(limit);
    let todo: Vec<usize> =
        (0..m.parts.len()).filter(|&c| m.parts[c].count > 0 && m.parts[c].best >= cutoff && !done(c)).collect();
    let workers: Vec<Mutex<(Best, ItemScratch)>> =
        (0..pool.threads()).map(|_| Mutex::new((Best::new(limit), ItemScratch::default()))).collect();
    let bound = if head.len() >= limit { head[limit - 1] } else { Key::MAX };
    let tac = m.query.config.opts.tac;
    const GROUP: usize = 4;
    pool.run(todo.len().div_ceil(GROUP), |w, g| {
        let (best, scratch) = &mut *workers[w].lock().unwrap();
        best.bound = best.bound.min(bound);
        for &c in &todo[g * GROUP..todo.len().min((g + 1) * GROUP)] {
            let (chunk, part) = (&m.chunks[c], &m.parts[c]);
            let mut rank = 0;
            for (i, &word) in part.bits.iter().enumerate() {
                let scores = &part.scores[rank..rank + word.count_ones() as usize];
                rank += scores.len();
                if scores.iter().fold(false, |any, &s| any | (s >= cutoff)) {
                    let mut scores = scores.iter();
                    for_each_bit(&[word], |bit| {
                        let &score = scores.next().unwrap();
                        let item = i * 64 + bit;
                        if score >= cutoff && score_key(score) < best.bound {
                            let index = chunk.base() + item as u32;
                            let tie = if tac { !index } else { index };
                            let criteria = m.query.tiebreak(chunk, item, scratch) as Key;
                            best.push(score_key(score) | criteria << 32 | tie as Key);
                        }
                    });
                }
            }
        }
    });
    let mut all = head.to_vec();
    for w in workers {
        all.append(&mut w.into_inner().unwrap().0.keys);
    }
    all.sort_unstable();
    all.truncate(limit);
    all
}

/// What is sorted within matches of the same score: the criteria above the
/// position, in as few bytes as they need.
trait Record: Copy + Ord + Send + Sync + Default {
    fn new(criteria: u64, index: u32) -> Self;
    /// The criteria again.
    fn criteria(self) -> u64;
    fn index(self) -> u32;
}
/// For a single criterion.
impl Record for u64 {
    fn new(criteria: u64, index: u32) -> u64 {
        criteria | index as u64
    }
    fn criteria(self) -> u64 {
        self >> 32
    }
    fn index(self) -> u32 {
        self as u32
    }
}
impl Record for (u64, u32) {
    fn new(criteria: u64, index: u32) -> (u64, u32) {
        (criteria, index)
    }
    fn criteria(self) -> u64 {
        self.0
    }
    fn index(self) -> u32 {
        self.1
    }
}

/// Indexes of all matches, best first.
pub fn all(m: &Matches, pool: &Pool) -> Vec<u32> {
    match m.query.criteria().count() {
        0 | 1 => all_as::<u64>(m, pool),
        _ => all_as::<(u64, u32)>(m, pool),
    }
}

/// Lets tasks write to disjoint places of one slice.
struct Shared<T>(*mut T, usize);
// SAFETY: `write` and `slice` leave it to the caller that no place is used by
// two threads.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T: Copy> Shared<T> {
    fn new(s: &mut [T]) -> Shared<T> {
        Shared(s.as_mut_ptr(), s.len())
    }
    /// SAFETY: no other thread may use place `i`.
    unsafe fn write(&self, i: usize, value: T) {
        assert!(i < self.1);
        // SAFETY: in bounds, and exclusive by the caller's promise.
        unsafe { self.0.add(i).write(value) }
    }
    /// SAFETY: no other thread may use these places while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, r: std::ops::Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.1);
        // SAFETY: in bounds, and exclusive by the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r.start), r.len()) }
    }
}

/// Distributes the matches to one bucket per score, in parallel, then sorts
/// the buckets, also in parallel.
fn all_as<R: Record>(m: &Matches, pool: &Pool) -> Vec<u32> {
    let total: usize = m.parts.iter().map(|p| p.count as usize).sum();
    let tac = m.query.config.opts.tac;
    // Groups of chunks with about the same number of matches.
    let goal = (total / (pool.threads() * 4)).max(1024);
    let mut groups = vec![0..0];
    let mut size = 0;
    for (c, part) in m.parts.iter().enumerate() {
        if size >= goal {
            groups.push(c..c);
            size = 0;
        }
        groups.last_mut().unwrap().end = c + 1;
        size += part.count as usize;
    }
    let mut counts: Vec<Mutex<Histogram>> = groups.iter().map(|_| Mutex::default()).collect();
    pool.run(groups.len(), |_, g| {
        let mut counts = counts[g].lock().unwrap();
        m.parts[groups[g].clone()].iter().for_each(|p| counts.add(p));
    });
    // Turn the counts into the place where each group's matches with a score
    // start. Later groups come first with `tac`, and so does a group's last.
    let scores = counts.iter_mut().map(|c| c.get_mut().unwrap().0.len()).max().unwrap_or(0);
    let mut buckets = Vec::new();
    let mut at = 0;
    for score in (0..scores).rev() {
        let start = at;
        let mut place = |g: usize| {
            if let Some(n) = counts[g].get_mut().unwrap().0.get_mut(score) {
                at += *n as usize;
                *n = if tac { at as u32 } else { at as u32 - *n };
            }
        };
        if tac {
            (0..groups.len()).rev().for_each(&mut place);
        } else {
            (0..groups.len()).for_each(&mut place);
        }
        if at > start {
            buckets.push(start..at);
        }
    }
    let mut records = vec![R::default(); total];
    let shared = Shared::new(&mut records);
    let has_criteria = m.query.criteria().next().is_some();
    pool.run(groups.len(), |_, g| {
        let mut next = counts[g].lock().unwrap();
        let mut scratch = ItemScratch::default();
        for c in groups[g].clone() {
            let (chunk, part) = (&m.chunks[c], &m.parts[c]);
            let mut scores = part.scores.iter();
            for_each_bit(&part.bits, |i| {
                let place = &mut next.0[*scores.next().unwrap() as usize];
                let criteria = if has_criteria { m.query.tiebreak(chunk, i, &mut scratch) } else { 0 };
                *place -= tac as u32;
                // SAFETY: the counts give every match a place of its own.
                unsafe { shared.write(*place as usize, R::new(criteria, chunk.base() + i as u32)) };
                *place += !tac as u32;
            });
        }
    });
    let mut out = vec![0; total];
    let shared_out = Shared::new(&mut out);
    buckets.sort_by_key(|b| std::cmp::Reverse(b.len()));
    pool.run(buckets.len(), |_, b| {
        // SAFETY: buckets do not overlap, and each is a task of its own.
        let (records, out) =
            unsafe { (shared.slice(buckets[b].clone()), shared_out.slice(buckets[b].clone())) };
        if has_criteria {
            sort_by_criteria(records);
        }
        out.iter_mut().zip(records).for_each(|(o, r)| *o = r.index());
    });
    out
}

/// Sorts by criteria and leaves equal records in their order.
fn sort_by_criteria<R: Record>(records: &mut [R]) {
    if records.len() < 200 {
        return records.sort_by_key(|r| r.criteria());
    }
    let mut buffer = vec![R::default(); records.len()];
    let (mut from, mut to) = (&mut *records, &mut buffer[..]);
    let mut in_buffer = false;
    let differing = {
        let first = from[0].criteria();
        from.iter().fold(0, |d, r| d | (r.criteria() ^ first))
    };
    for shift in (0..64).step_by(8).filter(|s| differing >> s & 0xFF != 0) {
        let digit = |r: &R| (r.criteria() >> shift & 0xFF) as usize;
        let mut next = [0usize; 256];
        from.iter().for_each(|r| next[digit(r)] += 1);
        let mut at = 0;
        next.iter_mut().for_each(|n| at += std::mem::replace(n, at));
        for r in from.iter() {
            let n = &mut next[digit(r)];
            to[*n] = *r;
            *n += 1;
        }
        std::mem::swap(&mut from, &mut to);
        in_buffer = !in_buffer;
    }
    if in_buffer {
        records.copy_from_slice(&buffer);
    }
}
