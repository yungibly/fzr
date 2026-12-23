//! Orders matches: by score, then by the criteria of `--tiebreak`, then by
//! position. Only as many are sorted as somebody asks for.
use crate::algo::{Kind, Text};
use crate::chunk::{Part, View, fits_v2, is_ascii};
use crate::query::{ItemScratch, Query, Required};
use crate::{Criterion, chars};
use fzr_core::kernel::{BONUS_BOUNDARY, FIRST_CHAR_MULTIPLIER, SCORE_MATCH};
use fzr_core::{Cancel, Chunk, Pool};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// The matches of a query, chunk by chunk.
pub struct Matches<'a> {
    pub query: &'a Query,
    pub chunks: &'a [Arc<Chunk>],
    pub parts: &'a [Arc<Part>],
    /// What the searcher keeps about each chunk, if it is at hand.
    pub views: &'a [OnceLock<View>],
}

/// Sort keys, best first: the inverted score, the criteria and the position,
/// from high to low bits: 16, 48 and 32 bits.
pub type Key = u128;
const SCORE_SHIFT: u32 = 80;
const CRITERIA: Key = 0xFFFF_FFFF_FFFF << 32;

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

    /// What the length of an item alone says about its [`tiebreak`].
    ///
    /// [`tiebreak`]: Self::tiebreak
    fn least(&self) -> Least {
        // A match cannot start before the slash unless it can start with it.
        let slash = |n: &Required| matches!(n.text[0], b'/' | b'\\');
        let mut least = Least { ascii: 0, len: 0 };
        for criterion in self.criteria() {
            let value = match criterion {
                Criterion::Pathname => (self.all_required && !self.required.iter().any(slash)) as u64,
                Criterion::Chunk if self.all_required => {
                    self.required.iter().map(|n| n.text.len()).max().unwrap_or(0).min(u16::MAX as usize) as u64
                }
                _ => 0,
            };
            least.ascii = least.ascii << 16 | value;
            least.len = least.len << 16 | (criterion == Criterion::Length) as u64;
        }
        least
    }

    /// The values of all criteria after the score, 16 bits each, most
    /// significant first. Lower is better. `outside` tells that the match is
    /// known not to lie within the file name. `score` is the exact match score
    /// when known (not saturated).
    fn tiebreak(
        &self,
        chunk: &Chunk,
        i: usize,
        score: Option<u16>,
        outside: bool,
        s: &mut ItemScratch,
    ) -> u64 {
        let ascii = is_ascii(chunk, i);
        let trim_len = chunk.meta().trim_len[i];
        let text = chunk.text(i);
        let mut spans = None;
        self.criteria().fold(0, |key, criterion| {
            let value = match criterion {
                Criterion::Length => trim_len,
                Criterion::Pathname if outside => u16::MAX,
                Criterion::Pathname if ascii => {
                    if let Some(v) = self.fast_pathname(text, score) {
                        v
                    } else if self.floor(criterion, text, 0) == u16::MAX
                        || score.is_some_and(|sc| self.is_better_outside_ascii(text, sc, s))
                    {
                        u16::MAX
                    } else {
                        let spans = spans.get_or_insert_with(|| self.extent(text, s));
                        value(criterion, text, trim_len, spans)
                    }
                }
                _ => {
                    let spans = spans.get_or_insert_with(|| self.extent(text, s));
                    if ascii {
                        value(criterion, text, trim_len, spans)
                    } else {
                        chars::decode(text, &mut s.runes);
                        value(criterion, &s.runes[..], trim_len, spans)
                    }
                }
            };
            key << 16 | value as u64
        })
    }

    /// Fast exact `Criterion::Pathname` for single-term ASCII fuzzy-single or
    /// exact queries when scanning backwards (the `Path` scheme default),
    /// scanning only the file name after the last slash.
    fn fast_pathname(&self, text: &[u8], score: Option<u16>) -> Option<u16> {
        let algo = &self.config.algo;
        if algo.forward || algo.v1 || !self.config.opts.nth.is_empty() {
            return None;
        }
        let [set] = &self.pattern.sets[..] else { return None };
        let [term] = &set[..] else { return None };
        if term.inverse || term.alt.is_some() || !self.all_required {
            return None;
        }
        let req = self.required.first()?;
        let slash = memchr::memrchr2(b'/', b'\\', text);
        let from = slash.unwrap_or(0);
        let to_val = |begin: usize| -> u16 {
            match slash {
                None => (begin + 1).min(u16::MAX as usize) as u16,
                Some(sl) => (begin - sl).min(u16::MAX as usize) as u16,
            }
        };
        match term.kind {
            Kind::Fuzzy if req.text.len() == 1 && fits_v2(text.len(), 1) => {
                let target_score = score? as i64;
                let want = req.text[0];
                let cs = req.case_sensitive;
                let class_tbl = &algo.tables.class;
                let bonus_tbl = &algo.tables.bonus;
                let mut pos = text.len();
                while pos > from {
                    pos -= 1;
                    let b = text[pos];
                    let eq = if cs { b == want } else { b.to_ascii_lowercase() == want };
                    if !eq {
                        continue;
                    }
                    let prev =
                        if pos == 0 { algo.tables.initial } else { class_tbl[text[pos - 1] as usize] };
                    let bonus = bonus_tbl[prev as usize][class_tbl[b as usize] as usize];
                    if (SCORE_MATCH + bonus * FIRST_CHAR_MULTIPLIER) as i64 == target_score {
                        return Some(to_val(pos));
                    }
                }
                slash.map(|_| u16::MAX)
            }
            Kind::Exact => {
                let m = req.text.len();
                let n = text.len();
                if n < m {
                    return None;
                }
                let last_start = n - m;
                if last_start < from {
                    return slash.map(|_| u16::MAX);
                }
                let cs = req.case_sensitive;
                let needle = &req.text;
                let class_tbl = &algo.tables.class;
                let bonus_tbl = &algo.tables.bonus;
                let mut any = false;
                let mut at = last_start + 1;
                while at > from {
                    at -= 1;
                    let matched = if cs {
                        &text[at..at + m] == needle
                    } else {
                        text[at..at + m]
                            .iter()
                            .zip(needle)
                            .all(|(&b, &c)| b.to_ascii_lowercase() == c)
                    };
                    if !matched {
                        continue;
                    }
                    any = true;
                    let bonus = if at == 0 {
                        algo.white
                    } else {
                        bonus_tbl[class_tbl[text[at - 1] as usize] as usize]
                            [class_tbl[text[at] as usize] as usize]
                    };
                    if bonus >= BONUS_BOUNDARY {
                        return Some(to_val(at));
                    }
                }
                if !any { slash.map(|_| u16::MAX) } else { None }
            }
            _ => None,
        }
    }

    /// Whether the match has a higher score than one within the file name can
    /// have, so does not lie there. Only knows about single fuzzy terms.
    fn is_better_outside_ascii(&self, text: &[u8], score: u16, s: &mut ItemScratch) -> bool {
        let algo = &self.config.algo;
        if !self.is_direct() || algo.v1 {
            return false;
        }
        let Some(needle) = self.pattern.sets[0][0].needles().next() else { return false };
        fits_v2(text.len(), needle.text.len())
            && memchr::memrchr2(b'/', b'\\', text).is_some_and(|slash| {
                let inside = algo.limit_from(text, slash, &needle, &mut s.algo);
                inside.is_none_or(|most| most < score as i64)
            })
    }

    /// A lower bound for what [`tiebreak`](Self::tiebreak) returns, found
    /// without aligning the terms.
    fn tiebreak_floor(&self, chunk: &Chunk, i: usize, outside: bool) -> u64 {
        // fzf counts columns differently in longer items, see `extent`.
        let ascii = is_ascii(chunk, i) && chunk.text(i).len() <= u16::MAX as usize;
        let trim_len = chunk.meta().trim_len[i];
        self.criteria().fold(0, |key, criterion| {
            let value = match criterion {
                Criterion::Length => trim_len,
                Criterion::Pathname if outside => u16::MAX,
                _ if !ascii => 0,
                _ => self.floor(criterion, chunk.text(i), trim_len),
            };
            key << 16 | value as u64
        })
    }

    /// A lower bound for the value of a criterion that depends on the match,
    /// for ASCII text. For pathnames, `u16::MAX` is always exact.
    fn floor(&self, criterion: Criterion, text: &[u8], trim_len: u16) -> u16 {
        let saturate = |v: usize| v.min(u16::MAX as usize) as u16;
        let guess = |v: Option<usize>| if self.all_required { saturate(v.unwrap_or(0)) } else { 0 };
        let needles = self.required.iter();
        match criterion {
            Criterion::Pathname => {
                // The value is highest if a match starts before the last slash.
                let slash = memchr::memrchr2(b'/', b'\\', text);
                let name = &text[slash.unwrap_or(0)..];
                let mut first = usize::MAX;
                for needle in needles {
                    match needle.within(name) {
                        None if slash.is_some() => return u16::MAX,
                        found => first = first.min(found.map_or(0, |f| f.0)),
                    }
                }
                guess(Some(first.saturating_add(slash.is_none() as usize))).min(u16::MAX - 1)
            }
            Criterion::Chunk => guess(needles.map(|n| n.text.len()).max()),
            Criterion::Begin => {
                let indent = text.iter().take_while(|&&b| chars::is_ascii_space(b)).count();
                let end = needles.map(|n| n.within(text).map_or(0, |found| found.1)).min();
                guess(end.map(|end| end.saturating_sub(indent)))
            }
            Criterion::End if self.all_required => {
                let end = needles.map(|n| n.last_within(text)).max().unwrap_or(text.len());
                end_value(end, trim_len)
            }
            _ => 0,
        }
    }

    /// First beginning, first end and last end of the terms' matches.
    fn extent(&self, text: &[u8], s: &mut ItemScratch) -> Option<Extent> {
        self.find(text, None, s);
        let valid = || s.spans.iter().filter(|(begin, end)| begin < end);
        // fzf loses track beyond this column, except for the simplest queries.
        let limit = if self.is_direct() { usize::MAX } else { u16::MAX as usize };
        Some(Extent {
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

impl Required {
    #[inline(always)]
    fn fold(&self, b: u8) -> u8 {
        if self.case_sensitive { b } else { b.to_ascii_lowercase() }
    }
    /// Where the needle's first character occurs first, and where the shortest
    /// beginning of `text` that contains all characters in order ends. The
    /// same for the whole needle if it is not fuzzy.
    fn within(&self, text: &[u8]) -> Option<(usize, usize)> {
        if !self.fuzzy {
            let is = |w: &[u8]| w.iter().zip(&self.text).all(|(&b, &c)| self.fold(b) == c);
            let at = text.windows(self.text.len()).position(is)?;
            return Some((at, at + self.text.len()));
        }
        let mut bytes = text.iter().enumerate();
        let mut find = |c: u8| bytes.find(|(_, b)| self.fold(**b) == c).map(|(i, _)| i);
        let first = find(self.text[0])?;
        let last = self.text[1..].iter().try_fold(first, |_, &c| find(c))?;
        Some((first, last + 1))
    }
    /// The end of the last occurrence of the needle's last character.
    fn last_within(&self, text: &[u8]) -> usize {
        let last = self.text[self.text.len() - 1];
        text.iter().rposition(|&b| self.fold(b) == last).map_or(0, |i| i + 1)
    }
}

fn end_value(end: usize, trim_len: u16) -> u16 {
    let most = u16::MAX as i64;
    (most - most * end as i64 / (trim_len as i64 + 1)).clamp(0, most) as u16
}

fn value<T: Text>(criterion: Criterion, text: T, trim_len: u16, extent: &Option<Extent>) -> u16 {
    let saturate = |v: usize| v.min(u16::MAX as usize) as u16;
    let Some(Extent { begin, first_end, end }) = *extent else { return u16::MAX };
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
        Criterion::End => end_value(end - indent(), trim_len),
        Criterion::Length | Criterion::Index => unreachable!("not about the match"),
    }
}

struct Extent {
    begin: usize,
    first_end: usize,
    end: usize,
}

/// Lower bounds for the criteria of any item: those of ASCII items, plus the
/// item's length wherever `len` has a one.
struct Least {
    ascii: u64,
    len: u64,
}

impl Least {
    fn of(&self, chunk: &Chunk, i: usize) -> u64 {
        // As in `tiebreak_floor`. Saturated lengths are those of longer items.
        let trim_len = chunk.meta().trim_len[i];
        let known =
            self.ascii != 0 && is_ascii(chunk, i) && chunk.items()[i].len <= u16::MAX as u32;
        self.len * trim_len as u64 + if known { self.ascii } else { 0 }
    }
}

/// Keeps the `limit` lowest keys it is given.
struct Best {
    keys: Vec<Key>,
    limit: usize,
    /// How many more there may be before the highest are dropped.
    spare: usize,
    /// Keys from here on are not among the lowest.
    bound: Key,
    /// Matches whose keys are not known yet.
    open: Vec<Open>,
    scratch: ItemScratch,
}

struct Open {
    /// The key is not lower than this.
    floor: Key,
    chunk: u32,
    item: u32,
    /// As in [`Query::tiebreak`].
    outside: bool,
}

impl Best {
    fn new(limit: usize, spare: usize) -> Best {
        let (keys, open, scratch) = Default::default();
        Best { keys, limit, spare, bound: Key::MAX, open, scratch }
    }
    #[inline]
    fn push(&mut self, key: Key) {
        if key < self.bound {
            self.keys.push(key);
            if self.keys.len() >= self.limit + self.spare {
                self.trim();
            }
        }
    }
    fn trim(&mut self) {
        if self.keys.len() >= self.limit {
            self.keys.select_nth_unstable(self.limit - 1);
            self.keys.truncate(self.limit);
            self.bound = self.bound.min(self.keys[self.limit - 1]);
        }
    }
    /// Computes the keys of the open matches, the most promising ones first,
    /// so that most of them turn out to be out of the question.
    fn settle(&mut self, m: &Matches, cancel: &Cancel) {
        let mut open = std::mem::take(&mut self.open);
        open.sort_unstable_by_key(|o| o.floor);
        for o in open.drain(..) {
            if o.floor >= self.bound || cancel.is_cancelled() {
                break;
            }
            let (chunk, item) = (&m.chunks[o.chunk as usize], o.item as usize);
            let score = u16::MAX - (o.floor >> SCORE_SHIFT) as u16;
            let exact_score = (!m.parts[o.chunk as usize].inexact).then_some(score);
            let criteria = m.query.tiebreak(chunk, item, exact_score, o.outside, &mut self.scratch);
            self.push(o.floor & !CRITERIA | (criteria as Key) << 32);
        }
        self.open = open;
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
        // Most scores are the same few. Counting them in turns avoids that each
        // count has to wait for the one before it.
        let (fours, rest) = part.scores.as_chunks::<4>();
        if part.best < 256 && fours.len() > 256 {
            let mut turns = [[0u32; 256]; 4];
            for four in fours {
                turns.iter_mut().zip(four).for_each(|(t, &s)| t[(s & 0xFF) as usize] += 1);
            }
            for t in &turns {
                self.0.iter_mut().zip(t).for_each(|(a, b)| *a += b);
            }
        } else {
            fours.iter().flatten().for_each(|&s| self.0[s as usize] += 1);
        }
        rest.iter().for_each(|&s| self.0[s as usize] += 1);
    }
    /// Undoes `add`.
    pub fn remove(&mut self, part: &Part) {
        part.scores.iter().for_each(|&s| self.0[s as usize] -= 1);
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

/// The keys of the best `limit` matches, sorted, or `None` if cancelled. `head`
/// has those of the parts for which `done` is true. `scores` covers all parts.
pub fn best(
    m: &Matches,
    head: &[Key],
    done: &(dyn Fn(usize) -> bool + Sync),
    scores: &Histogram,
    limit: usize,
    pool: &Pool,
    cancel: &Cancel,
) -> Option<Vec<Key>> {
    let cutoff = scores.cutoff(limit);
    let todo: Vec<usize> =
        (0..m.parts.len()).filter(|&c| m.parts[c].count > 0 && m.parts[c].best >= cutoff && !done(c)).collect();
    let tac = m.query.config.opts.tac;
    // Whether it takes more than a look at the item to rank it.
    let aligns = m.query.criteria().any(|c| c != Criterion::Length);
    let by_name = m.query.sig != 0 && m.query.criteria().any(|c| c == Criterion::Pathname);
    let least = m.query.least();
    let spare = if aligns { 32 } else { limit };
    let workers: Vec<Mutex<Best>> =
        (0..pool.threads()).map(|_| Mutex::new(Best::new(limit, spare))).collect();
    // Upper 64 bits `(inv_score, criteria)` of the lowest bound found so far.
    let init_hi = if head.len() >= limit { (head[limit - 1] >> 32) as u64 } else { u64::MAX };
    let bound_hi = AtomicU64::new(init_hi);
    const GROUP: usize = 4;
    pool.run(todo.len().div_ceil(GROUP), |w, g| {
        let best = &mut *workers[w].lock().unwrap();
        for &c in &todo[g * GROUP..todo.len().min((g + 1) * GROUP)] {
            if cancel.is_cancelled() {
                return;
            }
            let ghi = bound_hi.load(Ordering::Relaxed);
            if ghi < u64::MAX {
                best.bound = best.bound.min(((ghi as Key) + 1) << 32);
            }
            let bound_score = u16::MAX - (best.bound >> SCORE_SHIFT) as u16;
            let min_score = cutoff.max(bound_score);
            if m.parts[c].best < min_score {
                continue;
            }
            let chunk = &m.chunks[c];
            let view = m.views.get(c).filter(|_| by_name).and_then(|v| v.get());
            let names = view.map(|v| v.names());
            m.parts[c].for_each_at_least(min_score, |item, score| {
                if score_key(score) >= best.bound {
                    return;
                }
                let index = chunk.base() + item as u32;
                let tie = if tac { !index } else { index } as Key;
                let key = |criteria: u64| score_key(score) | (criteria as Key) << 32 | tie;
                let floor = key(least.of(chunk, item));
                if !aligns {
                    return best.push(floor);
                }
                if floor >= best.bound {
                    return;
                }
                let outside = names.is_some_and(|n| n.lacks(m.query.sig, chunk, item));
                let floor = key(m.query.tiebreak_floor(chunk, item, outside));
                if floor < best.bound {
                    best.open.push(Open { floor, chunk: c as u32, item: item as u32, outside });
                }
            });
            best.settle(m, cancel);
            if best.bound < Key::MAX {
                bound_hi.fetch_min((best.bound >> 32) as u64, Ordering::Relaxed);
            }
        }
        best.trim();
        if best.bound < Key::MAX {
            bound_hi.fetch_min((best.bound >> 32) as u64, Ordering::Relaxed);
        }
    });
    if cancel.is_cancelled() {
        return None;
    }
    let mut all = head.to_vec();
    for w in workers {
        all.append(&mut w.into_inner().unwrap().keys);
    }
    all.sort_unstable();
    all.truncate(limit);
    Some(all)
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
        criteria << 32 | index as u64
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
    fn from_spare(v: &mut Vec<T>, len: usize) -> Shared<T> {
        assert!(v.capacity() >= len);
        Shared(v.as_mut_ptr(), len)
    }
    /// SAFETY: no other thread may use place `i`.
    unsafe fn write(&self, i: usize, value: T) {
        debug_assert!(i < self.1);
        // SAFETY: in bounds, and exclusive by the caller's promise.
        unsafe { self.0.add(i).write(value) }
    }
    /// SAFETY: no other thread may use these places while the slice lives, and
    /// all elements in `r` must be initialized.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, r: std::ops::Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.1);
        // SAFETY: in bounds, initialized, and exclusive by the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r.start), r.len()) }
    }
    /// SAFETY: no other thread may use these places while the slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn spare_slice(&self, r: std::ops::Range<usize>) -> &mut [std::mem::MaybeUninit<T>] {
        assert!(r.start <= r.end && r.end <= self.1);
        // SAFETY: in bounds, and exclusive by the caller's promise.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(r.start).cast(), r.len()) }
    }
}

/// Distributes the matches to one bucket per score, in parallel, then sorts
/// the buckets, also in parallel.
fn all_as<R: Record>(m: &Matches, pool: &Pool) -> Vec<u32> {
    let total: usize = m.parts.iter().map(|p| p.count as usize).sum();
    if total == 0 {
        return Vec::new();
    }
    let tac = m.query.config.opts.tac;
    // Groups of chunks with about the same number of matches.
    let goal = (total / (pool.threads() * 4)).max(1024);
    #[allow(clippy::single_range_in_vec_init)]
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
    let mut records = Vec::<R>::with_capacity(total);
    let shared = Shared::from_spare(&mut records, total);
    let criteria_list: Vec<Criterion> = m.query.criteria().collect();
    let has_criteria = !criteria_list.is_empty();
    let only_length = criteria_list.as_slice() == [Criterion::Length];
    let by_name = m.query.sig != 0 && criteria_list.contains(&Criterion::Pathname);
    pool.run(groups.len(), |_, g| {
        let mut next = counts[g].lock().unwrap();
        let mut scratch = ItemScratch::default();
        for c in groups[g].clone() {
            let chunk = &m.chunks[c];
            let base = chunk.base();
            if !has_criteria {
                m.parts[c].for_each(|i, score| {
                    let place = &mut next.0[score as usize];
                    *place -= tac as u32;
                    // SAFETY: the counts give every match a place of its own.
                    unsafe { shared.write(*place as usize, R::new(0, base + i as u32)) };
                    *place += !tac as u32;
                });
            } else if only_length {
                let trim_len = &chunk.meta().trim_len;
                m.parts[c].for_each(|i, score| {
                    let place = &mut next.0[score as usize];
                    let criteria = trim_len[i] as u64;
                    *place -= tac as u32;
                    // SAFETY: the counts give every match a place of its own.
                    unsafe { shared.write(*place as usize, R::new(criteria, base + i as u32)) };
                    *place += !tac as u32;
                });
            } else {
                let inexact = m.parts[c].inexact;
                let names =
                    m.views.get(c).filter(|_| by_name).and_then(|v| v.get()).map(|v| v.names());
                m.parts[c].for_each(|i, score| {
                    let place = &mut next.0[score as usize];
                    let outside = names.is_some_and(|n| n.lacks(m.query.sig, chunk, i));
                    let exact = (!inexact).then_some(score);
                    let criteria = m.query.tiebreak(chunk, i, exact, outside, &mut scratch);
                    *place -= tac as u32;
                    // SAFETY: the counts give every match a place of its own.
                    unsafe { shared.write(*place as usize, R::new(criteria, base + i as u32)) };
                    *place += !tac as u32;
                });
            }
        }
    });
    // SAFETY: every slot in `0..total` was written exactly once above.
    unsafe { records.set_len(total) };

    let mut out = Vec::<u32>::with_capacity(total);
    let shared_out = Shared::from_spare(&mut out, total);
    buckets.sort_by_key(|b| std::cmp::Reverse(b.len()));
    let buffers: Vec<Mutex<Vec<R>>> = (0..pool.threads()).map(|_| Mutex::default()).collect();
    pool.run(buckets.len(), |w, b| {
        // SAFETY: buckets do not overlap, and each is a task of its own.
        let (records, out) = unsafe {
            (shared.slice(buckets[b].clone()), shared_out.spare_slice(buckets[b].clone()))
        };
        if has_criteria {
            let mut buf = buffers[w].lock().unwrap();
            sort_into_out(records, out, &mut buf);
        } else {
            for (o, r) in out.iter_mut().zip(records.iter()) {
                o.write(r.index());
            }
        }
    });
    // SAFETY: every bucket partition of `0..total` wrote every slot in `out`.
    unsafe { out.set_len(total) };
    out
}

/// Sorts `records` stably by criteria and writes the resulting item indexes
/// directly into `out`, avoiding temporary copy-back.
fn sort_into_out<R: Record>(
    records: &mut [R],
    out: &mut [std::mem::MaybeUninit<u32>],
    buf: &mut Vec<R>,
) {
    let n = records.len();
    if n < 200 {
        records.sort_by_key(|r| r.criteria());
        for (o, r) in out.iter_mut().zip(records.iter()) {
            o.write(r.index());
        }
        return;
    }
    let first = records[0].criteria();
    let differing = records.iter().fold(0u64, |d, r| d | (r.criteria() ^ first));
    let mut shifts = [0u32; 8];
    let mut passes = 0usize;
    for shift in (0..64).step_by(8) {
        if (differing >> shift) & 0xFF != 0 {
            shifts[passes] = shift;
            passes += 1;
        }
    }
    if passes == 0 {
        for (o, r) in out.iter_mut().zip(records.iter()) {
            o.write(r.index());
        }
        return;
    }
    if passes == 1 {
        let shift = shifts[0];
        let mut next = [0usize; 256];
        for r in records.iter() {
            next[(r.criteria() >> shift & 0xFF) as usize] += 1;
        }
        let mut at = 0;
        for c in &mut next {
            at += std::mem::replace(c, at);
        }
        for r in records.iter() {
            let slot = &mut next[(r.criteria() >> shift & 0xFF) as usize];
            out[*slot].write(r.index());
            *slot += 1;
        }
        return;
    }
    if buf.len() < n {
        buf.resize(n, R::default());
    }
    let (mut from, mut to) = (&mut *records, &mut buf[..n]);
    for &shift in &shifts[..passes - 1] {
        let mut next = [0usize; 256];
        for r in from.iter() {
            next[(r.criteria() >> shift & 0xFF) as usize] += 1;
        }
        let mut at = 0;
        for c in &mut next {
            at += std::mem::replace(c, at);
        }
        for r in from.iter() {
            let slot = &mut next[(r.criteria() >> shift & 0xFF) as usize];
            to[*slot] = *r;
            *slot += 1;
        }
        std::mem::swap(&mut from, &mut to);
    }
    let shift = shifts[passes - 1];
    let mut next = [0usize; 256];
    for r in from.iter() {
        next[(r.criteria() >> shift & 0xFF) as usize] += 1;
    }
    let mut at = 0;
    for c in &mut next {
        at += std::mem::replace(c, at);
    }
    for r in from.iter() {
        let slot = &mut next[(r.criteria() >> shift & 0xFF) as usize];
        out[*slot].write(r.index());
        *slot += 1;
    }
}
