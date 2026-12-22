//! A parsed query together with the options that decide what it means, ready
//! to be run on single items or whole chunks.
use crate::algo::{Algo, Kind, Scratch, Text};
use crate::ascii::AsciiTerm;
use crate::fields::Delimiter;
use crate::kernel::Kernel;
use crate::pattern::{Pattern, Term};
use crate::{Criterion, Options, chars};
use fzr_core::kernel::*;
use std::sync::Arc;

/// Options in the form the search needs them.
pub struct Config {
    pub opts: Options,
    pub algo: Algo,
    /// Whether ranking depends on where exactly a fuzzy match starts.
    pub exact_start: bool,
}

impl Config {
    pub fn new(mut opts: Options) -> Config {
        // `..` is only different from no fields at all when several terms can
        // match in different places.
        if (!opts.extended || opts.nth.len() == 1) && opts.nth.iter().any(|r| r.is_full()) {
            opts.nth.clear();
        }
        let (mut forward, mut exact_start) = (true, false);
        for c in opts.tiebreak.iter().rev() {
            match c {
                Criterion::Chunk => exact_start = true,
                Criterion::End => forward = false,
                Criterion::Begin => forward = true,
                Criterion::Pathname => (exact_start, forward) = (true, false),
                Criterion::Length | Criterion::Index => {}
            }
        }
        let algo = Algo::new(opts.scheme, forward, opts.algo_v1);
        Config { opts, algo, exact_start }
    }
}

/// How to run a term on the ASCII items of a chunk.
pub enum Fast {
    /// The needle has characters outside ASCII.
    Never,
    Kernel(Kernel),
    Scan(AsciiTerm),
    /// One by one, after a look at the signature.
    Single(u64),
}

pub struct FastTerm {
    pub term: Term,
    pub fast: Fast,
}

pub struct Query {
    pub config: Arc<Config>,
    pub pattern: Pattern,
    /// The sets of `pattern` with their terms prepared.
    pub sets: Vec<Vec<FastTerm>>,
}

impl Query {
    pub fn new(config: &Arc<Config>, query: &str) -> Query {
        let pattern = Pattern::parse(&config.opts, query);
        let prepare = |term: &Term| FastTerm { fast: Fast::new(&config.algo, term), term: term.clone() };
        let sets = pattern.sets.iter().map(|set| set.iter().map(prepare).collect()).collect();
        Query { config: config.clone(), pattern, sets }
    }

    /// Whether results are ranked, rather than left in their original order.
    pub fn is_ranked(&self) -> bool {
        self.config.opts.sort && self.pattern.is_sortable()
    }

    /// Matches a single item. Appends the extent of each set's match to
    /// `spans`, and the matched characters to `pos`, all counted in characters.
    pub fn find(
        &self,
        text: &[u8],
        spans: &mut Vec<(usize, usize)>,
        pos: Option<&mut Vec<u32>>,
        s: &mut ItemScratch,
    ) -> Option<i64> {
        let Config { opts, algo, exact_start } = &*self.config;
        let ItemScratch { runes, fields, algo: scratch } = s;
        if opts.nth.is_empty() {
            return if text.is_ascii() {
                self.pattern.find(algo, &[(text, 0)], *exact_start, spans, pos, scratch)
            } else {
                chars::decode(text, runes);
                self.pattern.find(algo, &[(&runes[..], 0)], *exact_start, spans, pos, scratch)
            };
        }
        let text = chars::to_valid(text);
        opts.delimiter.split(text.as_bytes(), fields);
        let selected = select(text.as_bytes(), fields, opts);
        if text.is_ascii() {
            let parts: Vec<_> = selected.map(|r| (&text.as_bytes()[r.clone()], r.start)).collect();
            return self.pattern.find(algo, &parts, *exact_start, spans, pos, scratch);
        }
        let parts: Vec<(Vec<u32>, usize)> = selected
            .map(|r| (text[r.clone()].chars().map(u32::from).collect(), text[..r.start].chars().count()))
            .collect();
        let parts: Vec<_> = parts.iter().map(|(t, at)| (&t[..], *at)).collect();
        self.pattern.find(algo, &parts, *exact_start, spans, pos, scratch)
    }

    /// The matched bytes of `text`, sorted and disjoint. Characters that are
    /// drawn as one are highlighted as one.
    pub fn positions(&self, text: &[u8]) -> Vec<(u32, u32)> {
        let mut pos = Vec::new();
        self.find(text, &mut Vec::new(), Some(&mut pos), &mut ItemScratch::default());
        pos.sort_unstable();
        let mut out: Vec<(u32, u32)> = Vec::new();
        let mut push = |from: usize, to: usize| match out.last_mut() {
            Some(last) if last.1 as usize >= from => last.1 = last.1.max(to as u32),
            _ => out.push((from as u32, to as u32)),
        };
        if text.is_ascii() {
            pos.iter().for_each(|&p| push(p as usize, p as usize + 1));
            return out;
        }
        let mut runes = Vec::new();
        chars::decode(text, &mut runes);
        let mut starts = Vec::with_capacity(runes.len() + 1);
        let mut at = 0;
        while at < text.len() {
            starts.push(at);
            at += chars::decode_one(&text[at..]).1;
        }
        starts.push(at);
        for p in pos {
            let p = p as usize;
            push(starts[p], starts[p + chars::cluster_len(&runes[p..])]);
        }
        out
    }
}

/// The parts of a line that `--nth` selects, given its fields.
pub fn select<'a>(
    text: &'a [u8],
    fields: &'a [std::ops::Range<usize>],
    opts: &'a Options,
) -> impl Iterator<Item = std::ops::Range<usize>> + 'a {
    opts.nth.iter().enumerate().map(move |(i, range)| {
        let picked = &fields[range.resolve(fields.len())];
        let Some((first, last)) = picked.first().zip(picked.last()) else { return 0..0 };
        let mut part = first.start..last.end;
        // Without the delimiter at its end, so that suffix terms can match.
        if i + 1 == opts.nth.len() && opts.delimiter != Delimiter::Awk {
            part.end = part.start + opts.delimiter.strip(&text[part.clone()]).len();
        }
        part
    })
}

/// Buffers for matching items one at a time.
#[derive(Default)]
pub struct ItemScratch {
    pub runes: Vec<u32>,
    fields: Vec<std::ops::Range<usize>>,
    pub algo: Scratch,
}

impl Fast {
    fn new(algo: &Algo, term: &Term) -> Fast {
        if term.text.iter().any(|&c| c >= 128) {
            return Fast::Never;
        }
        let bytes: Vec<u8> = term.text.iter().map(|&c| c as u8).collect();
        let scan = AsciiTerm::new(term.kind, &bytes, term.case_sensitive);
        match term.kind {
            Kind::Fuzzy if algo.v1 => Fast::Single(scan.sig),
            // Searching backwards, a later occurrence can win over one that is
            // good enough to stop at when searching forwards.
            Kind::Fuzzy if !algo.forward && bytes.len() == 1 => Fast::Scan(scan),
            Kind::Fuzzy => Fast::Kernel(Kernel::new(&FuzzyPattern {
                bytes,
                case_sensitive: term.case_sensitive,
                tables: algo.tables.clone(),
            })),
            _ => Fast::Scan(scan),
        }
    }
}

/// Length without surrounding whitespace, in characters.
pub fn trimmed_len<T: Text>(text: T) -> usize {
    let space = |i: &usize| chars::is_space(text.at(*i));
    match (0..text.len()).find(|i| !space(i)) {
        None => 0,
        Some(first) => (0..text.len()).rfind(|i| !space(i)).unwrap() + 1 - first,
    }
}
