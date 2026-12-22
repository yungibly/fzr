//! A parsed query together with the options that decide what it means, ready
//! to be run on single items or whole chunks.
use crate::algo::{Algo, Kind, Needle, Scratch};
use crate::ascii::AsciiTerm;
use crate::chunk::cost;
use crate::fields::Delimiter;
use crate::kernel::Kernel;
use crate::pattern::{Pattern, Term, TermSet};
use crate::{Criterion, Options, chars};
use fzr_core::chunk::signature_bit;
use fzr_core::kernel::*;
use memchr::memmem::Finder;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    /// Not at all: the needle has characters outside ASCII.
    Never,
    Kernel(Kernel),
    Scan(AsciiTerm),
    /// With the kernel, then once more where it may have stopped too early.
    /// For a single character searched for backwards.
    Twice(Kernel, AsciiTerm),
    /// One by one.
    Single,
}

pub struct FastTerm {
    pub term: Term,
    pub fast: Fast,
    /// For items that are not ASCII, one for each of the term's needles.
    pub sieves: Vec<Sieve>,
}

/// Rules out most items for a needle without decoding them.
pub struct Sieve {
    /// The needle's ASCII characters, as in `Meta::sig`.
    sig: u64,
    /// Its characters outside ASCII that nothing but themselves can match.
    chars: Vec<Finder<'static>>,
}

impl Sieve {
    fn new(needle: &Needle) -> Sieve {
        let mut sieve = Sieve { sig: 0, chars: Vec::new() };
        for &c in needle.text {
            if c < 128 {
                sieve.sig |= signature_bit(c as u8);
            } else if let Some(c) = char::from_u32(c)
                && c != char::REPLACEMENT_CHARACTER
                && (needle.case_sensitive || chars::is_only_lowercase_of_itself(c as u32))
            {
                sieve.chars.push(Finder::new(c.encode_utf8(&mut [0; 4])).into_owned());
            }
        }
        sieve
    }

    /// Whether `text` may match. `sig` is its signature, and `folds` tells if
    /// it has characters that can match ASCII ones.
    pub fn passes(&self, text: &[u8], sig: u64, folds: bool) -> bool {
        if self.sig & !sig != 0 && !folds {
            return false;
        }
        let mut rest = text;
        self.chars.iter().all(|c| match c.find(rest) {
            Some(at) => {
                rest = &rest[at + c.needle().len()..];
                true
            }
            None => false,
        })
    }
}

/// Terms joined by `|`.
pub struct FastSet {
    pub terms: Vec<FastTerm>,
    cost: f32,
    /// How many items have been tested, and how many of them matched.
    tested: AtomicUsize,
    matched: AtomicUsize,
}

impl FastSet {
    fn new(algo: &Algo, set: &TermSet) -> FastSet {
        let prepare = |term: &Term| FastTerm {
            fast: Fast::new(algo, term),
            sieves: term.needles().map(|n| Sieve::new(&n)).collect(),
            term: term.clone(),
        };
        let terms: Vec<_> = set.iter().map(prepare).collect();
        let (tested, matched) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let cost = terms.iter().map(|t| cost(t.term.kind, &t.fast)).sum();
        FastSet { terms, cost, tested, matched }
    }

    /// The kernel, if all there is is one fuzzy term.
    pub fn alone(&self) -> Option<&Kernel> {
        match &self.terms[..] {
            [FastTerm { term, fast: Fast::Kernel(k), .. }] if !term.inverse => Some(k),
            _ => None,
        }
    }

    /// The only term, if an item has to match it.
    fn required(&self) -> Option<&Term> {
        match &self.terms[..] {
            [t] if !t.term.inverse => Some(&t.term),
            _ => None,
        }
    }

    pub fn note(&self, tested: usize, matched: usize) {
        self.tested.fetch_add(tested, Ordering::Relaxed);
        self.matched.fetch_add(matched, Ordering::Relaxed);
    }

    /// Sets with a low value should be tested first: they take little time for
    /// each item that they rule out.
    pub fn urgency(&self) -> f32 {
        let tested = self.tested.load(Ordering::Relaxed) as f32;
        let matched = self.matched.load(Ordering::Relaxed) as f32;
        // Until there is experience, trust in long needles.
        let len = self.terms.iter().map(|t| t.term.text.len()).min().unwrap_or(0) as f32;
        let guess = if self.required().is_some() { 1.0 / (1.0 + len) } else { 0.7 };
        self.cost / (1.01 - (matched + 100.0 * guess) / (tested + 100.0)).max(0.01)
    }
}

/// An ASCII needle that is in every match.
pub struct Required {
    pub text: Vec<u8>,
    pub case_sensitive: bool,
}

pub struct Query {
    pub config: Arc<Config>,
    pub pattern: Pattern,
    /// The sets of `pattern`, prepared.
    pub sets: Vec<FastSet>,
    /// Characters that every ASCII match contains, as in `Meta::sig`.
    pub sig: u64,
    pub required: Vec<Required>,
    /// Whether `required` has a needle for each set that has a say in where the
    /// match begins and ends.
    pub all_required: bool,
}

impl Query {
    pub fn new(config: &Arc<Config>, query: &str) -> Query {
        let pattern = Pattern::parse(&config.opts, query);
        let sets: Vec<_> = pattern.sets.iter().map(|s| FastSet::new(&config.algo, s)).collect();
        let ascii = |t: &Term| {
            let byte = |&c: &u32| u8::try_from(c).ok().filter(u8::is_ascii);
            let text = t.text.iter().map(byte).collect::<Option<_>>()?;
            Some(Required { text, case_sensitive: t.case_sensitive })
        };
        let required: Vec<_> = sets.iter().filter_map(|s| ascii(s.required()?)).collect();
        let placed = sets.iter().filter(|s| s.terms.iter().any(|t| !t.term.inverse)).count();
        Query {
            config: config.clone(),
            sig: required.iter().flat_map(|r| &r.text).fold(0, |s, &b| s | signature_bit(b)),
            all_required: required.len() == placed,
            required,
            pattern,
            sets,
        }
    }

    /// Whether results are ranked, rather than left in their original order.
    pub fn is_ranked(&self) -> bool {
        self.config.opts.sort && self.pattern.is_sortable()
    }

    /// Matches a single item. Leaves the extent of each set's match in
    /// `s.spans` and appends the matched characters to `pos`, all counted in
    /// characters.
    pub fn find(&self, text: &[u8], pos: Option<&mut Vec<u32>>, s: &mut ItemScratch) -> Option<i64> {
        let Config { opts, algo, exact_start } = &*self.config;
        let ItemScratch { runes, fields, spans, algo: scratch } = s;
        spans.clear();
        if opts.nth.is_empty() {
            return if text.is_ascii() {
                self.pattern.find(algo, &[(text, 0)], *exact_start, spans, pos, scratch)
            } else {
                chars::decode(text, runes);
                self.pattern.find(algo, &[(&runes[..], 0)], *exact_start, spans, pos, scratch)
            };
        }
        opts.delimiter.split(text, fields);
        let selected = select(text, fields, opts);
        if text.is_ascii() {
            let parts: Vec<_> = selected.map(|r| (&text[r.clone()], r.start)).collect();
            return self.pattern.find(algo, &parts, *exact_start, spans, pos, scratch);
        }
        let parts: Vec<(Vec<u32>, usize)> = selected
            .map(|r| {
                let mut part = Vec::new();
                chars::decode(&text[..r.start], &mut part);
                let start = part.len();
                chars::decode(&text[r], &mut part);
                (part, start)
            })
            .collect();
        let parts: Vec<_> = parts.iter().map(|(t, at)| (&t[..], *at)).collect();
        self.pattern.find(algo, &parts, *exact_start, spans, pos, scratch)
    }

    /// The matched bytes of `text`, sorted and disjoint. Characters that are
    /// drawn as one are highlighted as one, except that fzf does not do so for
    /// a query that is a single exact string.
    pub fn positions(&self, text: &[u8]) -> Vec<(u32, u32)> {
        let mut pos = Vec::new();
        self.find(text, Some(&mut pos), &mut ItemScratch::default());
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
        let clusters = self.config.opts.extended || !self.config.opts.exact;
        for p in pos {
            let p = p as usize;
            let n = if clusters { chars::cluster_len(&runes[p..]) } else { 1 };
            push(starts[p], starts[p + n]);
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
    pub spans: Vec<(usize, usize)>,
    pub algo: Scratch,
}

impl Fast {
    fn new(algo: &Algo, term: &Term) -> Fast {
        if term.text.iter().any(|&c| c >= 128) {
            return Fast::Never;
        }
        let bytes: Vec<u8> = term.text.iter().map(|&c| c as u8).collect();
        let scan = AsciiTerm::new(term.kind, &bytes, term.case_sensitive);
        let kernel = |bytes| {
            Kernel::new(&FuzzyPattern {
                bytes,
                case_sensitive: term.case_sensitive,
                tables: algo.tables.clone(),
            })
        };
        match term.kind {
            Kind::Fuzzy if algo.v1 => Fast::Single,
            // Searching backwards, a later occurrence can win over one that is
            // good enough to stop at when searching forwards. That is rare for
            // letters and digits in paths if none are better than those that
            // follow a delimiter.
            Kind::Fuzzy if !algo.forward && bytes.len() == 1 => {
                let class = algo.tables.class[bytes[0] as usize];
                if class > DELIMITER && scan.top_bonus(algo) == algo.bonus(DELIMITER, class) {
                    Fast::Twice(kernel(bytes), scan)
                } else {
                    Fast::Scan(scan)
                }
            }
            Kind::Fuzzy => Fast::Kernel(kernel(bytes)),
            // Forwards, the same rules decide which occurrence of a single
            // character counts, and what it scores.
            Kind::Exact if algo.forward && bytes.len() == 1 && !term.inverse => {
                Fast::Kernel(kernel(bytes))
            }
            _ => Fast::Scan(scan),
        }
    }
}
