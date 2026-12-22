//! Patterns of one character: bit sets over the text of a whole chunk.
use crate::plan::{Plan, Splat};
use crate::simd::{Simd, Words};
use fzr_core::{ItemSpan, PAD};

/// Marks where the next occurrence is none.
const NEVER: u32 = u32::MAX;

/// For each block of 64 positions, the occurrences in it, and the first one
/// in any later block.
#[derive(Default)]
struct Finder {
    blocks: Vec<(u64, u32)>,
}

impl Finder {
    /// The first position at or after `p`.
    #[inline(always)]
    fn from(&self, p: u32) -> u32 {
        // SAFETY: `run` makes a block for every position of the text.
        let (set, later) = unsafe { *self.blocks.get_unchecked(p as usize / 64) };
        let set = set >> (p % 64);
        if set != 0 { p + set.trailing_zeros() } else { later }
    }
}

#[derive(Default)]
pub struct Buffers {
    starts: Vec<u64>,
    all: Finder,
    /// Those with a bonus of 7.
    camel: Finder,
    /// Those with a higher one.
    strong: Finder,
}

/// Which characters before an occurrence make its bonus 8 or more, or 7.
enum Kind {
    /// Letters: 8 or more after anything but letters and digits; if upper
    /// case, 7 after lower case.
    Letter,
    /// Digits: the same, with 7 after letters.
    Digit,
    /// Always 8 or more.
    Other,
}

/// Scores all items into `scores`, 0 for no match.
///
/// # Safety
/// The CPU must support `S`. The items must lie in `text` in ascending order,
/// with `PAD` bytes after the last, and `scores` must have an entry for each.
#[inline(always)]
pub unsafe fn run<S: Simd>(plan: &Plan, text: &[u8], items: &[ItemSpan], buf: &mut Buffers, scores: &mut [u16]) {
    let len = text.len() - PAD;
    let blocks = len.div_ceil(64);
    let char = plan.pattern.bytes[0];
    let kind = match char {
        b'a'..=b'z' | b'A'..=b'Z' => Kind::Letter,
        b'0'..=b'9' => Kind::Digit,
        _ => Kind::Other,
    };
    buf.starts.clear();
    buf.starts.resize(blocks + 1, 0);
    for s in items {
        // SAFETY: items lie in the text.
        unsafe { *buf.starts.get_unchecked_mut(s.off as usize / 64) |= 1 << (s.off % 64) };
    }
    for f in [&mut buf.all, &mut buf.camel, &mut buf.strong] {
        f.blocks.clear();
        f.blocks.resize(blocks + 1, (0, NEVER));
    }
    let upper = [Splat([char.to_ascii_uppercase(); 64])];
    let mut last = Words::default();
    for b in 0..blocks {
        // SAFETY: the text has `PAD` more bytes than `len`, and the vectors
        // `blocks + 1` elements.
        unsafe {
            let p = text.as_ptr().add(b * 64);
            S::prefetch(p.wrapping_add(1024));
            let mut all = 0;
            S::find(p, &plan.chars, plan.letters, &mut all, 1);
            buf.all.blocks.get_unchecked_mut(b).0 = all;
            if matches!(kind, Kind::Other) {
                continue;
            }
            let start = *buf.starts.get_unchecked(b);
            let words = S::words(p);
            let after = |now: u64, last: u64| (now << 1 | last >> 63) & !start;
            let alnum = after(words.alnum, last.alnum);
            let camel = match kind {
                Kind::Digit => all & alnum & !after(words.digit, last.digit),
                _ => {
                    let mut up = 0;
                    S::find(p, &upper, 0, &mut up, 1);
                    all & up & after(words.lower, last.lower)
                }
            };
            buf.camel.blocks.get_unchecked_mut(b).0 = camel;
            buf.strong.blocks.get_unchecked_mut(b).0 = all & !alnum;
            last = words;
        }
    }
    let finders = match kind {
        Kind::Other => [Some(&mut buf.all), None, None],
        _ => [Some(&mut buf.all), Some(&mut buf.camel), Some(&mut buf.strong)],
    };
    for f in finders.into_iter().flatten() {
        let mut later = NEVER;
        for (b, (set, next)) in f.blocks.iter_mut().enumerate().rev() {
            *next = later;
            later = if *set != 0 { b as u32 * 64 + set.trailing_zeros() } else { later };
        }
    }
    let strong = if matches!(kind, Kind::Other) { &buf.all } else { &buf.strong };
    for (s, score) in items.iter().zip(scores) {
        let end = s.off + s.len;
        let first = strong.from(s.off);
        // Wherever that is, the byte is readable and so is the one before.
        let at = if first < end { first } else { s.off };
        let before = if at == s.off { plan.initial8 } else { plan.class8[text[at as usize - 1] as usize] };
        let class = plan.pattern.tables.class[text[at as usize] as usize];
        let bonus = plan.pair[(before + class) as usize & 63] as u16;
        let weak = match kind {
            Kind::Other => 0,
            _ if buf.camel.from(s.off) < end => 16 + 2 * 7,
            _ if buf.all.from(s.off) < end => 16,
            _ => 0,
        };
        *score = if first < end { 16 + 2 * bonus } else { weak };
    }
}
