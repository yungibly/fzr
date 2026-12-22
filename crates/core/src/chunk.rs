//! An immutable block of items whose text is stored back to back.
use crate::buf::Buf;
use crate::scan::{Summary, signature_index, summarize};
use crate::style::Span;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Bytes past the end of a chunk's text that are always readable (and zero),
/// so SIMD code may load a full vector starting at any item byte.
pub const PAD: usize = 64;

/// Location of an item inside its chunk's text, in bytes, delimiter excluded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ItemSpan {
    pub off: u32,
    pub len: u32,
}

/// Per-item facts that ranking and prefiltering need. Computed once per chunk.
pub struct Meta {
    /// `text` without leading and trailing whitespace, in characters,
    /// saturating at 65535. This is fzf's "length" tiebreak.
    pub trim_len: Buf<u16>,
    /// Bit i set: item i has a byte >= 0x80 and needs the Unicode path.
    pub non_ascii: Buf<u64>,
    /// Bit set of the characters present in the item, see [`signature_bit`].
    pub sig: Buf<u64>,
}

pub struct Chunk {
    base: u32,
    text: Buf<u8>,
    items: Buf<ItemSpan>,
    /// Original lines, when `text` is a transformed version of them.
    orig: Option<(Vec<u8>, Vec<ItemSpan>)>,
    colors: Option<Colors>,
    dead: Box<[AtomicU64]>,
    dead_count: AtomicU32,
    meta: OnceLock<Meta>,
}

/// The coloured spans of all items in one list.
#[derive(Default)]
struct Colors {
    spans: Vec<Span>,
    /// Where each item's spans end, up to the last item that has any.
    ends: Vec<u32>,
}

impl Colors {
    fn get(&self, i: usize) -> &[Span] {
        let Some(&end) = self.ends.get(i) else { return &[] };
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.spans[start as usize..end as usize]
    }
}

impl Chunk {
    pub(crate) fn new(text: Buf<u8>, items: Buf<ItemSpan>, meta: Option<Meta>) -> Chunk {
        debug_assert!(text.ends_with(&[0; PAD]));
        let dead = (0..items.len().div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        Chunk {
            base: 0,
            text,
            items,
            orig: None,
            colors: None,
            dead,
            dead_count: AtomicU32::new(0),
            meta: meta.map_or_else(OnceLock::new, OnceLock::from),
        }
    }
    pub(crate) fn set_base(&mut self, base: u32) {
        self.base = base;
    }
    /// Global index of the first item.
    pub fn base(&self) -> u32 {
        self.base
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    /// All text, including [`PAD`] readable zero bytes at the end. Items lie
    /// in it in order, possibly with other bytes between them.
    pub fn raw(&self) -> &[u8] {
        &self.text
    }
    pub fn items(&self) -> &[ItemSpan] {
        &self.items
    }
    /// The bytes that are matched against and displayed.
    #[inline]
    pub fn text(&self, i: usize) -> &[u8] {
        let s = self.items[i];
        &self.text[s.off as usize..][..s.len as usize]
    }
    /// The bytes printed when the item is accepted.
    pub fn output(&self, i: usize) -> &[u8] {
        match &self.orig {
            Some((t, s)) => &t[s[i].off as usize..][..s[i].len as usize],
            None => self.text(i),
        }
    }
    /// Colours that came with the input (`--ansi`), as offsets into `text(i)`.
    pub fn colors(&self, i: usize) -> &[Span] {
        self.colors.as_ref().map_or(&[], |c| c.get(i))
    }
    /// Chunks read by [`read_fd`](crate::ingest::read_fd) come with it; for
    /// others the first call computes it, at some 30 ns per item.
    pub fn meta(&self) -> &Meta {
        self.meta.get_or_init(|| Meta::compute(&self.text, &self.items))
    }

    /// Marks an item as gone. It keeps its index but must no longer match.
    pub fn kill(&self, i: usize) {
        assert!(i < self.len());
        let bit = 1u64 << (i % 64);
        if self.dead[i / 64].fetch_or(bit, Ordering::Release) & bit == 0 {
            self.dead_count.fetch_add(1, Ordering::Release);
        }
    }
    #[inline]
    pub fn is_dead(&self, i: usize) -> bool {
        self.dead[i / 64].load(Ordering::Acquire) >> (i % 64) & 1 == 1
    }
    pub fn dead_count(&self) -> usize {
        self.dead_count.load(Ordering::Acquire) as usize
    }
}

/// Which of 64 character classes occur in `text`, ignoring ASCII case:
/// bits 0-25 letters, 26-35 digits, 36.. everything else by hash. For ASCII
/// patterns, `sig(pattern) & !sig(item) != 0` proves the item cannot match.
#[inline]
pub fn signature_bit(b: u8) -> u64 {
    1 << signature_index(b)
}

impl Meta {
    fn compute(text: &[u8], items: &[ItemSpan]) -> Meta {
        let n = items.len();
        let (mut sig, mut trim_len) = (vec![0; n], vec![0; n]);
        let mut non_ascii = vec![0; n.div_ceil(64)];
        let mut out =
            Summary { sig: &mut sig, trim_len: &mut trim_len, non_ascii: &mut non_ascii };
        summarize(text, items, &mut out);
        Meta { trim_len: trim_len.into(), non_ascii: non_ascii.into(), sig: sig.into() }
    }
}

/// Collects items for one chunk. Reuse the methods that match how the text
/// already lies in memory; `from_block` copies nothing.
#[derive(Default)]
pub struct ChunkBuilder {
    pub(crate) text: Vec<u8>,
    pub(crate) items: Vec<ItemSpan>,
    orig: Option<(Vec<u8>, Vec<ItemSpan>)>,
    colors: Option<Colors>,
}

impl ChunkBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    /// Room for this much text, so that adding it does not move memory.
    pub fn with_capacity(text: usize, items: usize) -> Self {
        ChunkBuilder {
            text: Vec::with_capacity(text + PAD),
            items: Vec::with_capacity(items),
            ..Self::default()
        }
    }
    /// Takes over a block of text and the items inside it, which must be in
    /// ascending order. Nothing is copied if `text` has [`PAD`] bytes of spare
    /// capacity.
    pub fn from_block(text: Vec<u8>, items: Vec<ItemSpan>) -> Self {
        ChunkBuilder { text, items, ..Self::default() }
    }
    pub fn len(&self) -> usize {
        self.items.len()
    }
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub fn text_bytes(&self) -> usize {
        self.text.len()
    }
    pub fn push(&mut self, item: &[u8]) {
        debug_assert!(self.orig.is_none());
        self.text.extend_from_slice(item);
        self.end_item(item.len(), &[]);
    }
    /// An item with colours, sorted and disjoint, as offsets into `text`.
    pub fn push_colored(&mut self, text: &[u8], colors: &[Span]) {
        debug_assert!(self.orig.is_none());
        self.text.extend_from_slice(text);
        self.end_item(text.len(), colors);
    }
    /// An item displayed as `text` but printed as `output`. A chunk uses
    /// either this for all of its items or `push` for all of them.
    pub fn push_transformed(&mut self, text: &[u8], output: &[u8], colors: Box<[Span]>) {
        self.text.extend_from_slice(text);
        self.end_item(text.len(), &colors);
        self.set_output(output);
    }
    /// Makes an item of the last `len` bytes of `self.text`.
    pub(crate) fn end_item(&mut self, len: usize, colors: &[Span]) {
        if !colors.is_empty() {
            let c = self.colors.get_or_insert_default();
            c.ends.resize(self.items.len(), c.spans.len() as u32);
            c.spans.extend_from_slice(colors);
            c.ends.push(c.spans.len() as u32);
        }
        self.items.push(ItemSpan { off: (self.text.len() - len) as u32, len: len as u32 });
    }
    /// What the last item prints instead of its text.
    pub(crate) fn set_output(&mut self, output: &[u8]) {
        let (t, s) = self.orig.get_or_insert_default();
        s.push(ItemSpan { off: t.len() as u32, len: output.len() as u32 });
        t.extend_from_slice(output);
    }
    /// Gives memory back if most of it is unused; shrinking may copy.
    fn release_spare(&mut self) {
        if self.text.capacity() / 4 > self.text.len() + PAD {
            self.text.shrink_to(self.text.len() + PAD);
        }
    }
    pub(crate) fn build(mut self) -> Chunk {
        self.release_spare();
        let ChunkBuilder { mut text, items, orig, colors } = self;
        assert!(text.len() < u32::MAX as usize, "too much text for one chunk");
        if let Some((t, s)) = &orig {
            assert_eq!(s.len(), items.len(), "push and push_transformed mixed in one chunk");
            assert!(t.len() < u32::MAX as usize, "too much text for one chunk");
        }
        text.resize(text.len() + PAD, 0);
        Chunk { orig, colors, ..Chunk::new(text.into(), items.into(), None) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::style::{Attr, Style};

    fn span(start: u32, end: u32) -> Span {
        Span { start, end, style: Style { attr: Attr::BOLD, ..Style::default() } }
    }

    #[test]
    fn signature_bits_are_as_documented() {
        for (i, b) in (b'a'..=b'z').chain(b'0'..=b'9').enumerate() {
            assert_eq!(signature_bit(b), 1 << i);
            assert_eq!(signature_bit(b.to_ascii_uppercase()), 1 << i);
        }
        for b in 0..=255u8 {
            if !b.is_ascii_alphanumeric() {
                assert!(signature_bit(b) >= 1 << 36, "{b}");
            }
        }
        // The characters that queries for paths have most often stay apart.
        let common = b"/._- +@#";
        let all = common.iter().fold(0, |a, &b| a | signature_bit(b));
        assert_eq!(all.count_ones() as usize, common.len());
    }

    #[test]
    fn colored_and_plain_items_mix() {
        let mut b = ChunkBuilder::new();
        b.push(b"plain");
        b.push_colored(b"red", &[span(0, 1), span(1, 3)]);
        b.push(b"");
        b.push(b"x");
        b.push_colored(b"blue", &[span(2, 4)]);
        b.push(b"end");
        let c = b.build();
        let spans: Vec<_> = (0..6).map(|i| c.colors(i).to_vec()).collect();
        let want =
            [vec![], vec![span(0, 1), span(1, 3)], vec![], vec![], vec![span(2, 4)], vec![]];
        assert_eq!(spans, want);
        assert_eq!(c.text(4), b"blue");
        assert_eq!(c.output(5), b"end");
    }

    #[test]
    fn transformed_items_print_their_output() {
        let mut b = ChunkBuilder::new();
        b.push_transformed(b"b", b"a b c", Box::new([]));
        b.push_transformed(b"long text", b"", Box::new([span(0, 2)]));
        let c = b.build();
        assert_eq!((c.text(0), c.output(0)), (&b"b"[..], &b"a b c"[..]));
        assert_eq!((c.text(1), c.output(1)), (&b"long text"[..], &b""[..]));
        assert_eq!((c.colors(0), c.colors(1)), (&[][..], &[span(0, 2)][..]));
    }

    #[test]
    fn blocks_keep_their_memory_and_get_padding() {
        let mut text = Vec::with_capacity(8 + PAD);
        text.extend(b"one\ntwo\n");
        let p = text.as_ptr();
        let items = vec![ItemSpan { off: 0, len: 3 }, ItemSpan { off: 4, len: 3 }];
        let c = ChunkBuilder::from_block(text, items).build();
        assert_eq!(c.raw().as_ptr(), p);
        assert_eq!(c.raw().len(), 8 + PAD);
        assert!(c.raw().ends_with(&[0; PAD]));
        assert_eq!((c.text(0), c.text(1)), (&b"one"[..], &b"two"[..]));
        assert_eq!(&*c.meta().trim_len, [3, 3]);
    }

    #[test]
    fn mostly_empty_blocks_give_memory_back() {
        let mut text = Vec::with_capacity(1 << 20);
        text.extend(b"one");
        let mut b = ChunkBuilder::from_block(text, vec![ItemSpan { off: 0, len: 3 }]);
        b.release_spare();
        assert!((3 + PAD..1 << 10).contains(&b.text.capacity()));
        assert_eq!(b.build().text(0), b"one");
    }

    #[test]
    fn killing_twice_counts_once() {
        let mut b = ChunkBuilder::new();
        (0..130).for_each(|_| b.push(b"x"));
        let c = b.build();
        c.kill(129);
        c.kill(129);
        c.kill(64);
        assert_eq!(c.dead_count(), 2);
        assert!(c.is_dead(129) && c.is_dead(64) && !c.is_dead(128));
    }
}
