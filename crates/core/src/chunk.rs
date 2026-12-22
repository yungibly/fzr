//! An immutable block of items whose text is stored back to back.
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
    pub trim_len: Box<[u16]>,
    /// Bit i set: item i has a byte >= 0x80 and needs the Unicode path.
    pub non_ascii: Box<[u64]>,
    /// Bit set of the characters present in the item, see [`signature`].
    pub sig: Box<[u64]>,
}

pub struct Chunk {
    base: u32,
    text: Box<[u8]>,
    items: Box<[ItemSpan]>,
    /// Original lines, when `text` is a transformed version of them.
    orig: Option<(Box<[u8]>, Box<[ItemSpan]>)>,
    colors: Option<Box<[Box<[Span]>]>>,
    dead: Box<[AtomicU64]>,
    dead_count: AtomicU32,
    meta: OnceLock<Meta>,
}

impl Chunk {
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
    /// All text, including [`PAD`] readable zero bytes at the end.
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
        &self.text[s.off as usize..(s.off + s.len) as usize]
    }
    /// The bytes printed when the item is accepted.
    pub fn output(&self, i: usize) -> &[u8] {
        match &self.orig {
            Some((t, s)) => &t[s[i].off as usize..(s[i].off + s[i].len) as usize],
            None => self.text(i),
        }
    }
    /// Colours that came with the input (`--ansi`), as offsets into `text(i)`.
    pub fn colors(&self, i: usize) -> &[Span] {
        self.colors.as_ref().map_or(&[], |c| &c[i])
    }
    pub fn meta(&self) -> &Meta {
        self.meta.get_or_init(|| Meta::compute(&self.text, &self.items))
    }

    /// Marks an item as gone. It keeps its index but must no longer match.
    pub fn kill(&self, i: usize) {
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
    let i = match b {
        b'a'..=b'z' => b - b'a',
        b'A'..=b'Z' => b - b'A',
        b'0'..=b'9' => 26 + (b - b'0'),
        _ => 36 + b % 28,
    };
    1u64 << i
}

impl Meta {
    // Placeholder: scalar. The core owner makes it fast.
    fn compute(text: &[u8], items: &[ItemSpan]) -> Meta {
        let mut non_ascii = vec![0u64; items.len().div_ceil(64)];
        let mut trim_len = Vec::with_capacity(items.len());
        let mut sig = Vec::with_capacity(items.len());
        for (i, s) in items.iter().enumerate() {
            let t = &text[s.off as usize..(s.off + s.len) as usize];
            sig.push(t.iter().fold(0, |a, &b| a | signature_bit(b)));
            let n = if t.is_ascii() {
                let ws = |b: &u8| matches!(b, b' ' | b'\t'..=b'\r');
                match t.iter().position(|b| !ws(b)) {
                    None => 0,
                    Some(a) => t.iter().rposition(|b| !ws(b)).unwrap() + 1 - a,
                }
            } else {
                non_ascii[i / 64] |= 1 << (i % 64);
                String::from_utf8_lossy(t).trim().chars().count()
            };
            trim_len.push(n.min(65535) as u16);
        }
        Meta { trim_len: trim_len.into(), non_ascii: non_ascii.into(), sig: sig.into() }
    }
}

/// Collects items for one chunk. Reuse the methods that match how the text
/// already lies in memory; `from_block` copies nothing.
#[derive(Default)]
pub struct ChunkBuilder {
    text: Vec<u8>,
    items: Vec<ItemSpan>,
    orig: Option<(Vec<u8>, Vec<ItemSpan>)>,
    colors: Option<Vec<Box<[Span]>>>,
}

impl ChunkBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    /// Takes over a block of text and the items inside it.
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
        debug_assert!(self.orig.is_none() && self.colors.is_none());
        self.items.push(ItemSpan { off: self.text.len() as u32, len: item.len() as u32 });
        self.text.extend_from_slice(item);
    }
    /// An item displayed as `text` but printed as `output`. A chunk uses
    /// either this for all of its items or `push` for all of them.
    pub fn push_transformed(&mut self, text: &[u8], output: &[u8], colors: Box<[Span]>) {
        self.items.push(ItemSpan { off: self.text.len() as u32, len: text.len() as u32 });
        self.text.extend_from_slice(text);
        let (t, s) = self.orig.get_or_insert_default();
        s.push(ItemSpan { off: t.len() as u32, len: output.len() as u32 });
        t.extend_from_slice(output);
        self.colors.get_or_insert_default().push(colors);
    }
    pub(crate) fn build(mut self, base: u32) -> Chunk {
        let n = self.items.len();
        self.text.resize(self.text.len() + PAD, 0);
        if let Some((_, s)) = &self.orig {
            assert_eq!(s.len(), n, "push and push_transformed mixed in one chunk");
        }
        Chunk {
            base,
            text: self.text.into(),
            items: self.items.into(),
            orig: self.orig.map(|(t, s)| (t.into(), s.into())),
            colors: self.colors.map(Into::into),
            dead: (0..n.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            dead_count: AtomicU32::new(0),
            meta: OnceLock::new(),
        }
    }
}
