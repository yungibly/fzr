//! Where the items of a chunk lie, as bit sets of text positions.
use fzr_core::{ItemSpan, PAD};

/// `text` with a chunk's items, which must lie in it in ascending order with
/// `PAD` bytes behind the last one.
#[derive(Clone, Copy)]
pub struct Items<'a> {
    pub text: &'a [u8],
    pub spans: &'a [ItemSpan],
}

impl<'a> Items<'a> {
    /// The first 64 bytes, with one more before them.
    #[inline(always)]
    pub fn head(self, before: u8) -> [u8; 65] {
        let mut head = [before; 65];
        head[1..].copy_from_slice(&self.text[..64]);
        head
    }
    /// The number of blocks of 64 bytes that cover the text.
    #[inline(always)]
    pub fn blocks(self) -> usize {
        (self.text.len() - PAD).div_ceil(64)
    }
}

#[derive(Default)]
pub struct Layout {
    /// The first and last byte of each item, for each block of 64 bytes.
    /// Leaves out empty and too long items.
    pub starts: Vec<u64>,
    pub ends: Vec<u64>,
    /// Whether any were left out.
    pub partial: bool,
}

impl Layout {
    /// # Safety
    /// `items` must be as described there.
    #[inline(always)]
    pub unsafe fn mark(&mut self, items: Items, max_len: usize) {
        // An empty item may start where the text ends.
        let blocks = items.text.len() / 64 + 1;
        for v in [&mut self.starts, &mut self.ends] {
            v.clear();
            v.resize(blocks, 0);
        }
        let starts = self.starts.as_mut_ptr();
        let ends = self.ends.as_mut_ptr();
        let mut all = true;
        for s in items.spans {
            let fits = (s.len.wrapping_sub(1) as usize) < max_len;
            all &= fits;
            let (first, last) = (s.off, s.off + s.len - fits as u32);
            // SAFETY: both are positions in the text, or its end.
            unsafe {
                *starts.add(first as usize / 64) |= (fits as u64) << (first % 64);
                *ends.add(last as usize / 64) |= (fits as u64) << (last % 64);
            }
        }
        self.partial = !all;
    }
}
