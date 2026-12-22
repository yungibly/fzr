//! Where the items of a chunk lie, as bit sets of text positions.
use crate::simd::Tile;
use fzr_core::{ItemSpan, PAD};

/// `text` with a chunk's items, which must lie in it in ascending order with
/// `PAD` bytes behind the last one.
#[derive(Clone, Copy)]
pub struct Items<'a> {
    pub text: &'a [u8],
    pub spans: &'a [ItemSpan],
}

impl<'a> Items<'a> {
    /// The number of blocks of 64 bytes that cover the text.
    #[inline(always)]
    pub fn blocks(self) -> usize {
        (self.text.len() - PAD).div_ceil(64)
    }
}

#[derive(Default)]
pub struct Layout {
    /// The first and last byte of each item. Leaves out empty and too long
    /// items.
    pub starts: Vec<Tile>,
    pub ends: Vec<Tile>,
    /// Whether any were left out.
    pub partial: bool,
}

impl Layout {
    /// # Safety
    /// `items` must be as described there.
    #[inline(always)]
    pub unsafe fn mark(&mut self, items: Items, max_len: usize) {
        // An empty item may start where the text ends.
        let tiles = items.text.len() / 4096 + 1;
        for v in [&mut self.starts, &mut self.ends] {
            v.clear();
            v.resize(tiles, Tile::ZERO);
        }
        let starts = self.starts.as_mut_ptr().cast::<u64>();
        let ends = self.ends.as_mut_ptr().cast::<u64>();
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
