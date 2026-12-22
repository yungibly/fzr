//! The growing list of items. Writers append whole chunks; readers take
//! cheap snapshots that never change under them (apart from kills).
use crate::chunk::{Chunk, ChunkBuilder};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Default)]
struct Inner {
    chunks: Vec<Arc<Chunk>>,
    total: u32,
    generation: u64,
}

#[derive(Default)]
pub struct Store {
    inner: Mutex<Inner>,
    /// Copy of `Inner::total`, for `total`.
    total: AtomicU32,
}

/// Consistent view of the store. `generation` changes only on `clear`, so two
/// snapshots of one generation share a prefix of identical chunks, unless
/// `trim` came between them.
#[derive(Clone, Default)]
pub struct Snapshot {
    pub chunks: Vec<Arc<Chunk>>,
    pub total: u32,
    pub generation: u64,
}

impl Store {
    pub fn new() -> Arc<Store> {
        Arc::default()
    }
    /// A store whose first item has the index `first`.
    pub fn starting_at(first: u32) -> Arc<Store> {
        let inner = Mutex::new(Inner { total: first, ..Inner::default() });
        Arc::new(Store { inner, total: first.into() })
    }
    fn lock(&self) -> MutexGuard<'_, Inner> {
        // No code that runs under the lock leaves `Inner` half changed.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Appends a chunk (empty builders are ignored) and returns it. Item
    /// indexes follow the order of `push` calls.
    ///
    /// Panics beyond `u32::MAX` items.
    pub fn push(&self, b: ChunkBuilder) -> Arc<Chunk> {
        match self.push_chunk(b.build()) {
            Ok(c) => c,
            Err(_) => panic!("more than {} items", u32::MAX),
        }
    }
    /// As [`Store::push`]; gives the chunk back if there are too many items.
    pub(crate) fn push_chunk(&self, chunk: Chunk) -> Result<Arc<Chunk>, Arc<Chunk>> {
        let mut c = Arc::new(chunk);
        if c.is_empty() {
            return Ok(c);
        }
        let mut g = self.lock();
        let Some(total) = u32::try_from(c.len()).ok().and_then(|n| g.total.checked_add(n)) else {
            return Err(c);
        };
        Arc::get_mut(&mut c).expect("nobody else has the chunk yet").set_base(g.total);
        g.total = total;
        g.chunks.push(c.clone());
        self.total.store(total, Ordering::Release);
        Ok(c)
    }
    pub fn snapshot(&self) -> Snapshot {
        let mut s = Snapshot::default();
        self.refresh(&mut s);
        s
    }
    /// Brings `s`, an earlier snapshot of this store, up to date at the cost
    /// of the new chunks only. Returns whether anything changed.
    pub fn refresh(&self, s: &mut Snapshot) -> bool {
        let g = self.lock();
        if s.generation != g.generation || s.total > g.total {
            *s = Snapshot::default();
        }
        let first = g.chunks.first().map_or(g.total, |c| c.base());
        let gone = s.chunks.partition_point(|c| c.base() < first);
        let old = g.chunks.partition_point(|c| c.base() < s.total);
        if gone == 0 && old == g.chunks.len() && s.generation == g.generation {
            return false;
        }
        s.chunks.drain(..gone);
        s.chunks.extend_from_slice(&g.chunks[old..]);
        (s.total, s.generation) = (g.total, g.generation);
        true
    }
    /// Drops the leading chunks that hold only items before the index `first`.
    /// The others keep their indexes, and `total` still counts all.
    pub fn trim(&self, first: u32) {
        let mut g = self.lock();
        let gone = g.chunks.partition_point(|c| c.base() + c.len() as u32 <= first);
        let old: Vec<_> = g.chunks.drain(..gone).collect();
        drop(g);
        drop(old);
    }
    /// Drops everything, for `reload`.
    pub fn clear(&self) {
        let old = {
            let mut g = self.lock();
            self.total.store(0, Ordering::Release);
            let next = Inner { generation: g.generation + 1, ..Inner::default() };
            std::mem::replace(&mut *g, next)
        };
        // Freeing millions of items takes a while; the lock is not needed.
        drop(old);
    }
    /// Costs a single load.
    pub fn total(&self) -> u32 {
        self.total.load(Ordering::Acquire)
    }
}

impl Snapshot {
    /// The chunk holding a global index, and the position inside it.
    pub fn locate(&self, idx: u32) -> (&Arc<Chunk>, usize) {
        let c = &self.chunks[self.chunks.partition_point(|c| c.base() <= idx) - 1];
        (c, (idx - c.base()) as usize)
    }
    pub fn text(&self, idx: u32) -> &[u8] {
        let (c, i) = self.locate(idx);
        c.text(i)
    }
    pub fn output(&self, idx: u32) -> &[u8] {
        let (c, i) = self.locate(idx);
        c.output(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(items: std::ops::Range<u32>) -> ChunkBuilder {
        let mut b = ChunkBuilder::new();
        items.for_each(|i| b.push(i.to_string().as_bytes()));
        b
    }

    #[test]
    fn indexes_follow_pushes() {
        let s = Store::new();
        assert_eq!(s.push(chunk(0..3)).base(), 0);
        s.push(ChunkBuilder::new());
        assert_eq!(s.push(chunk(3..4)).base(), 3);
        assert_eq!(s.push(chunk(4..200)).base(), 4);
        let snap = s.snapshot();
        assert_eq!((snap.chunks.len(), snap.total, s.total()), (3, 200, 200));
        for i in 0..200 {
            assert_eq!(snap.text(i), i.to_string().as_bytes());
        }
    }

    #[test]
    fn too_many_items_are_refused() {
        let s = Store::default();
        s.lock().total = u32::MAX - 1;
        assert!(s.push_chunk(chunk(0..2).build()).is_err());
        assert_eq!(s.push(chunk(0..1)).base(), u32::MAX - 1);
        assert!(s.push_chunk(chunk(0..1).build()).is_err());
        assert_eq!((s.total(), s.snapshot().chunks.len()), (u32::MAX, 1));
    }

    #[test]
    fn refresh_equals_a_new_snapshot() {
        let s = Store::new();
        let mut kept = s.snapshot();
        assert!(!s.refresh(&mut kept));
        s.push(chunk(0..5));
        s.push(chunk(5..9));
        assert!(s.refresh(&mut kept));
        let first = kept.chunks[0].clone();
        s.push(chunk(9..10));
        assert!(s.refresh(&mut kept) && !s.refresh(&mut kept));
        assert!(Arc::ptr_eq(&first, &kept.chunks[0]));
        assert_eq!((kept.chunks.len(), kept.total), (3, 10));

        s.clear();
        assert_eq!(s.total(), 0);
        s.push(chunk(50..51));
        s.push(chunk(51..52));
        s.push(chunk(52..53));
        assert!(s.refresh(&mut kept));
        assert_eq!((kept.total, kept.text(0)), (3, &b"50"[..]));
        assert_eq!(kept.generation, s.snapshot().generation);
    }

    #[test]
    fn trimmed_chunks_are_freed() {
        let s = Store::new();
        let first = Arc::downgrade(&s.push(chunk(0..5)));
        s.push(chunk(5..9));
        let mut kept = s.snapshot();
        s.trim(4);
        assert!(!s.refresh(&mut kept), "one item of the chunk is needed");
        s.trim(6);
        assert!(s.refresh(&mut kept) && first.upgrade().is_none());
        assert_eq!((kept.chunks.len(), kept.total, kept.text(5)), (1, 9, &b"5"[..]));
        assert_eq!(s.push(chunk(9..12)).base(), 9);
        s.trim(9);
        assert!(s.refresh(&mut kept));
        assert_eq!((kept.chunks.len(), kept.total, kept.text(11)), (1, 12, &b"11"[..]));
        assert_eq!(Store::starting_at(9).push(chunk(9..10)).base(), 9);
    }
}
