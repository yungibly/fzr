//! The growing list of items. Writers append whole chunks; readers take
//! cheap snapshots that never change under them (apart from kills).
use crate::chunk::{Chunk, ChunkBuilder};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Inner {
    chunks: Vec<Arc<Chunk>>,
    total: u32,
    generation: u64,
}

#[derive(Default)]
pub struct Store(Mutex<Inner>);

/// Consistent view of the store. `generation` changes only on `clear`, so two
/// snapshots of one generation share a prefix of identical chunks.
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
    /// Appends a chunk (empty builders are ignored) and returns it. Item
    /// indexes follow the order of `push` calls.
    pub fn push(&self, b: ChunkBuilder) -> Arc<Chunk> {
        let mut g = self.0.lock().unwrap();
        let c = Arc::new(b.build(g.total));
        if !c.is_empty() {
            g.total += c.len() as u32;
            g.chunks.push(c.clone());
        }
        c
    }
    pub fn snapshot(&self) -> Snapshot {
        let g = self.0.lock().unwrap();
        Snapshot { chunks: g.chunks.clone(), total: g.total, generation: g.generation }
    }
    /// Drops everything, for `reload`.
    pub fn clear(&self) {
        let mut g = self.0.lock().unwrap();
        *g = Inner { generation: g.generation + 1, ..Inner::default() };
    }
    pub fn total(&self) -> u32 {
        self.0.lock().unwrap().total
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
