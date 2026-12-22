//! What is known about a tree before it is walked: the directories, and the
//! items that were published for them.
use crate::Filter;
use crate::hash::keyed;
use crate::index::{EntryKind, Index};
use fzr_core::{Chunk, ChunkBuilder, ItemSpan, PAD, Pool, Store};
use std::hash::{BuildHasher, RandomState};
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Text in one chunk, roughly.
pub const CHUNK_TEXT: usize = 256 << 10;

/// Directories lie in breadth-first order, so the children of consecutive
/// directories are consecutive too, and so are their items. Stored on disk as
/// it lies in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SeedDir {
    /// Identifies the directory's state and all that decides which of its
    /// entries are listed; 0 if it must be read in any case.
    pub key: u64,
    /// With [`ASKED_GIT`]: what git tracked in it ([`Index::listing_id`]).
    pub tracked: u64,
    /// Offset and length in [`Seed::paths`].
    pub path: u32,
    pub path_len: u32,
    pub first_item: u32,
    pub items: u32,
    pub first_child: u32,
    pub children: u32,
    pub flags: u32,
    pub reserved: u32,
}

/// Bits of `SeedDir::flags`: names found in the directory...
pub const HAS_GIT: u32 = 1;
pub const HAS_GITIGNORE: u32 = 2;
pub const HAS_IGNORE: u32 = 4;
pub const HAS_ANY: u32 = 7;
/// ...whether its listing depends on what git tracks...
pub const ASKED_GIT: u32 = 8;
/// ...and whether git ignores the directory itself ([`Rules::excluded`]).
///
/// [`Rules::excluded`]: crate::ignore::Rules::excluded
pub const EXCLUDED: u32 = 16;

impl SeedDir {
    pub fn item_range(&self) -> Range<u32> {
        self.first_item..self.first_item + self.items
    }
    pub fn child_range(&self) -> Range<u32> {
        self.first_child..self.first_child + self.children
    }
}

#[derive(Default)]
pub struct Seed {
    pub dirs: Vec<SeedDir>,
    /// Directory paths as printed, each with its final slash.
    pub paths: Vec<u8>,
    /// Published chunks with the number of their first item, in order. A
    /// chunk that could not be read is missing.
    pub chunks: Vec<(u32, Option<Arc<Chunk>>)>,
    /// Repositories whose index was read, and its state then: pairs of
    /// `Repo::name` and `Stamp::hash`.
    pub indexes: Vec<[u64; 2]>,
}

impl Seed {
    pub fn path(&self, d: &SeedDir) -> &[u8] {
        &self.paths[d.path as usize..][..d.path_len as usize]
    }

    /// The chunk that holds an item, and the item's place in it.
    pub fn locate(&self, item: u32) -> Option<(&Arc<Chunk>, usize)> {
        let (first, chunk) = &self.chunks[self.chunks.partition_point(|c| c.0 <= item) - 1];
        Some((chunk.as_ref()?, (item - first) as usize))
    }

    /// False if some of the directory's items could not be read.
    pub fn is_whole(&self, d: &SeedDir) -> bool {
        d.items == 0 || {
            let at = |i| self.chunks.partition_point(|c| c.0 <= i) - 1;
            let range = at(d.first_item)..at(d.first_item + d.items - 1) + 1;
            self.chunks[range].iter().all(|c| c.1.is_some())
        }
    }

    /// The tree of files that git tracks below `dir` (a path relative to the
    /// work tree, ending in a slash or empty), printed with `print` in its
    /// place. Publishes the files.
    pub fn from_index(index: &Index, dir: &[u8], print: &[u8], filter: &Filter, publish: &Publisher) -> Seed {
        /// A directory in the order in which the index mentions them.
        struct Node {
            /// Its path is the start of this entry's name.
            entry: u32,
            len: u32,
            depth: u32,
            parent: u32,
            files: u32,
            skipped: bool,
        }
        let root = Node { entry: 0, len: dir.len() as u32, depth: 0, parent: 0, files: 0, skipped: false };
        let mut nodes = vec![root];
        let mut files: Vec<(u32, u32)> = Vec::new();
        let mut path = print.to_vec();
        let mut stack = vec![0u32];
        for i in index.under(dir) {
            let (name, kind) = index.get(i);
            if kind != EntryKind::File {
                // Links may lead to directories; the others have no files.
                continue;
            }
            // The innermost directory seen that holds this file.
            let holds = |n: &Node| {
                let len = n.len as usize;
                index.get(n.entry as usize).0.get(..len) == name.get(..len)
            };
            while stack.len() > 1 && !holds(&nodes[stack[stack.len() - 1] as usize]) {
                stack.pop();
            }
            let mut at = stack[stack.len() - 1];
            let mut len = nodes[at as usize].len as usize;
            while let Some(n) = memchr::memchr(b'/', &name[len..]) {
                let (base, parent) = (&name[len..len + n], &nodes[at as usize]);
                path.truncate(print.len());
                path.extend_from_slice(&name[dir.len()..len]);
                len += n + 1;
                let skipped = parent.skipped || !filter.keeps(&path, base);
                let node = Node {
                    entry: i as u32,
                    len: len as u32,
                    depth: parent.depth + 1,
                    parent: at,
                    files: 0,
                    skipped,
                };
                at = nodes.len() as u32;
                nodes.push(node);
                stack.push(at);
            }
            if !nodes[at as usize].skipped {
                nodes[at as usize].files += 1;
                files.push((at, i as u32));
            }
        }

        // Number the directories breadth first. Within a depth, the index's
        // order already has the children of earlier directories first.
        let mut order: Vec<u32> = (0..nodes.len() as u32).filter(|&n| !nodes[n as usize].skipped).collect();
        order.sort_by_key(|&n| nodes[n as usize].depth);
        let mut number = vec![0u32; nodes.len()];
        let mut seed = Seed::default();
        let mut items = 0;
        for (at, &n) in order.iter().enumerate() {
            let node = &nodes[n as usize];
            number[n as usize] = at as u32;
            if at > 0 {
                let parent = &mut seed.dirs[number[node.parent as usize] as usize];
                if parent.children == 0 {
                    parent.first_child = at as u32;
                }
                parent.children += 1;
            }
            let start = seed.paths.len();
            seed.paths.extend_from_slice(print);
            if at > 0 {
                seed.paths.extend_from_slice(&index.get(node.entry as usize).0[dir.len()..node.len as usize]);
            }
            seed.dirs.push(SeedDir {
                path: start as u32,
                path_len: (seed.paths.len() - start) as u32,
                first_item: items,
                items: node.files,
                ..SeedDir::default()
            });
            items += node.files;
        }
        if u32::try_from(seed.paths.len()).is_err() {
            return Seed::default();
        }
        let mut next: Vec<u32> = seed.dirs.iter().map(|d| d.first_item).collect();
        let mut sorted = vec![0u32; files.len()];
        for (node, entry) in files {
            let n = &mut next[number[node as usize] as usize];
            sorted[*n as usize] = entry;
            *n += 1;
        }

        let per_chunk = 4096;
        let parts: Vec<&[u32]> = sorted.chunks(per_chunk).collect();
        let chunks = publish.in_order(parts.len(), |c| {
            let mut text = Text::new();
            for &e in parts[c] {
                text.push(print, &index.get(e as usize).0[dir.len()..]);
            }
            Some(text)
        });
        seed.chunks = (0..).step_by(per_chunk).zip(chunks).collect();
        seed
    }
}

/// Items back to back, in the making.
pub struct Text {
    pub text: Vec<u8>,
    pub items: Vec<ItemSpan>,
}

impl Text {
    pub fn new() -> Text {
        Text { text: Vec::new(), items: Vec::new() }
    }
    pub fn with_capacity(text: usize, items: usize) -> Text {
        Text { text: Vec::with_capacity(text + PAD), items: Vec::with_capacity(items) }
    }
    #[inline]
    pub fn push(&mut self, dir: &[u8], name: &[u8]) {
        if self.text.capacity() == 0 {
            *self = Text::with_capacity(CHUNK_TEXT + (4 << 10), 4096);
        }
        let len = (dir.len() + name.len()) as u32;
        self.items.push(ItemSpan { off: self.text.len() as u32, len });
        self.text.extend_from_slice(dir);
        self.text.extend_from_slice(name);
    }
    pub fn into_builder(self) -> ChunkBuilder {
        ChunkBuilder::from_block(self.text, self.items)
    }
}

/// Appends prepared chunks to the store.
pub struct Publisher<'a> {
    pub store: &'a Store,
    pub pool: &'a Pool,
    pub progress: &'a (dyn Fn() + Sync),
}

impl Publisher<'_> {
    /// Makes `n` chunks in parallel and appends them in order, each as soon
    /// as those before it are done.
    pub fn in_order(&self, n: usize, make: impl Fn(usize) -> Option<Text> + Sync) -> Vec<Option<Arc<Chunk>>> {
        struct State {
            waiting: Vec<Option<Option<Text>>>,
            done: Vec<Option<Arc<Chunk>>>,
        }
        let state =
            Mutex::new(State { waiting: (0..n).map(|_| None).collect(), done: Vec::with_capacity(n) });
        self.pool.run(n, |_, i| {
            let text = make(i);
            let mut guard = state.lock().unwrap();
            let s = &mut *guard;
            s.waiting[i] = Some(text);
            let before = s.done.len();
            while let Some(text) = s.waiting.get_mut(s.done.len()).and_then(Option::take) {
                let chunk = text.filter(|t| !t.items.is_empty());
                let chunk = chunk.map(|t| self.store.push(t.into_builder()));
                s.done.push(chunk);
            }
            let grew = s.done.len() > before;
            drop(guard);
            if grew {
                (self.progress)();
            }
        });
        state.into_inner().unwrap().done
    }
}

/// Finds entries of one directory by name.
pub struct Names {
    /// For [`keyed`]: random, so that nobody can fill a directory with names
    /// that all end up in the same place.
    key: u64,
    /// Open addressing, a power of two long: part of the hash, and 1 + the
    /// entry's number.
    slots: Vec<(u32, u32)>,
}

impl Names {
    pub fn new() -> Names {
        Names { key: RandomState::new().hash_one(0), slots: Vec::new() }
    }
    pub fn reset(&mut self, len: usize) {
        self.slots.clear();
        self.slots.resize((len * 2).next_power_of_two().max(4), (0, 0));
    }
    pub fn insert(&mut self, name: &[u8], number: usize) {
        let h = keyed(name, self.key);
        let mask = self.slots.len() - 1;
        let mut at = h as usize & mask;
        while self.slots[at].1 != 0 {
            at = (at + 1) & mask;
        }
        self.slots[at] = ((h >> 32) as u32, number as u32 + 1);
    }
    /// The entry with this name for which `is` holds.
    pub fn find(&self, name: &[u8], is: impl Fn(usize) -> bool) -> Option<usize> {
        let h = keyed(name, self.key);
        let mask = self.slots.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let (part, number) = self.slots[at];
            if number == 0 {
                return None;
            }
            if part == (h >> 32) as u32 && is(number as usize - 1) {
                return Some(number as usize - 1);
            }
            at = (at + 1) & mask;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::hash;
    use std::collections::HashSet;

    /// Whoever knows how [`hash`] works can make names for which it is always
    /// the same. A directory of 200,000 such took two minutes to look through.
    #[test]
    fn made_up_names_do_not_collide() {
        let name = |i: usize| [&0xe703_7ed1_a0b4_28dbu64.to_le_bytes()[..], format!("{i:08}").as_bytes()].concat();
        assert_eq!(hash(&name(1)), hash(&name(2)));
        let mut names = Names::new();
        names.reset(1000);
        (0..1000).for_each(|i| names.insert(&name(i), i));
        let parts: HashSet<u32> = names.slots.iter().map(|s| s.0).collect();
        assert!(parts.len() > 990);
        assert_eq!(names.find(&name(7), |i| i == 7), Some(7));
    }
}
