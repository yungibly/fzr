//! Reads the list of tracked paths from git's index file: versions 2 to 4,
//! SHA-1 and SHA-256, split and sparse. Format: git's
//! `Documentation/gitformat-index.txt`.
use crate::hash::{hash, mix};
use crate::sys;
use fzr_core::Pool;
use rustix::fs::CWD;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

#[derive(Default)]
pub struct Index {
    /// Holds all names, either as the file itself or as decoded copies.
    data: Vec<u8>,
    /// Sorted by name, without duplicates.
    entries: Vec<Entry>,
    /// A file with merge conflicts has several entries.
    has_stages: bool,
}

#[derive(Clone, Copy)]
struct Entry {
    off: u32,
    /// Length and [`EntryKind`].
    meta: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    File,
    Symlink,
    /// A submodule.
    Repo,
    /// A directory outside a sparse checkout.
    Tree,
    /// A file that is not checked out.
    Absent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tracked {
    No,
    File,
    /// A directory with tracked files somewhere below it.
    Dir,
    /// A submodule.
    Repo,
}

impl Entry {
    fn new(off: usize, len: usize, kind: EntryKind) -> Entry {
        Entry { off: off as u32, meta: (len as u32) << 3 | kind as u32 }
    }
    fn len(self) -> usize {
        (self.meta >> 3) as usize
    }
    fn kind(self) -> EntryKind {
        match self.meta & 7 {
            0 => EntryKind::File,
            1 => EntryKind::Symlink,
            2 => EntryKind::Repo,
            3 => EntryKind::Tree,
            _ => EntryKind::Absent,
        }
    }
}

/// Reads big-endian numbers; every access is checked.
struct Input<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Input<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_be_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Names longer than this do not occur; refusing them keeps lengths small.
const MAX_NAME: usize = 1 << 20;
/// Version 4 leaves out what a name shares with the one before. All names
/// together may be this many times larger than the file, enough for an average
/// of 1000 bytes. A forged file could ask for thousands of times its size.
const MAX_GROWTH: usize = 16;

impl Index {
    /// None if the index cannot be understood. A missing index is empty.
    pub fn load(git_dir: &Path, sha256: bool, pool: &Pool) -> Option<Index> {
        let path = git_dir.join("index");
        if sys::stat_path(&path).is_err() {
            return Some(Index::default());
        }
        let data = read(&path, pool)?;
        let hash_len = if sha256 { 32 } else { 20 };
        let (mut index, link) = Index::parse(data, hash_len)?;
        if let Some(link) = link {
            let mut link = Input { b: &link, at: 0 };
            let base = link.take(hash_len)?;
            if base.iter().any(|&b| b != 0) {
                let name: String = base.iter().map(|b| format!("{b:02x}")).collect();
                let base = git_dir.join(format!("sharedindex.{name}"));
                let (base, _) = Index::parse(read(&base, pool)?, hash_len)?;
                let (deleted, replaced) = if link.at < link.b.len() {
                    let n = base.entries.len();
                    (bitmap(&mut link, n)?, bitmap(&mut link, n)?)
                } else {
                    Default::default()
                };
                index = index.merge(&base, &deleted, &replaced)?;
            }
        }
        if index.has_stages {
            index.entries.dedup_by(|b, a| {
                let name = |e: &Entry| &index.data[e.off as usize..][..e.len()];
                name(a) == name(b)
            });
        }
        index.is_sorted(pool).then_some(index)
    }

    /// Returns the entries as they come and the contents of the split
    /// index's `link` extension.
    fn parse(data: Vec<u8>, hash_len: usize) -> Option<(Index, Option<Vec<u8>>)> {
        let mut f = Input { b: &data, at: 0 };
        if f.take(4)? != b"DIRC" {
            return None;
        }
        let version = f.u32()?;
        if !(2..=4).contains(&version) {
            return None;
        }
        let count = f.u32()? as usize;
        // An entry takes at least this many bytes.
        let mut entries = Vec::with_capacity(count.min(data.len() / 62));
        let mut names = Vec::new();
        let mut last = 0..0;
        let mut has_stages = false;
        for _ in 0..count {
            let start = f.at;
            let head = f.take(40 + hash_len + 2)?;
            let mode = u32::from_be_bytes(head[24..28].try_into().unwrap());
            let flags = u16::from_be_bytes(head[40 + hash_len..].try_into().unwrap());
            has_stages |= flags & 0x3000 != 0;
            let mut absent = false;
            if version > 2 && flags & 0x4000 != 0 {
                absent = f.take(2)?[0] & 0x40 != 0;
            }
            let (off, len);
            if version == 4 {
                let mut c = f.take(1)?[0];
                let mut strip = (c & 127) as usize;
                while c & 128 != 0 {
                    c = f.take(1)?[0];
                    strip = (strip.checked_add(1)? << 7) + (c & 127) as usize;
                    if strip > MAX_NAME {
                        return None;
                    }
                }
                let keep = last.start..last.end - strip.min(last.len());
                off = names.len();
                if names.len() + keep.len() > MAX_GROWTH * data.len() {
                    return None;
                }
                names.extend_from_within(keep);
                let rest = &data[f.at..];
                let n = rest.iter().take(MAX_NAME).position(|&b| b == 0)?;
                names.extend_from_slice(&rest[..n]);
                f.at += n + 1;
                len = names.len() - off;
                last = off..names.len();
            } else {
                off = f.at;
                len = match (flags & 0xfff) as usize {
                    0xfff => data[off..].iter().take(MAX_NAME).position(|&b| b == 0)?,
                    n => n,
                };
                f.at = start + ((off - start + len + 8) & !7);
                if f.at > data.len() {
                    return None;
                }
            }
            let kind = match mode >> 12 {
                0o16 => EntryKind::Repo,
                0o04 => EntryKind::Tree,
                _ if absent => EntryKind::Absent,
                0o12 => EntryKind::Symlink,
                _ => EntryKind::File,
            };
            entries.push(Entry::new(off, len, kind));
        }
        let mut link = None;
        while f.at + 8 + hash_len <= data.len() {
            let sig = f.take(4)?;
            let size = f.u32()? as usize;
            let body = f.take(size)?;
            if sig == b"link" {
                link = Some(body.to_vec());
            }
        }
        let data = if version == 4 { names } else { data };
        if u32::try_from(data.len()).is_err() {
            return None;
        }
        Some((Index { data, entries, has_stages }, link))
    }

    /// Applies the changes in `self`, a split index, to its shared base.
    /// Entries of `self` without a name replace those marked in `replaced`,
    /// in order; the others are new.
    fn merge(self, base: &Index, deleted: &[u64], replaced: &[u64]) -> Option<Index> {
        let bit = |m: &[u64], i: usize| m.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1);
        let unnamed = self.entries.iter().take_while(|e| e.len() == 0).count();
        let (changed, added) = self.entries.split_at(unnamed);
        let mut changed = changed.iter();
        let mut out = Index { has_stages: self.has_stages || base.has_stages, ..Index::default() };
        let mut push = |from: &Index, e: Entry, kind| {
            let off = out.data.len();
            out.data.extend_from_slice(from.name_of(e));
            out.entries.push(Entry::new(off, e.len(), kind));
        };
        let mut added = added.iter().peekable();
        for (i, &e) in base.entries.iter().enumerate() {
            while let Some(&a) = added.next_if(|&&a| self.name_of(a) < base.name_of(e)) {
                push(&self, a, a.kind());
            }
            let kind = if bit(replaced, i) { changed.next()?.kind() } else { e.kind() };
            if !bit(deleted, i) {
                push(base, e, kind);
            }
        }
        for &a in added {
            push(&self, a, a.kind());
        }
        u32::try_from(out.data.len()).is_ok().then_some(out)
    }

    /// All that looks for an entry or a directory relies on the order.
    fn is_sorted(&self, pool: &Pool) -> bool {
        const PIECE: usize = 1 << 14;
        let sorted = AtomicBool::new(true);
        pool.run(self.entries.len().div_ceil(PIECE), |_, i| {
            let from = &self.entries[i * PIECE..];
            // Each piece takes a look at the first entry of the next.
            let piece = &from[..from.len().min(PIECE + 1)];
            if !piece.is_sorted_by(|&a, &b| self.name_of(a) < self.name_of(b)) {
                sorted.store(false, Relaxed);
            }
        });
        sorted.into_inner()
    }

    fn name_of(&self, e: Entry) -> &[u8] {
        &self.data[e.off as usize..][..e.len()]
    }

    pub fn get(&self, i: usize) -> (&[u8], EntryKind) {
        let e = self.entries[i];
        (self.name_of(e), e.kind())
    }

    /// Entries whose path starts with `dir`, which ends in a slash or is empty.
    pub fn under(&self, dir: &[u8]) -> Range<usize> {
        let start = self.entries.partition_point(|&e| self.name_of(e) < dir);
        let n = self.entries[start..].partition_point(|&e| self.name_of(e).starts_with(dir));
        start..start + n
    }

    /// Looks `path` up among the entries in `range`.
    pub fn find(&self, range: Range<usize>, path: &[u8]) -> Tracked {
        let entries = &self.entries[range];
        let at = entries.partition_point(|&e| self.name_of(e) < path);
        let Some(&e) = entries.get(at) else { return Tracked::No };
        if self.name_of(e) == path {
            return if e.kind() == EntryKind::Repo { Tracked::Repo } else { Tracked::File };
        }
        // Names such as `path-x` sort between `path` and `path/x`.
        let at = entries.partition_point(|&e| {
            let name = self.name_of(e);
            let n = name.len().min(path.len());
            (&name[..n], name.get(n)) < (path, Some(&b'/'))
        });
        let below =
            |&e: &Entry| self.name_of(e).strip_prefix(path).is_some_and(|rest| rest.starts_with(b"/"));
        if entries.get(at).is_some_and(below) { Tracked::Dir } else { Tracked::No }
    }

    /// Identifies what is tracked directly in `dir`, whose entries are
    /// `range`: the answers [`Index::find`] gives for its files and
    /// directories depend on nothing else.
    pub fn listing_id(&self, range: Range<usize>, dir: &[u8]) -> u64 {
        let mut h = 1;
        let mut i = range.start;
        while i < range.end {
            let name = self.name_of(self.entries[i]);
            let rest = &name[dir.len()..];
            if let Some(n) = rest.iter().position(|&b| b == b'/') {
                h = mix(h, hash(&rest[..=n]));
                // All of a directory's entries lie together.
                let prefix = &name[..dir.len() + n + 1];
                let left = &self.entries[i..range.end];
                i += left.partition_point(|&e| self.name_of(e).starts_with(prefix));
            } else {
                h = mix(h, hash(rest) ^ (self.entries[i].kind() == EntryKind::Repo) as u64);
                i += 1;
            }
        }
        h
    }
}

fn read(path: &Path, pool: &Pool) -> Option<Vec<u8>> {
    let (file, stamp) = sys::open_file(CWD, path, true, u32::MAX as u64 / 2)?;
    let mut data = vec![0; stamp.size as usize];
    sys::read_pieces(&file, 0, &mut data, pool, |_| ())?;
    Some(data)
}

/// Decodes an EWAH-compressed bitmap that says something about `n` entries.
fn bitmap(f: &mut Input, n: usize) -> Option<Vec<u64>> {
    let bits = f.u32()? as usize;
    if bits.div_ceil(64) > n.div_ceil(64) {
        return None;
    }
    let words = f.u32()? as usize;
    let mut raw = Input { b: f.take(words.checked_mul(8)?)?, at: 0 };
    f.u32()?;
    let mut out = Vec::new();
    while raw.at < raw.b.len() {
        let head = raw.u64()?;
        let run = (head >> 1 & 0xffff_ffff) as usize;
        if out.len() + run > bits.div_ceil(64) + 1 {
            return None;
        }
        out.resize(out.len() + run, if head & 1 == 1 { !0 } else { 0 });
        for _ in 0..head >> 33 {
            out.push(raw.u64()?);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(names: &[&str]) -> Index {
        let mut ix = Index::default();
        for n in names {
            ix.entries.push(Entry::new(ix.data.len(), n.len(), EntryKind::File));
            ix.data.extend_from_slice(n.as_bytes());
        }
        ix
    }

    #[test]
    fn finds_files_and_directories() {
        let ix = index(&["a", "b-c", "b.c", "b/x/y", "b0", "c/d/e", "c/d0"]);
        let find = |p: &str| ix.find(0..ix.entries.len(), p.as_bytes());
        assert_eq!(find("a"), Tracked::File);
        assert_eq!(find("b"), Tracked::Dir);
        assert_eq!(find("b/x"), Tracked::Dir);
        assert_eq!(find("b/x/y"), Tracked::File);
        assert_eq!(find("c/d"), Tracked::Dir);
        assert_eq!(find("b/y"), Tracked::No);
        assert_eq!(find("c/d1"), Tracked::No);
        assert_eq!(find("d"), Tracked::No);
        assert_eq!(ix.under(b"b/"), 3..4);
        assert_eq!(ix.under(b""), 0..7);
        assert_eq!(ix.under(b"x/"), 7..7);
    }

    #[test]
    fn split_indexes_are_put_together() {
        let base = index(&["a", "b", "c", "d"]);
        let mut split = index(&["", "bb", "e"]);
        split.entries[0] = Entry::new(0, 0, EntryKind::Symlink);
        let (deleted, replaced) = ([0b0001], [0b0100]);
        let whole = split.merge(&base, &deleted, &replaced).unwrap();
        let got: Vec<_> = (0..whole.entries.len()).map(|i| whole.get(i)).collect();
        let file = |name: &'static str| (name.as_bytes(), EntryKind::File);
        assert_eq!(got, [file("b"), file("bb"), (b"c", EntryKind::Symlink), file("d"), file("e")]);
        // More replaced entries than there are replacements.
        assert!(index(&["bb"]).merge(&base, &deleted, &replaced).is_none());
    }

    #[test]
    fn listing_id_sees_direct_changes_only() {
        let id = |names: &[&str]| {
            let ix = index(names);
            ix.listing_id(ix.under(b"d/"), b"d/")
        };
        let base = id(&["a", "d/a", "d/b/x", "d/b/y", "d/c"]);
        assert_eq!(base, id(&["d/a", "d/b/z", "d/c", "e"]));
        assert_ne!(base, id(&["d/a", "d/b", "d/c"]));
        assert_ne!(base, id(&["d/a", "d/c"]));
        assert_ne!(base, id(&["d/a", "d/b/x", "d/c", "d/d/x"]));
    }

    #[test]
    fn damaged_files_are_refused_not_trusted() {
        let mut good = b"DIRC\0\0\0\x02\0\0\0\x01".to_vec();
        good.extend([0; 40 + 20]);
        good.extend([0, 1, b'a', 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        good.extend([0; 20]);
        assert_eq!(Index::parse(good.clone(), 20).unwrap().0.get(0).0, b"a");
        for n in 0..good.len() - 20 {
            // Must not panic, whatever it returns.
            let _ = Index::parse(good[..n].to_vec(), 20);
        }
        for i in 0..good.len() {
            for v in [0xff, 0x7f, 1] {
                let mut bad = good.clone();
                bad[i] = v;
                let _ = Index::parse(bad, 20);
            }
        }
        assert!(bitmap(&mut Input { b: &[0xff; 64], at: 0 }, usize::MAX).is_none());
    }

    /// Files of a few hundred kilobytes that ask for hundreds of megabytes.
    #[test]
    fn forged_files_do_not_fill_the_memory() {
        let entry = |strip: u8, rest: &[u8]| [&[0; 40 + 20 + 2], &[strip][..], rest, &[0]].concat();
        let mut file = [&b"DIRC\0\0\0\x04"[..], &3001u32.to_be_bytes()].concat();
        file.extend(entry(0, &[b'a'; 100_000]));
        (0..3000).for_each(|_| file.extend(entry(0, b"a")));
        file.extend([0; 20]);
        assert!(Index::parse(file, 20).is_none());

        let words = |run: u64| (run << 1 | 1).to_be_bytes();
        let map = |bits: u32, run| [&bits.to_be_bytes()[..], &[0, 0, 0, 1], &words(run), &[0; 4]].concat();
        let decode = |b: &[u8], n| bitmap(&mut Input { b, at: 0 }, n);
        assert_eq!(decode(&map(100, 2), 100), Some(vec![!0; 2]));
        assert_eq!(decode(&map(128, 2), 100), Some(vec![!0; 2]));
        assert_eq!(decode(&map(u32::MAX, u32::MAX as u64 / 64), 100), None);
    }
}
