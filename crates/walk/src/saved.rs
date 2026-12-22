//! Lists saved between runs. A file holds the seed for one set of options and
//! roots:
//!
//! - a header of 16 words: magic number, version, length of the whole file,
//!   number of items, then length and hash of each section, then the hash of
//!   the words before;
//! - the sections: the options and roots it is for, directories, state of git
//!   indexes, blocks, and directory paths;
//! - the blocks: names of the items, each after its length. A block becomes
//!   one chunk.
//!
//! Numbers are in the machine's byte order; elsewhere the magic number does
//! not fit. Nothing is used whose hash is wrong. Files are replaced whole, so
//! readers never see one half written.
use crate::hash::{hash, mix};
use crate::roots::Root;
use crate::seed::{CHUNK_TEXT, Publisher, Seed, SeedDir, Text};
use crate::walk::Record;
use crate::WalkOptions;
use fzr_core::{Chunk, Pool};
use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, SystemTime};

const MAGIC: u64 = u64::from_ne_bytes(*b"fzrlist\n");
/// Changes with the format, `hash`, and the meaning of any stored value.
const VERSION: u64 = 1;
const HEADER: usize = 16;
const PREFIX: &str = "list-";
const TEMPORARY: &str = "new-";

/// Longer lists are not saved.
const MAX_FILE: u64 = 256 << 20;
/// Limit for all lists together; the least recently used go first.
const MAX_TOTAL: u64 = 512 << 20;

/// Items per block at most.
const BLOCK_ITEMS: usize = 8192;
/// Unit of parallel reading and hashing.
const PIECE: usize = 1 << 20;

/// The user's cache directory for fzr.
pub fn cache_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from).filter(|p| p.is_absolute());
    let base = var("XDG_CACHE_HOME").or_else(|| {
        let sub = if cfg!(target_vendor = "apple") { "Library/Caches" } else { ".cache" };
        Some(var("HOME")?.join(sub))
    });
    Some(base?.join("fzr"))
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Block {
    /// Place in the file.
    offset: u64,
    hash: u64,
    len: u32,
    first_item: u32,
    items: u32,
    /// Length of the items' text.
    text: u32,
}

/// Types without padding for which any bytes are a value.
///
/// # Safety
/// As the description says.
unsafe trait Plain: Copy + Default {}
// SAFETY: integers, and structs of integers whose sizes add up.
unsafe impl Plain for u8 {}
// SAFETY: as above.
unsafe impl Plain for u64 {}
// SAFETY: as above.
unsafe impl Plain for [u64; 2] {}
// SAFETY: as above; the size is checked below.
unsafe impl Plain for SeedDir {}
// SAFETY: as above.
unsafe impl Plain for Block {}
const _: () = assert!(size_of::<SeedDir>() == 2 * 8 + 8 * 4 && size_of::<Block>() == 2 * 8 + 4 * 4);

fn bytes<T: Plain>(v: &[T]) -> &[u8] {
    // SAFETY: `Plain` types have no padding, so all bytes are initialised.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

fn bytes_mut<T: Plain>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as in `bytes`, and any bytes written are valid values.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), size_of_val(v)) }
}

fn section_hash(b: &[u8]) -> u64 {
    b.chunks(PIECE).fold(b.len() as u64, |h, p| mix(h, hash(p)))
}

/// Where the list for some options and roots is kept.
pub struct Place {
    dir: PathBuf,
    file: PathBuf,
    /// All that the list depends on besides the file system's contents.
    key: Vec<u8>,
}

impl Place {
    pub fn new(dir: &Path, opts: &WalkOptions, roots: &[Root]) -> Place {
        let WalkOptions { roots: _, files, dirs, hidden, follow, ignore_files, skip, cache: _, threads: _ } = opts;
        let mut key: Vec<u8> = [files, dirs, hidden, follow, ignore_files].map(|&b| b as u8).into();
        let mut add = |b: &[u8]| {
            key.extend_from_slice(&(b.len() as u64).to_ne_bytes());
            key.extend_from_slice(b);
        };
        // Who may read what.
        add(&rustix::process::geteuid().as_raw().to_ne_bytes());
        add(&rustix::process::getegid().as_raw().to_ne_bytes());
        for g in rustix::process::getgroups().unwrap_or_default() {
            add(&g.as_raw().to_ne_bytes());
        }
        add(b"skip");
        skip.iter().for_each(|s| add(s.as_bytes()));
        add(b"roots");
        for r in roots {
            add(&r.print);
            add(&r.real);
        }
        let file = dir.join(format!("{PREFIX}{:016x}", hash(&key)));
        Place { dir: dir.into(), file, key }
    }

    /// Reads the saved list and publishes its items. None if there is no
    /// usable one, in which case nothing was published.
    pub fn load(&self, roots: &[Root], publish: &Publisher) -> Option<Seed> {
        let flags = libc::O_NOFOLLOW | libc::O_NONBLOCK;
        let file = OpenOptions::new().read(true).custom_flags(flags).open(&self.file).ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.uid() != rustix::process::geteuid().as_raw() || meta.len() > MAX_FILE {
            return None;
        }
        let mut head = [0u64; HEADER];
        file.read_exact_at(bytes_mut(&mut head), 0).ok()?;
        let [magic, version, len, items, ..] = head;
        let ok = magic == MAGIC
            && version == VERSION
            && len == meta.len()
            && head[HEADER - 1] == hash(bytes(&head[..HEADER - 1]));
        if !ok {
            return None;
        }
        let mut at = size_of_val(&head) as u64;
        let mut sections = [(0, 0, 0); 5];
        for (section, h) in sections.iter_mut().zip(head[4..14].chunks(2)) {
            *section = (at, h[0] as usize, h[1]);
            at = at.checked_add(h[0])?.checked_next_multiple_of(8)?;
            if at > len {
                return None;
            }
        }
        let [key, dirs, indexes, blocks, paths] = sections;
        if key.1 != self.key.len() || read_section::<u8>(&file, key, publish.pool)? != self.key {
            return None;
        }
        let mut seed = Seed {
            dirs: read_section(&file, dirs, publish.pool)?,
            paths: read_section(&file, paths, publish.pool)?,
            chunks: Vec::new(),
            indexes: read_section(&file, indexes, publish.pool)?,
        };
        let blocks: Vec<Block> = read_section(&file, blocks, publish.pool)?;
        if !is_sound(&seed, &blocks, items, len, roots) {
            return None;
        }
        // Recently used lists are the last to be deleted.
        let _ = file.set_modified(SystemTime::now());
        let chunks = publish.in_order(blocks.len(), |i| expand(&file, &blocks[i], &seed));
        seed.chunks = blocks.iter().map(|b| b.first_item).zip(chunks).collect();
        Some(seed)
    }

    /// Saves the list that a walk recorded.
    pub fn save(
        &self,
        seed: &Seed,
        records: &[Record],
        indexes: &[[u64; 2]],
        roots: usize,
        pool: &Pool,
    ) -> io::Result<()> {
        let too_large = || io::Error::from(ErrorKind::FileTooLarge);
        let (mut dirs, paths, pieces) = collect(seed, records, roots).ok_or_else(too_large)?;
        let groups = group(pieces);
        let encoded: Vec<Mutex<Encoded>> = groups.iter().map(|_| Mutex::default()).collect();
        pool.run(groups.len(), |_, i| *encoded[i].lock().unwrap() = encode(&groups[i]));

        let sizes = [self.key.len(), size_of_val(&dirs[..]), size_of_val(indexes), 0, paths.len()];
        let meta: usize = sizes.iter().map(|n| n.next_multiple_of(8)).sum();
        let mut offset = (HEADER * 8 + meta + groups.len() * size_of::<Block>()) as u64;
        let mut blocks = Vec::with_capacity(groups.len());
        let mut data = Vec::with_capacity(groups.len());
        let mut items = 0u32;
        for (group, e) in groups.iter().zip(encoded) {
            let e = e.into_inner().unwrap();
            let first_item = items;
            for (piece, alive) in group.iter().zip(&e.alive) {
                dirs[piece.dir as usize].items += alive;
                items = items.checked_add(*alive).ok_or_else(too_large)?;
            }
            if items == first_item {
                continue;
            }
            let len = e.data.len() as u32;
            blocks.push(Block { offset, hash: e.hash, len, first_item, items: items - first_item, text: e.text });
            data.push(e.data);
            offset += len as u64;
        }
        // Empty blocks were left out after their place was counted.
        let gap = ((groups.len() - blocks.len()) * size_of::<Block>()) as u64;
        blocks.iter_mut().for_each(|b| b.offset -= gap);
        let len = offset - gap;
        if len > MAX_FILE {
            return Err(too_large());
        }
        let mut first = 0;
        for d in &mut dirs {
            d.first_item = first;
            first += d.items;
        }

        let sections = [&self.key[..], bytes(&dirs), bytes(indexes), bytes(&blocks), &paths];
        let mut head = [0u64; HEADER];
        head[..4].copy_from_slice(&[MAGIC, VERSION, len, items as u64]);
        for (h, s) in head[4..14].chunks_mut(2).zip(sections) {
            h.copy_from_slice(&[s.len() as u64, section_hash(s)]);
        }
        head[HEADER - 1] = hash(bytes(&head[..HEADER - 1]));
        let mut parts = vec![bytes(&head)];
        for s in sections {
            parts.push(s);
            parts.push(&[0; 8][..s.len().next_multiple_of(8) - s.len()]);
        }
        parts.extend(data.iter().map(|d| &d[..]));
        self.write(&parts, pool)?;
        self.tidy();
        Ok(())
    }

    /// Writes the file under another name first.
    fn write(&self, parts: &[&[u8]], pool: &Pool) -> io::Result<()> {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        make_dir(&self.dir)?;
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let temporary = self.dir.join(format!("{TEMPORARY}{}-{n}", std::process::id()));
        let _ = fs::remove_file(&temporary);
        let file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&temporary)?;
        let mut places = vec![0];
        parts.iter().for_each(|p| places.push(places[places.len() - 1] + p.len() as u64));
        let error = Mutex::new(None);
        pool.run(parts.len(), |_, i| {
            if let Err(e) = file.write_all_at(parts[i], places[i]) {
                *error.lock().unwrap() = Some(e);
            }
        });
        let result = match error.into_inner().unwrap() {
            Some(e) => Err(e),
            None => fs::rename(&temporary, &self.file),
        };
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result
    }

    /// Deletes the oldest lists beyond the size limit, and what interrupted
    /// runs left behind.
    fn tidy(&self) {
        let Ok(entries) = fs::read_dir(&self.dir) else { return };
        let mut lists = Vec::new();
        for e in entries.flatten() {
            let (name, Ok(meta)) = (e.file_name(), e.metadata()) else { continue };
            let Ok(modified) = meta.modified() else { continue };
            if name.as_bytes().starts_with(PREFIX.as_bytes()) {
                lists.push((modified, meta.len(), e.path()));
            } else if name.as_bytes().starts_with(TEMPORARY.as_bytes())
                && modified.elapsed().is_ok_and(|t| t > Duration::from_secs(3600))
            {
                let _ = fs::remove_file(e.path());
            }
        }
        for path in surplus(lists, MAX_TOTAL) {
            if path != self.file {
                let _ = fs::remove_file(path);
            }
        }
    }
}

/// Which lists to delete so that the rest is within `limit`.
fn surplus(mut lists: Vec<(SystemTime, u64, PathBuf)>, limit: u64) -> Vec<PathBuf> {
    lists.sort_by_key(|l| std::cmp::Reverse(l.0));
    let mut total = 0;
    lists.retain(|l| {
        total += l.1;
        total > limit
    });
    lists.into_iter().map(|l| l.2).collect()
}

/// Creates the cache directory for the user alone. Refuses one that belongs to
/// somebody else, as it does under `sudo` with the user's `HOME`.
fn make_dir(dir: &Path) -> io::Result<()> {
    DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    let meta = fs::metadata(dir)?;
    if meta.uid() != rustix::process::geteuid().as_raw() {
        return Err(ErrorKind::PermissionDenied.into());
    }
    if meta.mode() & 0o077 != 0 {
        fs::set_permissions(dir, Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Reads a section, given its place, length and hash.
fn read_section<T: Plain>(file: &File, (at, len, want): (u64, usize, u64), pool: &Pool) -> Option<Vec<T>> {
    if len % size_of::<T>() != 0 {
        return None;
    }
    let mut out = vec![T::default(); len / size_of::<T>()];
    let pieces: Vec<Mutex<(&mut [u8], u64)>> =
        bytes_mut(&mut out).chunks_mut(PIECE).map(|p| Mutex::new((p, 0))).collect();
    let failed = AtomicBool::new(false);
    pool.run(pieces.len(), |_, i| {
        let (piece, h) = &mut *pieces[i].lock().unwrap();
        match file.read_exact_at(piece, at + (i * PIECE) as u64) {
            Ok(()) => *h = hash(piece),
            Err(_) => failed.store(true, Ordering::Relaxed),
        }
    });
    let got = pieces.into_iter().fold(len as u64, |h, p| mix(h, p.into_inner().unwrap().1));
    (got == want && !failed.into_inner()).then_some(out)
}

/// Whether all numbers are within bounds and the directories form trees, one
/// per root, in breadth-first order.
fn is_sound(seed: &Seed, blocks: &[Block], items: u64, file_len: u64, roots: &[Root]) -> bool {
    let dirs = &seed.dirs;
    let (mut next_item, mut next_child) = (0u64, roots.len() as u64);
    if dirs.len() < roots.len() {
        return false;
    }
    for (i, d) in dirs.iter().enumerate() {
        let path = d.path as usize..d.path as usize + d.path_len as usize;
        let ok = path.end <= seed.paths.len()
            && roots.get(i).is_none_or(|r| r.print == seed.paths[path])
            && d.first_item as u64 == next_item
            && (d.children == 0 || d.first_child as u64 == next_child && next_child > i as u64);
        next_item += d.items as u64;
        next_child += d.children as u64;
        if !ok || next_child > dirs.len() as u64 {
            return false;
        }
        if d.children > 0 && !dirs[range(d.child_range())].iter().all(|c| c.path_len > d.path_len) {
            return false;
        }
    }
    let mut first = 0;
    for b in blocks {
        let end = b.offset.checked_add(b.len as u64);
        if b.first_item as u64 != first || b.items == 0 || end.is_none_or(|e| e > file_len) {
            return false;
        }
        first += b.items as u64;
    }
    next_child == dirs.len() as u64 && next_item == items && first == items
}

fn range(r: Range<u32>) -> Range<usize> {
    r.start as usize..r.end as usize
}

/// Reads a block and puts the directories' paths before its names. None if it
/// is damaged.
fn expand(file: &File, block: &Block, seed: &Seed) -> Option<Text> {
    let mut data = vec![0; block.len as usize];
    file.read_exact_at(&mut data, block.offset).ok()?;
    if hash(&data) != block.hash {
        return None;
    }
    let mut data = &data[..];
    let mut out = Text::with_capacity(block.text as usize, block.items as usize);
    let mut n = seed.dirs.partition_point(|d| d.first_item + d.items <= block.first_item);
    let (mut item, end) = (block.first_item, block.first_item + block.items);
    while item < end {
        let dir = &seed.dirs[n];
        let path = seed.path(dir);
        for _ in item..dir.item_range().end.min(end) {
            let (&len, rest) = data.split_first()?;
            data = rest;
            let mut len = len as usize;
            if len == 255 {
                len = u16::from_ne_bytes(*data.first_chunk()?) as usize;
                data = &data[2..];
            }
            out.push(path, data.get(..len)?);
            data = &data[len..];
        }
        item = dir.item_range().end;
        n += 1;
    }
    Some(out)
}

/// Consecutive items of one directory in one chunk.
#[derive(Clone, Copy)]
struct Piece<'a> {
    chunk: &'a Chunk,
    first: u32,
    len: u32,
    dir: u32,
    /// Length of the directory's path.
    path_len: u32,
}

/// Numbers the directories a walk found breadth first and gathers their items,
/// counted only later because some may be dead. None if there is too much.
fn collect<'a>(
    seed: &'a Seed,
    records: &'a [Record],
    roots: usize,
) -> Option<(Vec<SeedDir>, Vec<u8>, Vec<Piece<'a>>)> {
    const REUSED: u32 = u32::MAX;
    const GONE: (u32, u32) = (u32::MAX - 1, 0);
    let nodes = records.iter().flat_map(|r| &r.read).map(|d| d.node as usize + 1);
    let nodes = nodes.max().unwrap_or(0).max(seed.dirs.len()).max(roots);
    // Where each directory is recorded: worker and index.
    let mut place = vec![GONE; nodes];
    for (w, r) in records.iter().enumerate() {
        for d in r.reused.iter().flat_map(|r| r.clone()) {
            place[d as usize] = (REUSED, d);
        }
        for (i, d) in r.read.iter().enumerate() {
            place[d.node as usize] = (w as u32, i as u32);
        }
    }

    let mut order: Vec<u32> = (0..roots as u32).collect();
    let mut dirs: Vec<SeedDir> = Vec::with_capacity(nodes);
    let mut paths = Vec::with_capacity(seed.paths.len());
    let mut pieces = Vec::new();
    while let Some(&node) = order.get(dirs.len()) {
        let at = dirs.len() as u32;
        let old = seed.dirs.get(node as usize);
        let (worker, i) = place[node as usize];
        let known_path = || old.map(|d| seed.path(d));
        let first_child = order.len() as u32;
        let (path, dir);
        if worker == REUSED {
            path = known_path()?;
            dir = SeedDir { items: 0, ..*old? };
            order.extend(dir.child_range());
        } else {
            // Not recorded: the walk was cancelled.
            let r = records.get(worker as usize)?;
            let d = &r.read[i as usize];
            path = d.path.as_deref().or_else(known_path)?;
            let (key, tracked, flags) = (d.key, d.tracked, d.flags);
            dir = SeedDir { key, tracked, flags, children: d.children.len() as u32, ..SeedDir::default() };
            order.extend_from_slice(&r.children[range(d.children.clone())]);
        }
        let path_len = path.len() as u32;
        dirs.push(SeedDir { path: u32::try_from(paths.len()).ok()?, path_len, first_child, ..dir });
        paths.extend_from_slice(path);

        let mut old_items = old.map_or(0..0, |d| d.item_range());
        while let Some(item) = old_items.next() {
            let k = seed.chunks.partition_point(|c| c.0 <= item) - 1;
            let end = seed.chunks.get(k + 1).map_or(u32::MAX, |c| c.0).min(old_items.end);
            if let (start, Some(chunk)) = &seed.chunks[k] {
                pieces.push(Piece { chunk, first: item - start, len: end - item, dir: at, path_len });
            }
            old_items.start = end;
        }
        if worker != REUSED {
            let r = &records[worker as usize];
            for run in &r.runs[range(r.read[i as usize].runs.clone())] {
                let chunk = &r.chunks[run.chunk as usize];
                pieces.push(Piece { chunk, first: run.first, len: run.len, dir: at, path_len });
            }
        }
    }
    Some((dirs, paths, pieces))
}

/// Divides the items into blocks of a good size for chunks.
fn group(pieces: Vec<Piece>) -> Vec<Vec<Piece>> {
    let mut groups = Vec::new();
    let mut group = Vec::new();
    let (mut items, mut text) = (0, 0);
    for mut p in pieces {
        while p.len > 0 {
            let spans = &p.chunk.items()[p.first as usize..][..p.len as usize];
            let mut n = 0;
            while n < spans.len() && items < BLOCK_ITEMS && text < CHUNK_TEXT {
                text += spans[n].len as usize;
                items += 1;
                n += 1;
            }
            if n > 0 {
                group.push(Piece { len: n as u32, ..p });
                p.first += n as u32;
                p.len -= n as u32;
            }
            if items == BLOCK_ITEMS || text >= CHUNK_TEXT {
                groups.push(std::mem::take(&mut group));
                (items, text) = (0, 0);
            }
        }
    }
    if !group.is_empty() {
        groups.push(group);
    }
    groups
}

#[derive(Default)]
struct Encoded {
    data: Vec<u8>,
    hash: u64,
    text: u32,
    /// Live items in each piece.
    alive: Vec<u32>,
}

fn encode(pieces: &[Piece]) -> Encoded {
    let mut e = Encoded::default();
    e.data.reserve(CHUNK_TEXT);
    for p in pieces {
        let all_alive = p.chunk.dead_count() == 0;
        let mut alive = 0;
        for i in p.first as usize..(p.first + p.len) as usize {
            if !all_alive && p.chunk.is_dead(i) {
                continue;
            }
            let text = p.chunk.text(i);
            let name = &text[p.path_len as usize..];
            if name.len() < 255 {
                e.data.push(name.len() as u8);
            } else {
                e.data.push(255);
                e.data.extend_from_slice(&(name.len() as u16).to_ne_bytes());
            }
            e.data.extend_from_slice(name);
            e.text += text.len() as u32;
            alive += 1;
        }
        e.alive.push(alive);
    }
    e.hash = hash(&e.data);
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_lists_go_first() {
        let list = |age: u64, len, name: &str| {
            (SystemTime::UNIX_EPOCH + Duration::from_secs(1000 - age), len, PathBuf::from(name))
        };
        let lists = vec![list(3, 40, "c"), list(1, 40, "a"), list(2, 30, "b"), list(9, 1, "d")];
        assert_eq!(surplus(lists.clone(), 200), Vec::<PathBuf>::new());
        assert_eq!(surplus(lists.clone(), 110), [PathBuf::from("d")]);
        assert_eq!(surplus(lists, 75), [PathBuf::from("c"), PathBuf::from("d")]);
    }
}
