//! File contents, packed so that a search reads memory front to back.
//!
//! Files are read into *units* of about 1 MB: many small files back to back,
//! or one piece of a large file. A unit is also what one search task covers.
use fzr_core::{Cancel, PAD};
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cells::Cells;

const UNIT: usize = 1 << 20;
/// Files from this size get units of their own.
const BIG: usize = UNIT / 2;
/// Longer lines are searched in pieces, which bounds the size of a unit.
const MAX_LINE: usize = 256 << 20;
/// A NUL byte this early makes a file binary; after a later one the rest of
/// the file is ignored. ripgrep's first read has the same size.
const BINARY_PREFIX: usize = 64 << 10;

/// Identifies one version of a file's contents: a hash of size, times and
/// inode. There is one for every file, so it is kept small.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp(u64);

impl Stamp {
    /// Nothing to search: missing, unreadable or not a regular file.
    pub const NONE: Stamp = Stamp(0);
    /// The file changed so recently that another change could leave the same
    /// time stamps, so the contents must be read again to be sure.
    const RACY: u64 = 1;

    /// The stamp, and the size of the file.
    fn of(path: &[u8], follow: bool) -> (Stamp, u64) {
        let path = Path::new(OsStr::from_bytes(path));
        let meta = if follow { path.metadata() } else { path.symlink_metadata() };
        meta.map_or((Stamp::NONE, 0), |m| (Stamp::from_meta(&m), m.size()))
    }

    fn from_meta(m: &std::fs::Metadata) -> Stamp {
        if !m.is_file() {
            return Stamp::NONE;
        }
        let nanos = |s: i64, n: i64| s.wrapping_mul(1_000_000_000).wrapping_add(n);
        let (mtime, ctime) = (nanos(m.mtime(), m.mtime_nsec()), nanos(m.ctime(), m.ctime_nsec()));
        // Each step is a bijection of the state, so that a change of a single
        // field cannot cancel out.
        let mix = |h: u64, v: u64| {
            let h = (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            (h ^ h >> 32).wrapping_mul(0xd6e8_feb8_6659_fd93) ^ h >> 29
        };
        let hash = [m.size(), mtime as u64, ctime as u64, m.ino()].into_iter().fold(1, mix);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i64);
        // Clocks behind time stamps tick every 1 to 10 ms, or in whole
        // seconds on old file systems.
        let tick = if m.ctime_nsec() == 0 { 2_000_000_000 } else { 20_000_000 };
        let racy = now.wrapping_sub(ctime).unsigned_abs() < tick;
        // The second bit keeps it apart from `NONE`.
        Stamp(hash & !Self::RACY | 2 | racy as u64)
    }

    /// Whether contents read under `self` are certainly still current.
    pub fn still(&self, now: &Stamp) -> bool {
        self.0 & Self::RACY == 0 && self.same_file(now)
    }

    fn same_file(&self, o: &Stamp) -> bool {
        self.0 & !Self::RACY == o.0 & !Self::RACY
    }
}

/// Memory shared by all units. Text may use most of it; the rest is kept for
/// the indexes of files whose text did not fit.
pub struct Budget {
    text: usize,
    total: usize,
    used: AtomicUsize,
}

impl Budget {
    pub fn new(total: usize) -> Budget {
        Budget { text: total - total / 8, total, used: AtomicUsize::new(0) }
    }
    #[allow(deprecated)] // Its new name, `try_update`, is not in Rust 1.89.
    fn take(&self, n: usize, limit: usize) -> bool {
        let add = |used: usize| used.checked_add(n).filter(|&u| u <= limit);
        self.used.fetch_update(Ordering::Relaxed, Ordering::Relaxed, add).is_ok()
    }
    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }
}

/// A file, or a piece of one, inside a unit. Consists of whole lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part {
    /// Position in the slot's file list.
    pub file: u32,
    pub start: u32,
    /// Length including the final newline.
    pub len: u32,
    /// Number of the first line; above 1 in later pieces of a large file.
    pub first_line: u32,
    raw: Raw,
}

/// The bytes of a file that a part was made from. They may lack the part's
/// last newline.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Raw {
    offset: u64,
    len: u32,
    encoding: Encoding,
}

impl Part {
    pub fn end(&self) -> usize {
        (self.start + self.len) as usize
    }
}

pub struct Unit {
    /// Unique within the session, and dense.
    pub id: usize,
    pub len: usize,
    pub parts: Box<[Part]>,
    /// The text followed by [`PAD`] bytes, unless it did not fit the budget.
    pub text: Option<Box<[u8]>>,
    /// Present if the text is not and the budget had room for it.
    pub cells: Option<Cells>,
    /// Contains `ſ` or the Kelvin sign, which are other cases of `s` and `k`.
    pub odd_case: bool,
    charged: usize,
    budget: Arc<Budget>,
}

impl Drop for Unit {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.charged, Ordering::Relaxed);
    }
}

impl Unit {
    /// The part holding text position `at`.
    pub fn part_at(&self, at: usize) -> usize {
        self.parts.partition_point(|p| p.start as usize <= at) - 1
    }

    /// Whether both are known to hold the same text of the same files.
    pub fn same(&self, o: &Unit) -> bool {
        self.parts == o.parts && self.text.is_some() && self.text == o.text
    }

    /// Reads the wanted parts into `buf`, laid out as they were in `text`;
    /// the rest of `buf` is unspecified. False if a file has changed.
    pub fn reread(
        &self,
        source: &Source,
        stamps: &[Stamp],
        wanted: &dyn Fn(usize) -> bool,
        buf: &mut Vec<u8>,
    ) -> bool {
        if buf.len() < self.len + PAD {
            buf.resize(self.len + PAD, 0);
        }
        self.parts.iter().enumerate().filter(|(i, _)| wanted(*i)).all(|(_, p)| {
            let text = &mut buf[p.start as usize..p.end()];
            let mut read = || -> io::Result<bool> {
                let file = source.open(p.file)?;
                let same = stamps[p.file as usize].same_file(&Stamp::from_meta(&file.metadata()?));
                let Raw { offset, len, encoding } = p.raw;
                if encoding == Encoding::Utf8 {
                    file.read_exact_at(&mut text[..len as usize], offset)?;
                } else {
                    let mut raw = vec![0; len as usize];
                    file.read_exact_at(&mut raw, offset)?;
                    // What follows a NUL character is not in the part.
                    let decoded = encoding.decode(&raw);
                    let n = decoded.len().min(text.len());
                    text[..n].copy_from_slice(&decoded[..n]);
                }
                *text.last_mut().unwrap() = b'\n';
                Ok(same)
            };
            read().unwrap_or(false)
        })
    }
}

/// Where a slot's files come from.
pub trait Paths: Sync {
    /// None if the file is no longer listed.
    fn path(&self, file: u32) -> Option<&[u8]>;
}

pub struct Source<'a> {
    pub paths: &'a dyn Paths,
    pub follow: bool,
}

impl Source<'_> {
    pub fn stamp(&self, file: u32) -> Stamp {
        self.stat(file).0
    }

    fn stat(&self, file: u32) -> (Stamp, u64) {
        self.paths.path(file).map_or((Stamp::NONE, 0), |p| Stamp::of(p, self.follow))
    }

    fn open(&self, file: u32) -> io::Result<File> {
        let path = self.paths.path(file).ok_or(io::ErrorKind::NotFound)?;
        // Should the path have become a pipe or a terminal by now, opening it
        // must neither wait nor take it over.
        let nofollow = if self.follow { 0 } else { libc::O_NOFOLLOW };
        File::options()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY | nofollow)
            .open(OsStr::from_bytes(path))
    }
}

/// Packs files into units.
pub struct Loader<'a> {
    source: Source<'a>,
    budget: &'a Arc<Budget>,
    next_id: &'a AtomicUsize,
    cancel: &'a Cancel,
    text: Vec<u8>,
    parts: Vec<Part>,
    units: Vec<Arc<Unit>>,
}

impl<'a> Loader<'a> {
    pub fn new(
        source: Source<'a>,
        budget: &'a Arc<Budget>,
        next_id: &'a AtomicUsize,
        cancel: &'a Cancel,
    ) -> Self {
        Loader {
            source,
            budget,
            next_id,
            cancel,
            text: Vec::new(),
            parts: Vec::new(),
            units: Vec::new(),
        }
    }

    /// Loads one file. Files that cannot be read count as empty.
    pub fn add(&mut self, file: u32) -> Stamp {
        // Taken before reading, so that a change while reading shows up as a
        // difference later.
        let (stamp, size) = self.source.stat(file);
        if stamp != Stamp::NONE {
            let _ = self.read(file, size as usize);
        }
        stamp
    }

    /// The units, or None if cancelled.
    pub fn finish(mut self) -> Option<Vec<Arc<Unit>>> {
        self.flush();
        (!self.cancel.is_cancelled()).then_some(self.units)
    }

    fn read(&mut self, file: u32, size: usize) -> io::Result<()> {
        let mut f = self.source.open(file)?;
        if size >= BIG {
            return self.read_big(file, &mut f);
        }
        let start = self.text.len();
        self.text.reserve(if start == 0 { UNIT + PAD } else { size + PAD + 1 });
        // Special files such as those in /proc claim to be empty.
        let limit = if size == 0 { BIG } else { size };
        if let Err(e) = f.take(limit as u64).read_to_end(&mut self.text) {
            self.text.truncate(start);
            return Err(e);
        }
        let (encoding, bom) = Encoding::detect(&self.text[start..]);
        self.text.drain(start..start + bom);
        let (len, _) = self.decode(start, encoding, true);
        self.push(file, start, 1, Raw { offset: bom as u64, len, encoding });
        if self.text.len() >= UNIT {
            self.flush();
        }
        Ok(())
    }

    /// Loads a file in pieces that end at line ends.
    fn read_big(&mut self, file: u32, f: &mut File) -> io::Result<()> {
        self.flush();
        let mut start = [0; 3];
        let n = f.read(&mut start)?;
        let (encoding, bom) = Encoding::detect(&start[..n]);
        self.text.extend_from_slice(&start[bom..n]);
        let (mut line, mut offset) = (1u32, bom as u64);
        let (mut head, mut end) = (true, false);
        while !end && !self.cancel.is_cancelled() {
            // `text` holds the unfinished last line of the previous piece.
            let cut = loop {
                let want = UNIT.max(self.text.len());
                self.text.reserve(want + PAD + 1);
                let read = f.take(want as u64).read_to_end(&mut self.text);
                end = !matches!(read, Ok(n) if n == want);
                if end {
                    break self.text.len();
                }
                if let Some(p) = encoding.last_line_end(&self.text) {
                    break p;
                }
                // Nothing after it counts. Disk images may have gigabytes of
                // them and no line end.
                if encoding.has_nul(&self.text) {
                    break self.text.len();
                }
                if self.text.len() >= MAX_LINE {
                    break self.text.len() & !1;
                }
            };
            // Of what makes a file binary, the first piece may have only the
            // lines before.
            let prefix = &self.text[..self.text.len().min(BINARY_PREFIX)];
            if head && encoding == Encoding::Utf8 && encoding.has_nul(prefix) {
                break;
            }
            let rest = self.text[cut..].to_vec();
            self.text.truncate(cut);
            let (len, nul) = self.decode(0, encoding, head);
            let lines = memchr::memchr_iter(b'\n', &self.text).count();
            self.push(file, 0, line, Raw { offset, len, encoding });
            self.flush();
            line = line.saturating_add(lines as u32);
            offset += cut as u64;
            head = false;
            end |= nul;
            self.text.extend_from_slice(&rest);
        }
        self.text.clear();
        Ok(())
    }

    /// Turns `text[start..]` into the text to search. Returns how many of its
    /// bytes that came from, and whether a NUL character ended it. `head` says
    /// that the file begins at `start`.
    fn decode(&mut self, start: usize, encoding: Encoding, head: bool) -> (u32, bool) {
        let mut raw = self.text.len() - start;
        if encoding != Encoding::Utf8 {
            let decoded = encoding.decode(&self.text[start..]);
            self.text.truncate(start);
            self.text.extend_from_slice(&decoded);
        }
        let nul = cut_at_nul(&mut self.text, start, head);
        if encoding == Encoding::Utf8 {
            raw = self.text.len() - start;
        }
        (raw as u32, nul)
    }

    /// Makes `text[start..]` a part.
    fn push(&mut self, file: u32, start: usize, first_line: u32, raw: Raw) {
        if self.text.len() == start {
            return;
        }
        if self.text.last() != Some(&b'\n') {
            self.text.push(b'\n');
        }
        let len = (self.text.len() - start) as u32;
        self.parts.push(Part { file, start: start as u32, len, first_line, raw });
    }

    /// Turns the text collected so far into a unit.
    fn flush(&mut self) {
        if self.parts.is_empty() {
            return self.text.clear();
        }
        let len = self.text.len();
        self.text.resize(len + PAD, 0);
        let parts: Box<[Part]> = std::mem::take(&mut self.parts).into();
        let text = &self.text[..len];
        let has = |s: &str| memchr::memmem::find(text, s.as_bytes()).is_some();
        let odd_case = has("\u{17f}") || has("\u{212a}");
        let (budget, mut charged) = (self.budget, 0);
        let mut charge = |n, limit| {
            let ok = budget.take(n, limit);
            charged += if ok { n } else { 0 };
            ok
        };
        let keep = charge(len + PAD, budget.text);
        let cells = (!keep && charge(Cells::BYTES, budget.total)).then(|| Cells::new(text, &parts));
        let text = keep.then(|| std::mem::take(&mut self.text).into_boxed_slice());
        self.text.clear();
        self.units.push(Arc::new(Unit {
            id: self.next_id.fetch_add(1, Ordering::Relaxed),
            len,
            parts,
            text,
            cells,
            odd_case,
            charged,
            budget: budget.clone(),
        }));
    }
}

/// How a file's text is stored.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Encoding {
    /// Or anything else that has ASCII as a subset.
    Utf8,
    Utf16Le,
    Utf16Be,
}

impl Encoding {
    /// The encoding of a file by its first bytes, and how many of these are a
    /// byte order mark.
    fn detect(head: &[u8]) -> (Encoding, usize) {
        match head {
            [0xef, 0xbb, 0xbf, ..] => (Encoding::Utf8, 3),
            [0xff, 0xfe, ..] => (Encoding::Utf16Le, 2),
            [0xfe, 0xff, ..] => (Encoding::Utf16Be, 2),
            _ => (Encoding::Utf8, 0),
        }
    }

    fn utf16(self, b: &[u8]) -> u16 {
        let b = [b[0], b[1]];
        if self == Encoding::Utf16Be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }
    }

    /// UTF-16 text as UTF-8.
    fn decode(self, text: &[u8]) -> Vec<u8> {
        let units = text.chunks_exact(2).map(|b| self.utf16(b));
        let mut out = String::with_capacity(text.len() / 2);
        out.extend(char::decode_utf16(units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)));
        out.into_bytes()
    }

    /// Whether undecoded `text` has a NUL character.
    fn has_nul(self, text: &[u8]) -> bool {
        if self == Encoding::Utf8 {
            return memchr::memchr(0, text).is_some();
        }
        text.chunks_exact(2).any(|b| b == [0, 0])
    }

    /// Where the last complete line of undecoded `text` ends.
    fn last_line_end(self, text: &[u8]) -> Option<usize> {
        if self == Encoding::Utf8 {
            return Some(memchr::memrchr(b'\n', text)? + 1);
        }
        let last = text.chunks_exact(2).rposition(|b| self.utf16(b) == b'\n' as u16)?;
        Some((last + 1) * 2)
    }
}

/// Drops what a NUL byte in `text[start..]` makes unsearchable. True if there
/// was one.
fn cut_at_nul(text: &mut Vec<u8>, start: usize, head: bool) -> bool {
    let Some(nul) = memchr::memchr(0, &text[start..]) else { return false };
    let keep = match memchr::memrchr(b'\n', &text[start..start + nul]) {
        Some(p) if !head || nul >= BINARY_PREFIX => p + 1,
        _ => 0,
    };
    text.truncate(start + keep);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    struct One(std::path::PathBuf);
    impl Paths for One {
        fn path(&self, _: u32) -> Option<&[u8]> {
            Some(self.0.as_os_str().as_bytes())
        }
    }

    /// Files without a line end are read whole before they are searched, but
    /// not to find out that they are binary.
    #[test]
    fn a_disk_image_is_not_read_to_its_end() {
        let one = One(std::env::temp_dir().join(format!("fzr-grep-image-{}", std::process::id())));
        let source = || Source { paths: &one, follow: false };
        let (budget, ids, cancel) = (Arc::new(Budget::new(0)), AtomicUsize::new(0), Cancel::new());
        for start in [&b""[..], b"\xff\xfe", b"\xfe\xffx"] {
            std::fs::write(&one.0, start).unwrap();
            // Takes no space on disk.
            File::options().write(true).open(&one.0).unwrap().set_len(64 << 20).unwrap();
            let mut loader = Loader::new(source(), &budget, &ids, &cancel);
            assert_ne!(loader.add(0), Stamp::NONE);
            assert!(loader.text.capacity() < 4 * UNIT, "{start:?}: {}", loader.text.capacity());
            assert!(loader.finish().unwrap().is_empty());
        }
        std::fs::remove_file(&one.0).unwrap();
    }
}
