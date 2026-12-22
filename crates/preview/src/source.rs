//! Reading files without ever waiting for one that has nothing to say.
use fzr_core::Cancel;
use memchr::memchr;
use rustix::fs::OFlags;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Tells versions of a file apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ident {
    place: (u64, u64),
    size: u64,
    changed: [(i64, i64); 2],
}

impl Ident {
    pub fn new(m: &Metadata) -> Self {
        Ident {
            place: (m.dev(), m.ino()),
            size: m.size(),
            changed: [(m.mtime(), m.mtime_nsec()), (m.ctime(), m.ctime_nsec())],
        }
    }

    /// Whether the last change is so fresh that another might follow within
    /// the same tick of the file system's clock and go unnoticed.
    pub fn is_fresh(&self) -> bool {
        let (secs, nanos) = self.changed[1];
        let then = UNIX_EPOCH + Duration::new(secs.max(0) as u64, nanos as u32);
        SystemTime::now().duration_since(then).is_ok_and(|d| d < Duration::from_millis(50))
    }
}

/// Bytes at offsets: a file, or text converted from another encoding.
pub(crate) enum Source {
    File(File),
    Memory(Vec<u8>),
}

impl Source {
    /// Opens a file known to be a regular one. Should it have become a pipe
    /// since, or be one in all but name like some files in /proc, neither
    /// opening nor reading it waits for data.
    pub fn open(path: &Path) -> io::Result<(File, Metadata)> {
        let flags = OFlags::NONBLOCK | OFlags::NOCTTY;
        let file = OpenOptions::new().read(true).custom_flags(flags.bits() as i32).open(path)?;
        let meta = file.metadata()?;
        Ok((file, meta))
    }

    /// Appends up to `max` bytes from `offset` on. 0 means the end.
    pub fn read(&self, offset: u64, max: usize, out: &mut Vec<u8>) -> io::Result<usize> {
        match self {
            Source::Memory(bytes) => {
                let start = (offset as usize).min(bytes.len());
                let end = (start + max).min(bytes.len());
                out.extend_from_slice(&bytes[start..end]);
                Ok(end - start)
            }
            Source::File(file) => {
                let at = out.len();
                out.resize(at + max, 0);
                let n = loop {
                    match file.read_at(&mut out[at..], offset) {
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        r => break r,
                    }
                };
                out.truncate(at + *n.as_ref().unwrap_or(&0));
                n
            }
        }
    }
}

/// Only this much is returned of longer lines.
pub(crate) const LONG: usize = 16 << 10;
const FIRST_BLOCK: usize = 32 << 10;
const BLOCK: usize = 256 << 10;

/// Walks through the lines of a source.
pub(crate) struct Lines<'a> {
    source: &'a Source,
    cancel: &'a Cancel,
    buf: Vec<u8>,
    /// Offset in the source of `buf[0]`.
    base: u64,
    pos: usize,
    ended: bool,
    /// How many more bytes may be read.
    budget: u64,
    /// Size of the source, as far as it is known.
    size: u64,
    /// The start of a line that is too long for `buf`.
    long: Vec<u8>,
}

pub(crate) enum Next {
    /// Look at it with `Lines::bytes`. `hidden` bytes at its end are left out.
    Line { at: At, hidden: u64 },
    /// The source has no more lines.
    End,
    /// The budget is spent, or the work was cancelled.
    Stopped,
}

pub(crate) enum At {
    Buffer(Range<usize>),
    Long,
}

impl<'a> Lines<'a> {
    /// Starts at `offset`, which must be the start of a line. `head`, if not
    /// empty, is what the source holds there.
    pub fn new(
        source: &'a Source,
        offset: u64,
        head: Vec<u8>,
        budget: u64,
        size: u64,
        cancel: &'a Cancel,
    ) -> Self {
        let long = Vec::new();
        Lines { source, cancel, buf: head, base: offset, pos: 0, ended: false, budget, size, long }
    }

    /// Offset of the next line.
    pub fn offset(&self) -> u64 {
        self.base + self.pos as u64
    }

    pub fn bytes(&self, at: &At) -> &[u8] {
        match at {
            At::Buffer(range) => &self.buf[range.clone()],
            At::Long => &self.long,
        }
    }

    pub fn next(&mut self) -> io::Result<Next> {
        let mut scanned = self.pos;
        loop {
            if let Some(n) = memchr(b'\n', &self.buf[scanned..]) {
                let end = scanned + n;
                let shown = end.min(self.pos + LONG);
                let at = At::Buffer(self.pos..shown);
                self.pos = end + 1;
                return Ok(Next::Line { at, hidden: (end - shown) as u64 });
            }
            if self.ended {
                let at = At::Buffer(self.pos..self.buf.len());
                let empty = self.pos == self.buf.len();
                self.pos = self.buf.len();
                return Ok(if empty { Next::End } else { Next::Line { at, hidden: 0 } });
            }
            if self.buf.len() - self.pos >= LONG {
                return self.long();
            }
            scanned = self.buf.len() - self.pos;
            if !self.fill()? {
                return Ok(Next::Stopped);
            }
        }
    }

    /// Reads on, dropping the lines already taken.
    fn fill(&mut self) -> io::Result<bool> {
        if self.budget == 0 || self.cancel.is_cancelled() {
            return Ok(false);
        }
        self.buf.drain(..self.pos);
        self.base += self.pos as u64;
        self.pos = 0;
        let block = if self.buf.is_empty() && self.base == 0 { FIRST_BLOCK } else { BLOCK };
        let n = self.source.read(self.base + self.buf.len() as u64, block, &mut self.buf)?;
        self.budget = self.budget.saturating_sub(n as u64);
        self.ended = n == 0;
        Ok(true)
    }

    /// Takes the start of the line at `pos` and skips to the next.
    fn long(&mut self) -> io::Result<Next> {
        self.long.clear();
        self.long.extend_from_slice(&self.buf[self.pos..self.pos + LONG]);
        self.pos += LONG;
        let mut hidden = 0;
        loop {
            if let Some(n) = memchr(b'\n', &self.buf[self.pos..]) {
                self.pos += n + 1;
                hidden += n as u64;
                break;
            }
            hidden += (self.buf.len() - self.pos) as u64;
            self.pos = self.buf.len();
            if self.ended {
                break;
            }
            if !self.fill()? {
                // This line is still worth returning. Most likely it is all
                // there is: files of one line are what gets this far.
                hidden += self.size.saturating_sub(self.offset());
                break;
            }
        }
        Ok(Next::Line { at: At::Long, hidden })
    }
}
