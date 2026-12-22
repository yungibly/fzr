//! System calls: opening, reading and identifying directories.
use crate::hash::mix;
use fzr_core::Pool;
use rustix::fs::{AtFlags, CWD, FileType, Mode, OFlags, Stat};
use rustix::io::Errno;
use rustix::path::Arg;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::Read;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Duration;

#[cfg(target_os = "linux")]
use getdents as reader;
#[cfg(not(target_os = "linux"))]
use readdir as reader;

/// Tells files apart: device and inode.
pub type Id = (u64, u64);

/// What decides whether a directory (or file) is the one seen earlier and
/// unchanged since. Times are nanoseconds since the epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    pub dev: u64,
    pub ino: u64,
    pub mtime: i64,
    pub ctime: i64,
    pub size: u64,
}

impl Stamp {
    #[allow(clippy::unnecessary_cast)] // field types differ between systems
    pub fn new(st: &Stat) -> Stamp {
        let ns = |s: i64, n: i64| s.saturating_mul(1_000_000_000).saturating_add(n);
        Stamp {
            dev: st.st_dev as u64,
            ino: st.st_ino as u64,
            mtime: ns(st.st_mtime as i64, st.st_mtime_nsec as i64),
            ctime: ns(st.st_ctime as i64, st.st_ctime_nsec as i64),
            size: st.st_size as u64,
        }
    }
    pub fn id(&self) -> Id {
        (self.dev, self.ino)
    }
    /// Identifies a directory's state.
    pub fn hash(&self) -> u64 {
        [self.ino, self.mtime as u64, self.ctime as u64].into_iter().fold(self.dev, mix)
    }
    /// True if a change made after `before` could have left these times as
    /// they are.
    pub fn is_racy(&self, before: i64) -> bool {
        self.mtime.max(self.ctime) >= before
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Dir,
    Link,
    /// Anything else: files, sockets, devices.
    File,
    Unknown,
}

impl Kind {
    pub fn of(st: &Stat) -> Kind {
        match FileType::from_raw_mode(st.st_mode) {
            FileType::Directory => Kind::Dir,
            FileType::Symlink => Kind::Link,
            _ => Kind::File,
        }
    }
}

/// How much [`read_pieces`] reads at a time.
pub const PIECE: usize = 1 << 20;

fn retry<T>(mut f: impl FnMut() -> Result<T, Errno>) -> Result<T, Errno> {
    loop {
        match f() {
            Err(Errno::INTR) => {}
            r => return r,
        }
    }
}

/// Stats `path`, following a final symlink or not.
pub fn stat_at(dir: BorrowedFd, path: &CStr, follow: bool) -> Result<Stat, Errno> {
    let flags = if follow { AtFlags::empty() } else { AtFlags::SYMLINK_NOFOLLOW };
    retry(|| rustix::fs::statat(dir, path, flags))
}

pub fn stat_path(path: &Path) -> Result<Stat, Errno> {
    retry(|| rustix::fs::statat(CWD, path, AtFlags::empty()))
}

pub fn fd_stamp(fd: BorrowedFd) -> Result<Stamp, Errno> {
    retry(|| rustix::fs::fstat(fd)).map(|st| Stamp::new(&st))
}

/// Opens `path`. If the process has no descriptor left, waits for others to
/// close theirs, but only for some seconds in total.
#[allow(deprecated)] // Its new name, `try_update`, is not in Rust 1.89.
fn open_at(dir: BorrowedFd, path: impl Arg + Copy, flags: OFlags) -> Result<OwnedFd, Errno> {
    static PATIENCE: AtomicU32 = AtomicU32::new(2000);
    loop {
        match rustix::fs::openat(dir, path, flags | OFlags::RDONLY | OFlags::CLOEXEC, Mode::empty()) {
            Err(Errno::INTR) => {}
            Err(Errno::MFILE | Errno::NFILE)
                if PATIENCE.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_ok() =>
            {
                std::thread::sleep(Duration::from_millis(2));
            }
            r => return r,
        }
    }
}

/// Opens a regular file of at most `max` bytes. Never blocks on a FIFO or
/// device that happens to have the name.
pub fn open_file(dir: BorrowedFd, path: &Path, follow: bool, max: u64) -> Option<(File, Stamp)> {
    let link = if follow { OFlags::empty() } else { OFlags::NOFOLLOW };
    let fd = open_at(dir, path, OFlags::NONBLOCK | link).ok()?;
    let st = retry(|| rustix::fs::fstat(&fd)).ok()?;
    if FileType::from_raw_mode(st.st_mode) != FileType::RegularFile || st.st_size as u64 > max {
        return None;
    }
    Some((File::from(fd), Stamp::new(&st)))
}

/// Reads a whole file as [`open_file`] opens it.
pub fn read_file(dir: BorrowedFd, path: &Path, follow: bool, max: u64) -> Option<Vec<u8>> {
    let (file, stamp) = open_file(dir, path, follow, max)?;
    let mut v = Vec::with_capacity(stamp.size as usize + 1);
    file.take(max).read_to_end(&mut v).ok()?;
    Some(v)
}

/// Fills `out` from the place `at` in `file`, in parallel. Returns what `each`
/// makes of the pieces, or None if the file cannot be read or is shorter.
pub fn read_pieces<T: Send>(
    file: &File,
    at: u64,
    out: &mut [u8],
    pool: &Pool,
    each: impl Fn(&[u8]) -> T + Sync,
) -> Option<Vec<T>> {
    type Piece<'a, T> = Mutex<(&'a mut [u8], Option<T>)>;
    let pieces: Vec<Piece<T>> = out.chunks_mut(PIECE).map(|p| Mutex::new((p, None))).collect();
    pool.run(pieces.len(), |_, i| {
        let (piece, result) = &mut *pieces[i].lock().unwrap();
        *result = file.read_exact_at(piece, at + (i * PIECE) as u64).ok().map(|()| each(piece));
    });
    pieces.into_iter().map(|p| p.into_inner().unwrap().1).collect()
}

/// Whether a directory's times on this file system tell reliably that its
/// entries changed. Network and virtual file systems may lag or never change
/// them, so only well-known local ones count.
pub fn has_reliable_times(fd: BorrowedFd) -> bool {
    let Ok(fs) = retry(|| rustix::fs::fstatfs(fd)) else { return false };
    #[cfg(target_os = "linux")]
    {
        // ext, xfs, btrfs, tmpfs, overlayfs, zfs, f2fs, bcachefs.
        const LOCAL: [u32; 8] = [
            0xef53,
            0x5846_5342,
            0x9123_683e,
            0x0102_1994,
            0x794c_7630,
            0x2fc1_2fc1,
            0xf2f5_2010,
            0xca45_1a4e,
        ];
        LOCAL.contains(&(fs.f_type as u32))
    }
    #[cfg(target_vendor = "apple")]
    {
        let name = fs.f_fstypename.map(|c| c as u8);
        name.starts_with(b"apfs\0") || name.starts_with(b"hfs\0")
    }
}

/// An open directory, being read or serving as the base of relative opens.
pub struct Dir(reader::Handle);

impl AsFd for Dir {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

impl Dir {
    /// The same directory again, for reading it once. Opening `.` instead
    /// would need permission to search it, not only to read it.
    pub fn duplicate(dir: BorrowedFd) -> Result<Dir, Errno> {
        reader::Handle::new(rustix::io::fcntl_dupfd_cloexec(dir, 0)?).map(Dir)
    }
    /// Opens the directory at `path`, which may have any length.
    pub fn open(base: BorrowedFd, path: &CStr, follow: bool) -> Result<Dir, Errno> {
        match Dir::open_short(base, path, follow) {
            Err(Errno::NAMETOOLONG) => Dir::open_deep(base, path, follow),
            r => r,
        }
    }
    fn open_short(base: BorrowedFd, path: impl Arg + Copy, follow: bool) -> Result<Dir, Errno> {
        let link = if follow { OFlags::empty() } else { OFlags::NOFOLLOW };
        reader::Handle::new(open_at(base, path, OFlags::DIRECTORY | link)?).map(Dir)
    }
    fn open_deep(base: BorrowedFd, path: &CStr, follow: bool) -> Result<Dir, Errno> {
        let mut path = path.to_bytes();
        let mut dir: Option<Dir> = None;
        loop {
            // Shorter than PATH_MAX everywhere, longer than any name.
            let end = match path.get(..1000) {
                Some(head) => head.iter().rposition(|&b| b == b'/').ok_or(Errno::NAMETOOLONG)?,
                None => path.len(),
            };
            let part = CString::new(&path[..end]).map_err(|_| Errno::INVAL)?;
            let from = dir.as_ref().map_or(base, |d| d.as_fd());
            let next = Dir::open_short(from, &part, follow)?;
            dir = Some(next);
            if end == path.len() {
                return dir.ok_or(Errno::INVAL);
            }
            path = &path[end + 1..];
        }
    }
    pub fn open_path(path: &Path) -> Result<Dir, Errno> {
        Dir::open_short(CWD, path, true)
    }
}

/// Directory entries as Linux lays them out: inode (8 bytes), offset (8),
/// record length (2), type (1), then the name and a zero byte, padded to a
/// multiple of 8.
pub struct Entries {
    buf: Vec<u64>,
    len: usize,
}

const NAME: usize = 19;
/// More than any single entry needs.
const MAX_ENTRY: usize = 1100;

impl Entries {
    pub fn new() -> Entries {
        Entries { buf: vec![0; 8 << 10], len: 0 }
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    /// Appends the next entries of `dir`. False means that none are left.
    pub fn read(&mut self, dir: &mut Dir) -> Result<bool, Errno> {
        let len = self.len;
        let n = retry(|| dir.0.read(&mut self.bytes_mut()[len..]))?;
        self.len += n;
        Ok(n > 0)
    }
    /// True if `read` needs `clear` first.
    pub fn is_full(&self) -> bool {
        self.buf.len() * 8 - self.len < 2 * MAX_ENTRY
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: the u64 buffer is initialised and any bit pattern is valid
        // for both types; the length is the same number of bytes.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast(), self.buf.len() * 8) }
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: as in `bytes_mut`; `len` never exceeds the buffer.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast(), self.len) }
    }
    /// Names and types, without `.` and `..`.
    pub fn iter(&self) -> impl Iterator<Item = (&CStr, Kind)> {
        let mut rest = self.bytes();
        std::iter::from_fn(move || {
            loop {
                if rest.len() < NAME {
                    return None;
                }
                let size = u16::from_ne_bytes([rest[16], rest[17]]) as usize;
                let (rec, tail) = rest.split_at(size);
                rest = tail;
                let name = record_name(rec);
                if name.to_bytes() == b"." || name.to_bytes() == b".." {
                    continue;
                }
                let kind = match rec[18] {
                    4 => Kind::Dir,
                    10 => Kind::Link,
                    0 => Kind::Unknown,
                    _ => Kind::File,
                };
                return Some((name, kind));
            }
        })
    }
}

/// The name's terminator lies within the record's last 8 bytes; whatever
/// follows it is not initialised by the kernel.
#[inline]
fn record_name(rec: &[u8]) -> &CStr {
    let at = rec.len() - 8;
    let mut w = u64::from_le_bytes(rec[at..].try_into().unwrap());
    if at < NAME {
        // Bytes before the name may be zero too.
        w |= (1u64 << ((NAME - at) * 8)) - 1;
    }
    let zero = w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080;
    let end = at + zero.trailing_zeros() as usize / 8;
    CStr::from_bytes_with_nul(&rec[NAME..=end]).unwrap_or(c"")
}

#[cfg(target_os = "linux")]
mod getdents {
    use super::*;
    use std::os::fd::AsRawFd;

    pub struct Handle(OwnedFd);

    impl Handle {
        pub fn new(fd: OwnedFd) -> Result<Handle, Errno> {
            Ok(Handle(fd))
        }
        pub fn as_fd(&self) -> BorrowedFd<'_> {
            self.0.as_fd()
        }
        pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, Errno> {
            // SAFETY: the kernel writes at most `buf.len()` bytes to `buf`,
            // which is exclusively borrowed.
            let n = unsafe {
                libc::syscall(libc::SYS_getdents64, self.0.as_raw_fd(), buf.as_mut_ptr(), buf.len())
            };
            if n >= 0 {
                Ok(n as usize)
            } else {
                Err(Errno::from_io_error(&std::io::Error::last_os_error()).unwrap_or(Errno::IO))
            }
        }
    }
}

#[cfg(any(not(target_os = "linux"), test))]
#[cfg_attr(target_os = "linux", allow(dead_code))]
mod readdir {
    use super::*;
    use std::os::fd::{IntoRawFd, RawFd};
    use std::ptr::NonNull;

    /// The stream is made by the first read, not by `new`: on macOS
    /// `fdopendir` already reads entries, and what it read would be missing
    /// for duplicates of the descriptor, which share its position.
    pub struct Handle {
        /// Belongs to `stream` once there is one.
        fd: RawFd,
        stream: Option<NonNull<libc::DIR>>,
    }

    // SAFETY: a DIR may move between threads; it is only used through
    // `&mut self`.
    unsafe impl Send for Handle {}
    // SAFETY: as above.
    unsafe impl Sync for Handle {}

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: the stream, or else the descriptor, is open and owned
            // by `self`.
            unsafe {
                match self.stream {
                    Some(d) => libc::closedir(d.as_ptr()),
                    None => libc::close(self.fd),
                };
            }
        }
    }

    fn errno() -> *mut i32 {
        // SAFETY: always callable; returns a pointer to this thread's errno.
        unsafe {
            #[cfg(target_vendor = "apple")]
            return libc::__error();
            #[cfg(target_os = "linux")]
            return libc::__errno_location();
        }
    }

    fn last_error() -> Errno {
        // SAFETY: the pointer refers to this thread's errno.
        Errno::from_raw_os_error(unsafe { *errno() })
    }

    impl Handle {
        pub fn new(fd: OwnedFd) -> Result<Handle, Errno> {
            Ok(Handle { fd: fd.into_raw_fd(), stream: None })
        }
        pub fn as_fd(&self) -> BorrowedFd<'_> {
            // SAFETY: the descriptor stays open as long as `self` lives.
            unsafe { BorrowedFd::borrow_raw(self.fd) }
        }
        fn stream(&mut self) -> Result<NonNull<libc::DIR>, Errno> {
            if let Some(d) = self.stream {
                return Ok(d);
            }
            // SAFETY: the descriptor is open and owned by `self`. On success
            // it passes to the stream, which `drop` then closes instead.
            let d = NonNull::new(unsafe { libc::fdopendir(self.fd) }).ok_or_else(last_error)?;
            self.stream = Some(d);
            Ok(d)
        }
        pub fn read(&mut self, buf: &mut [u8]) -> Result<usize, Errno> {
            let stream = self.stream()?;
            let mut n = 0;
            while buf.len() - n >= MAX_ENTRY {
                // SAFETY: the pointer refers to this thread's errno.
                unsafe { *errno() = 0 };
                // SAFETY: the stream is open, and `&mut self` keeps others
                // from reading it while the returned entry is in use.
                let Some(e) = NonNull::new(unsafe { libc::readdir(stream.as_ptr()) }) else {
                    // SAFETY: the pointer refers to this thread's errno.
                    let failed = unsafe { *errno() } != 0;
                    return if failed && n == 0 { Err(last_error()) } else { Ok(n) };
                };
                // SAFETY: `readdir` returns a valid entry with a terminated
                // name. The fields are read through raw pointers because the
                // entry may be shorter than the struct.
                let (name, kind) = unsafe {
                    let p = e.as_ptr();
                    (CStr::from_ptr((&raw const (*p).d_name).cast()), (&raw const (*p).d_type).read())
                };
                let name = name.to_bytes_with_nul();
                let size = (NAME + name.len()).next_multiple_of(8);
                let rec = &mut buf[n..n + size];
                rec[16..18].copy_from_slice(&(size as u16).to_ne_bytes());
                rec[18] = kind;
                rec[NAME..NAME + name.len()].copy_from_slice(name);
                n += size;
            }
            Ok(n)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;
    use std::collections::BTreeMap;

    fn read_all(dir: &mut Dir) -> BTreeMap<Vec<u8>, Kind> {
        let mut out = BTreeMap::new();
        let mut e = Entries::new();
        while e.read(dir).unwrap() {
            for (name, kind) in e.iter() {
                assert_eq!(out.insert(name.to_bytes().to_vec(), kind), None);
            }
            e.clear();
        }
        out
    }

    #[test]
    fn names_of_every_length_survive() {
        let t = TempDir::new("sys-names");
        let mut want = BTreeMap::new();
        for n in 1..=255 {
            let name = vec![b'a' + (n % 26) as u8; n];
            t.file(std::str::from_utf8(&name).unwrap(), "");
            want.insert(name, Kind::File);
        }
        t.dir("d");
        t.symlink("nowhere", "l");
        want.insert(b"d".into(), Kind::Dir);
        want.insert(b"l".into(), Kind::Link);
        assert_eq!(read_all(&mut Dir::open_path(t.path()).unwrap()), want);
    }

    /// A root is opened once and read through a duplicate, which shares its
    /// position. Opening alone must not move that.
    #[test]
    fn a_duplicate_reads_everything() {
        let t = TempDir::new("sys-duplicate");
        t.file("a", "");
        t.dir("d");
        let dir = Dir::open_path(t.path()).unwrap();
        let got = read_all(&mut Dir::duplicate(dir.as_fd()).unwrap());
        assert_eq!(got, BTreeMap::from([(b"a".to_vec(), Kind::File), (b"d".to_vec(), Kind::Dir)]));
    }

    /// The reader used on macOS must agree with the Linux one.
    #[cfg(target_os = "linux")]
    #[test]
    fn readdir_agrees_with_getdents() {
        let t = TempDir::new("sys-readdir");
        for i in 0..5000 {
            t.file(&format!("file-{i:0w$}", w = i % 90 + 1), "");
        }
        t.dir("d");
        t.symlink("d", "l");
        let want = read_all(&mut Dir::open_path(t.path()).unwrap());
        let fd = rustix::fs::openat(CWD, t.path(), OFlags::RDONLY | OFlags::DIRECTORY, Mode::empty());
        let mut h = readdir::Handle::new(fd.unwrap()).unwrap();
        let mut got = BTreeMap::new();
        let mut e = Entries::new();
        loop {
            e.len = h.read(e.bytes_mut()).unwrap();
            if e.len == 0 {
                break;
            }
            got.extend(e.iter().map(|(n, k)| (n.to_bytes().to_vec(), k)));
        }
        assert_eq!(got, want);
        assert_eq!(want.len(), 5002);
    }
}
