//! System calls on the terminal device.
use libc::termios;
use std::fs::{File, OpenOptions};
use std::io::{self, IsTerminal};
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

fn check(result: libc::c_int) -> io::Result<libc::c_int> {
    if result < 0 { Err(io::Error::last_os_error()) } else { Ok(result) }
}

/// Set by `set_tty`.
static DEVICE: OnceLock<PathBuf> = OnceLock::new();

/// Uses the terminal `device` rather than the controlling one, or with an
/// empty name the one on stderr. A program that gets it as an input or output
/// can tell its name, which it cannot for `/dev/tty`.
pub fn set_tty(device: PathBuf) {
    let _ = DEVICE.set(device);
}

/// Opens the controlling terminal for reading or writing, or failing that the
/// one on stderr. Also for the standard streams of child processes.
pub fn open_tty(write: bool) -> io::Result<File> {
    open_with(write, 0)
}

/// Reads from it return `WouldBlock` rather than wait. That is a property of
/// this handle, not of the terminal.
pub(crate) fn open_nonblocking() -> io::Result<File> {
    open_with(false, libc::O_NONBLOCK)
}

fn open_with(write: bool, flags: i32) -> io::Result<File> {
    let open = |path: PathBuf| OpenOptions::new().read(!write).write(write).custom_flags(flags | libc::O_NOCTTY).open(path);
    let usual = || PathBuf::from("/dev/tty");
    let first = DEVICE.get().cloned().unwrap_or_else(usual);
    let named = (2..3).chain(0..2).filter_map(tty_name);
    std::iter::once(first)
        .chain(named)
        .chain([usual()])
        .find_map(|path| open(path).ok().filter(File::is_terminal))
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "failed to open /dev/tty"))
}

fn tty_name(fd: RawFd) -> Option<PathBuf> {
    let mut buf = [0u8; 256];
    // SAFETY: writes at most `len` bytes, including the final 0.
    let failed = unsafe { libc::ttyname_r(fd, buf.as_mut_ptr().cast(), buf.len()) } != 0;
    let len = buf.iter().position(|&b| b == 0)?;
    (!failed).then(|| String::from_utf8_lossy(&buf[..len]).into_owned().into())
}

pub(crate) fn mode(tty: &File) -> io::Result<termios> {
    let mut mode = MaybeUninit::uninit();
    // SAFETY: `tcgetattr` fills it in when it succeeds.
    unsafe {
        check(libc::tcgetattr(tty.as_raw_fd(), mode.as_mut_ptr()))?;
        Ok(mode.assume_init())
    }
}

/// Stops the process if it is in the background, until it no longer is.
pub(crate) fn set_mode(tty: &File, mode: &termios) -> io::Result<()> {
    loop {
        // SAFETY: reads a valid `termios`.
        match check(unsafe { libc::tcsetattr(tty.as_raw_fd(), libc::TCSANOW, mode) }) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            result => return result.map(drop),
        }
    }
}

pub(crate) fn raw(mode: &termios) -> termios {
    let mut raw = *mode;
    // SAFETY: changes a valid `termios` in place.
    unsafe { libc::cfmakeraw(&mut raw) };
    raw.c_cc[libc::VMIN] = 1;
    raw.c_cc[libc::VTIME] = 0;
    raw
}

/// Whether the terminal is as we have set it up. A shell that got it back would
/// not leave it that way.
pub(crate) fn is_raw(tty: &File) -> bool {
    mode(tty).is_ok_and(|mode| mode.c_lflag & libc::ICANON == 0)
}

/// Columns and rows, or None if the terminal does not know.
pub(crate) fn size(tty: &File) -> Option<(u16, u16)> {
    let mut size = MaybeUninit::<libc::winsize>::zeroed();
    // SAFETY: `TIOCGWINSZ` fills in a `winsize`, for which zeroes are valid.
    let size = unsafe {
        check(libc::ioctl(tty.as_raw_fd(), libc::TIOCGWINSZ, size.as_mut_ptr())).ok()?;
        size.assume_init()
    };
    (size.ws_col > 0 && size.ws_row > 0).then_some((size.ws_col, size.ws_row))
}

pub(crate) fn set_nonblocking(fd: RawFd) -> io::Result<()> {
    // SAFETY: no pointers involved.
    unsafe {
        let flags = check(libc::fcntl(fd, libc::F_GETFL))?;
        check(libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK))?;
    }
    Ok(())
}

/// Waits until one of the files can be read, has failed or is closed. A signal
/// ends the wait early.
#[cfg(target_os = "linux")]
pub(crate) fn wait(fds: [RawFd; 2], timeout: Option<Duration>) -> io::Result<[bool; 2]> {
    let mut polled = fds.map(|fd| libc::pollfd { fd, events: libc::POLLIN, revents: 0 });
    let timeout = timeout.map(|t| libc::timespec {
        tv_sec: t.as_secs().min(1 << 30) as libc::time_t,
        tv_nsec: t.subsec_nanos() as libc::c_long,
    });
    let timeout = timeout.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    // SAFETY: the pointers are to live values, and the signal mask is null.
    match check(unsafe { libc::ppoll(polled.as_mut_ptr(), 2, timeout, std::ptr::null()) }) {
        Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok([false; 2]),
        Err(e) => Err(e),
        Ok(_) => Ok(polled.map(|p| p.revents != 0)),
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) use select::wait;

/// macOS cannot poll /dev/tty.
#[cfg(any(test, not(target_os = "linux")))]
mod select {
    use super::*;

    pub(crate) fn wait(fds: [RawFd; 2], timeout: Option<Duration>) -> io::Result<[bool; 2]> {
        if fds.iter().any(|&fd| fd < 0 || fd as usize >= libc::FD_SETSIZE) {
            return Err(io::Error::other("too many open files to wait for the terminal"));
        }
        let mut timeout = timeout.map(|t| libc::timeval {
            tv_sec: t.as_secs().min(1 << 30) as libc::time_t,
            // Rounded up, so that the deadline has passed afterwards
            tv_usec: t.subsec_nanos().div_ceil(1000).min(999_999) as libc::suseconds_t,
        });
        let timeout = timeout.as_mut().map_or(std::ptr::null_mut(), std::ptr::from_mut);
        // SAFETY: zeroes are an empty set, the descriptors are within its
        // size, and the pointers are to live values or null.
        unsafe {
            let mut set: libc::fd_set = std::mem::zeroed();
            for fd in fds {
                libc::FD_SET(fd, &mut set);
            }
            let none = std::ptr::null_mut();
            let last = fds[0].max(fds[1]);
            match check(libc::select(last + 1, &mut set, none, none, timeout)) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok([false; 2]),
                Err(e) => Err(e),
                Ok(_) => Ok(fds.map(|fd| libc::FD_ISSET(fd, &set))),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::Instant;

    #[test]
    fn waits() {
        for wait in [wait, select::wait] {
            let (a, mut to_a) = io::pipe().unwrap();
            let (b, to_b) = io::pipe().unwrap();
            let fds = [a.as_raw_fd(), b.as_raw_fd()];
            let start = Instant::now();
            let timeout = Duration::from_micros(20_300);
            assert_eq!(wait(fds, Some(timeout)).unwrap(), [false, false]);
            assert!(start.elapsed() >= timeout);
            to_a.write_all(b"x").unwrap();
            assert_eq!(wait(fds, None).unwrap(), [true, false]);
            drop(to_b); // the end of a file counts as readable
            assert_eq!(wait(fds, Some(Duration::ZERO)).unwrap(), [true, true]);
        }
    }
}
