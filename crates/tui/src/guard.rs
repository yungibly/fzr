//! Signals, and restoring the terminal however the process ends.
//!
//! What it takes to restore the terminal is kept in statics that a signal
//! handler can read. A `Terminal` is the only writer, and only one exists at a
//! time.
use libc::{c_int, c_void, sigaction, termios};
use std::cell::{Cell, UnsafeCell};
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::RawFd;
use std::ptr;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering::SeqCst};

/// Exit status when a second fatal signal ends the process, as in fzf.
const EXIT_INTERRUPTED: c_int = 130;

/// How the terminal differs from how it was found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Changes {
    /// The alternate screen is on.
    pub alternate: bool,
    /// ... and stays on, for --no-clear.
    pub stay: bool,
    /// There is an area on the main screen, with the cursor on this row of it.
    pub area: Option<u16>,
    /// Leave what is in the area and return to the cursor saved at its top.
    pub keep: bool,
    /// The cursor was in this column of the line above the area.
    pub step_up: Option<u16>,
    pub mouse: bool,
    pub paste: bool,
    /// Bracketed paste was on already.
    pub paste_was_set: bool,
}

impl Changes {
    fn pack(self) -> u64 {
        let flags = [
            self.alternate,
            self.stay,
            self.area.is_some(),
            self.keep,
            self.step_up.is_some(),
            self.mouse,
            self.paste,
            self.paste_was_set,
        ];
        let bits = flags.iter().enumerate().fold(0, |n, (i, &on)| n | (on as u64) << i);
        bits | (self.area.unwrap_or(0) as u64) << 16 | (self.step_up.unwrap_or(0) as u64) << 32
    }

    fn unpack(n: u64) -> Changes {
        let on = |i: u32| n >> i & 1 != 0;
        Changes {
            alternate: on(0),
            stay: on(1),
            area: on(2).then_some((n >> 16) as u16),
            keep: on(3),
            step_up: on(4).then_some((n >> 32) as u16),
            mouse: on(5),
            paste: on(6),
            paste_was_set: on(7),
        }
    }

    /// The sequences that undo them. Runs in signal handlers.
    fn undo(self, out: &mut Buffer) {
        // The process may be ending halfway through a frame.
        out.push(b"\x1b[?2026l\x1b[?7h\x1b[m");
        if self.alternate && !self.stay {
            out.push(b"\x1b[?1049l");
        }
        if let Some(row) = self.area {
            if self.keep {
                out.push(b"\x1b8");
            } else {
                if row > 0 {
                    out.csi(row, b'A');
                }
                out.push(b"\r\x1b[J");
                if let Some(column) = self.step_up {
                    out.push(b"\x1b[A");
                    out.csi(column + 1, b'G');
                }
            }
        }
        out.push(b"\x1b[?25h");
        if self.mouse {
            out.push(MOUSE_OFF);
        }
        if self.paste {
            out.push(if self.paste_was_set { b"\x1b[?2004h" } else { b"\x1b[?2004l" });
        }
    }
}

pub(crate) const MOUSE_ON: &[u8] = b"\x1b[?1000h\x1b[?1002h\x1b[?1006h";
pub(crate) const MOUSE_OFF: &[u8] = b"\x1b[?1000l\x1b[?1002l\x1b[?1006l";

struct Buffer {
    bytes: [u8; 160],
    len: usize,
}

impl Buffer {
    fn push(&mut self, bytes: &[u8]) {
        if let Some(to) = self.bytes.get_mut(self.len..self.len + bytes.len()) {
            to.copy_from_slice(bytes);
            self.len += bytes.len();
        }
    }

    fn csi(&mut self, n: u16, end: u8) {
        let mut digits = [0; 5];
        let (mut n, mut at) = (n, digits.len());
        while n > 0 || at == digits.len() {
            at -= 1;
            digits[at] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        self.push(b"\x1b[");
        self.push(&digits[at..]);
        self.push(&[end]);
    }
}

struct Shared<T>(UnsafeCell<T>);
// SAFETY: each `Shared` below states who may access it and when.
unsafe impl<T> Sync for Shared<T> {}

static TAKEN: AtomicBool = AtomicBool::new(false);
/// Whether there is anything to restore.
static ARMED: AtomicBool = AtomicBool::new(false);
static TTY: AtomicI32 = AtomicI32::new(-1);
static CHANGES: AtomicU64 = AtomicU64::new(0);
/// Written by `arm` while `ARMED` is false, read only by whoever clears it.
static ORIGINAL: Shared<MaybeUninit<termios>> = Shared(UnsafeCell::new(MaybeUninit::uninit()));

static WAKE: AtomicI32 = AtomicI32::new(-1);
static PENDING: AtomicU8 = AtomicU8::new(0);
static SUSPENDED: AtomicBool = AtomicBool::new(false);

pub(crate) const FATAL: u8 = 1;
pub(crate) const RESIZED: u8 = 2;
pub(crate) const CONTINUED: u8 = 4;
pub(crate) const STOP: u8 = 8;

const HANDLED: [c_int; 6] =
    [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGWINCH, libc::SIGCONT, libc::SIGTSTP];
const CRASHES: [c_int; 6] =
    [libc::SIGQUIT, libc::SIGABRT, libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE];
/// The actions that `install` replaced, in the order of `HANDLED` and then
/// `CRASHES`. Each is written before its handler is installed and not after.
static PREVIOUS: Shared<[MaybeUninit<sigaction>; 12]> = Shared(UnsafeCell::new([const { MaybeUninit::uninit() }; 12]));

thread_local! {
    static OWNER: Cell<bool> = const { Cell::new(false) };
}

/// Takes over signals. Fails if there is a `Terminal` already. `wake` is the
/// non-blocking end of a pipe that gets a byte for each signal.
pub(crate) fn install(wake: RawFd) -> io::Result<()> {
    if TAKEN.swap(true, SeqCst) {
        return Err(io::Error::other("the terminal is already in use"));
    }
    OWNER.set(true);
    PENDING.store(0, SeqCst);
    CHANGES.store(0, SeqCst);
    WAKE.store(wake, SeqCst);
    for (i, &signal) in HANDLED.iter().chain(&CRASHES).enumerate() {
        let previous = previous(i);
        // SAFETY: a null action only reads the current one, into memory that
        // nothing else accesses before the handler is installed.
        unsafe { sigaction(signal, ptr::null(), previous) };
        // SAFETY: just initialised.
        let ignored = unsafe { (*previous).sa_sigaction } == libc::SIG_IGN;
        // `nohup` and shells without job control ignore signals on purpose.
        if !ignored || signal == libc::SIGWINCH {
            handle(signal);
        }
    }
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        extern "C" fn at_exit() {
            restore();
        }
        // SAFETY: registers a function that does not unwind.
        unsafe { libc::atexit(at_exit) };
        let next = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            // If panics unwind, one in another thread does not end the process.
            if cfg!(panic = "abort") || OWNER.try_with(Cell::get).unwrap_or(false) {
                restore();
            }
            next(info);
        }));
    });
    Ok(())
}

pub(crate) fn uninstall() {
    for (i, &signal) in HANDLED.iter().chain(&CRASHES).enumerate() {
        reinstate(i, signal);
    }
    WAKE.store(-1, SeqCst);
    SUSPENDED.store(false, SeqCst);
    OWNER.set(false);
    TAKEN.store(false, SeqCst);
}

/// From here on `restore` puts the terminal back. Does nothing if it already
/// would.
pub(crate) fn arm(tty: RawFd, original: &termios) {
    if ARMED.load(SeqCst) {
        return;
    }
    // SAFETY: `ARMED` is false, so nobody reads it.
    unsafe { (*ORIGINAL.0.get()).write(*original) };
    TTY.store(tty, SeqCst);
    ARMED.store(true, SeqCst);
}

pub(crate) fn changes() -> Changes {
    Changes::unpack(CHANGES.load(SeqCst))
}

pub(crate) fn set_changes(changes: Changes) {
    CHANGES.store(changes.pack(), SeqCst);
}

/// Puts the terminal back. Only the first call does anything, and it may come
/// from a signal handler.
pub(crate) fn restore() {
    if !ARMED.swap(false, SeqCst) {
        return;
    }
    let mut out = Buffer { bytes: [0; 160], len: 0 };
    Changes::unpack(CHANGES.load(SeqCst)).undo(&mut out);
    let tty = TTY.load(SeqCst);
    let mut rest = &out.bytes[..out.len];
    while !rest.is_empty() {
        // SAFETY: writes from a live buffer.
        let n = unsafe { libc::write(tty, rest.as_ptr().cast::<c_void>(), rest.len()) };
        if n <= 0 && !(n < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted) {
            break;
        }
        rest = &rest[n.max(0) as usize..];
    }
    // SAFETY: `ARMED` was true, so `arm` initialised it, and it does not
    // change while `ARMED` is false and no new `Terminal` is being opened.
    unsafe { libc::tcsetattr(tty, libc::TCSANOW, (*ORIGINAL.0.get()).as_ptr()) };
}

/// Returns the signals that came since the last call.
pub(crate) fn take_pending() -> u8 {
    // A second fatal signal ends the process, so the first is not forgotten.
    PENDING.fetch_and(FATAL, SeqCst)
}

pub(crate) fn fatal() -> bool {
    PENDING.load(SeqCst) & FATAL != 0
}

/// While another program has the terminal, ctrl-c is for that program, and
/// ctrl-z must stop this process along with it.
pub(crate) fn set_suspended(on: bool) {
    SUSPENDED.store(on, SeqCst);
    catch_stop(!on);
}

pub(crate) fn catch_stop(on: bool) {
    let i = HANDLED.iter().position(|&s| s == libc::SIGTSTP).unwrap_or(0);
    if on {
        // SAFETY: `install` initialised it.
        if unsafe { (*previous(i)).sa_sigaction } != libc::SIG_IGN {
            handle(libc::SIGTSTP);
        }
    } else {
        reinstate(i, libc::SIGTSTP);
    }
}

fn previous(i: usize) -> *mut sigaction {
    // SAFETY: `i` is within the array, and no reference to it is made.
    unsafe { PREVIOUS.0.get().cast::<sigaction>().add(i) }
}

fn reinstate(i: usize, signal: c_int) {
    // SAFETY: `install` initialised the entry before any handler could run.
    unsafe { sigaction(signal, previous(i), ptr::null_mut()) };
}

fn handle(signal: c_int) {
    let crash = CRASHES.contains(&signal);
    let handler: extern "C" fn(c_int) = if crash { on_crash } else { on_signal };
    // SAFETY: all-zero is a valid `sigaction`, and the handlers call only
    // functions that are safe in signal handlers. The alternate stack, where a
    // thread has one, lets `on_crash` run after a stack overflow.
    unsafe {
        let mut action: sigaction = std::mem::zeroed();
        action.sa_sigaction = handler as *const () as usize;
        action.sa_flags = libc::SA_RESTART | libc::SA_ONSTACK;
        libc::sigemptyset(&mut action.sa_mask);
        sigaction(signal, &action, ptr::null_mut());
    }
}

extern "C" fn on_signal(signal: c_int) {
    let errno = errno();
    // SAFETY: `errno` points to this thread's.
    let saved = unsafe { *errno };
    let suspended = SUSPENDED.load(SeqCst);
    let pending = match signal {
        libc::SIGWINCH => RESIZED,
        libc::SIGCONT if suspended => 0,
        libc::SIGCONT => CONTINUED,
        libc::SIGTSTP => STOP,
        libc::SIGINT if suspended => 0,
        _ => FATAL,
    };
    let before = PENDING.fetch_or(pending, SeqCst);
    if pending & before & FATAL != 0 {
        // The first one had no effect: do not depend on the event loop.
        restore();
        // SAFETY: ends the process.
        unsafe { libc::_exit(EXIT_INTERRUPTED) };
    }
    if pending != 0 {
        // SAFETY: writes one byte. The pipe is non-blocking, and if it is full
        // the event loop wakes up anyway.
        unsafe { libc::write(WAKE.load(SeqCst), [0u8].as_ptr().cast(), 1) };
    }
    // SAFETY: as above.
    unsafe { *errno = saved };
}

/// Restores the terminal, then lets the signal do what it would have done.
extern "C" fn on_crash(signal: c_int) {
    restore();
    if let Some(i) = CRASHES.iter().position(|&s| s == signal) {
        reinstate(HANDLED.len() + i, signal);
    }
    // A fault occurs again on return, with its address for the next handler.
    if signal == libc::SIGQUIT || signal == libc::SIGABRT {
        // SAFETY: the signal is blocked until this handler returns.
        unsafe { libc::raise(signal) };
    }
}

fn errno() -> *mut c_int {
    // SAFETY: returns a pointer that is valid for this thread.
    unsafe {
        #[cfg(any(target_os = "linux", target_os = "emscripten"))]
        return libc::__errno_location();
        #[cfg(any(target_vendor = "apple", target_os = "freebsd"))]
        return libc::__error();
        #[cfg(any(target_os = "android", target_os = "netbsd", target_os = "openbsd"))]
        return libc::__errno();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_survive_packing() {
        let all = Changes {
            alternate: true,
            stay: false,
            area: Some(0),
            keep: true,
            step_up: Some(65535),
            mouse: true,
            paste: true,
            paste_was_set: true,
        };
        for c in [all, Changes::default(), Changes { area: Some(499), step_up: Some(0), ..Changes::default() }] {
            assert_eq!(Changes::unpack(c.pack()), c);
        }
    }

    #[test]
    fn undo_sequences() {
        let undo = |c: Changes| {
            let mut out = Buffer { bytes: [0; 160], len: 0 };
            c.undo(&mut out);
            let text = String::from_utf8(out.bytes[..out.len].to_vec()).unwrap();
            text.strip_prefix("\x1b[?2026l\x1b[?7h\x1b[m").unwrap().to_owned()
        };
        assert_eq!(undo(Changes::default()), "\x1b[?25h");
        assert_eq!(undo(Changes { alternate: true, paste: true, ..Changes::default() }), "\x1b[?1049l\x1b[?25h\x1b[?2004l");
        assert_eq!(undo(Changes { alternate: true, stay: true, ..Changes::default() }), "\x1b[?25h");
        let area = Changes { area: Some(12), step_up: Some(9), ..Changes::default() };
        assert_eq!(undo(area), "\x1b[12A\r\x1b[J\x1b[A\x1b[10G\x1b[?25h");
        assert_eq!(undo(Changes { keep: true, ..area }), "\x1b8\x1b[?25h");
        // The longest one fits.
        let long = Changes { area: Some(60000), step_up: Some(60000), alternate: true, mouse: true, paste: true, ..area };
        assert!(undo(long).ends_with("\x1b[?1006l\x1b[?2004l"));
    }
}
