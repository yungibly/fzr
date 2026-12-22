//! Runs shell lines that contain `$FZR` the way a user would, on a
//! pseudo-terminal or without one.
//!
//! With FZR_UNDER_TEST=/path/to/fzf in the environment the tests run that
//! instead, to check what they expect where both programs should agree.
#![allow(dead_code)]
#[path = "../../../tui/tests/support/emulator.rs"]
mod emulator;

use emulator::Emulator;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError, channel};
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(20);

/// Runs a line, writes its exit code after its output, and stays. macOS takes
/// a terminal away from everybody when the leader of its session ends, and
/// there would be nothing left to check. The traps are for signals to the
/// whole group, and the line does not inherit them.
const LEADER: &str = r#"trap : HUP INT TERM; /bin/sh -c "$1"; printf '\0%d' $?; exec sleep 1000 >&-"#;

/// A new directory that goes away with the value.
pub struct Dir(PathBuf);

impl Dir {
    pub fn new() -> Dir {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let name = format!("fzr-test-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).unwrap();
        // The system's directory can be a link, and paths get compared.
        Dir(path.canonicalize().unwrap())
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
    pub fn write(&self, name: &str, text: &str) {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    pub fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.0.join(name)).unwrap_or_default()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The line as a command for `sh`, in an environment that is always the same.
fn command(line: &str, dir: &Dir) -> Command {
    let mut c = Command::new("/bin/sh");
    c.args(["-c", line]).current_dir(dir.path());
    let ours = std::env::vars_os().map(|(name, _)| name).filter(|name| {
        let name = name.to_string_lossy();
        name.starts_with("FZF_") || name.starts_with("FZR_") || name.starts_with("XDG_")
    });
    ours.for_each(|name| _ = c.env_remove(name));
    for name in ["NO_COLOR", "COLORTERM", "TERM_PROGRAM", "TMUX", "ESCDELAY", "RUST_BACKTRACE", "BAT_THEME"] {
        c.env_remove(name);
    }
    c.env("TERM", "xterm-256color").env("SHELL", "/bin/sh").env("HOME", dir.path().join("home"));
    c.env("FZR", std::env::var("FZR_UNDER_TEST").unwrap_or(env!("CARGO_BIN_EXE_fzr").into()));
    c
}

/// Exit code, standard output and standard error of a line that needs no
/// terminal.
pub fn run(line: &str, input: &[u8]) -> (i32, String, String) {
    run_in(&Dir::new(), line, input)
}

pub fn run_in(dir: &Dir, line: &str, input: &[u8]) -> (i32, String, String) {
    let mut c = command(line, dir);
    let mut child = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_vec();
    // Not everybody reads all of it.
    std::thread::spawn(move || _ = stdin.write_all(&input));
    let out = child.wait_with_output().unwrap();
    let text = |b: Vec<u8>| String::from_utf8_lossy(&b).into_owned();
    (out.status.code().unwrap(), text(out.stdout), text(out.stderr))
}

pub struct Session {
    pub term: Emulator,
    pub dir: Dir,
    master: File,
    /// Reading from the other end fails while nobody has the terminal open.
    slave: OwnedFd,
    before: libc::termios,
    child: Child,
    screen: Receiver<Vec<u8>>,
    output: Receiver<Vec<u8>>,
}

fn check(result: libc::c_int) {
    assert!(result >= 0, "{}", std::io::Error::last_os_error());
}

fn mode(fd: &OwnedFd) -> libc::termios {
    // SAFETY: zeroes are a valid `termios`, and the call fills it in.
    unsafe {
        let mut mode = std::mem::zeroed();
        check(libc::tcgetattr(fd.as_raw_fd(), &mut mode));
        mode
    }
}

fn read_all(mut from: impl Read + Send + 'static) -> Receiver<Vec<u8>> {
    let (sender, receiver) = channel();
    std::thread::spawn(move || {
        let mut buf = [0; 65536];
        while let Ok(n @ 1..) = from.read(&mut buf) {
            if sender.send(buf[..n].to_vec()).is_err() {
                return;
            }
        }
    });
    receiver
}

impl Session {
    /// On a terminal with 60 columns and 12 rows, in an empty directory.
    pub fn start(line: &str) -> Session {
        Session::with(60, 12, Dir::new(), line)
    }

    pub fn with(columns: usize, rows: usize, dir: Dir, line: &str) -> Session {
        let (mut master, mut slave) = (-1, -1);
        let null = std::ptr::null_mut();
        // SAFETY: the pointers are to live integers or null.
        check(unsafe { libc::openpty(&mut master, &mut slave, null, null.cast(), null.cast()) });
        // SAFETY: both were just opened and belong to nobody else.
        let (master, slave) = unsafe { (File::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
        // Children must not keep the terminal open.
        for fd in [master.as_raw_fd(), slave.as_raw_fd()] {
            // SAFETY: no pointers involved.
            check(unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) });
        }
        let mut c = command(LEADER, &dir);
        c.args(["sh", line]);
        c.stdin(slave.try_clone().unwrap()).stderr(slave.try_clone().unwrap()).stdout(Stdio::piped());
        // SAFETY: only makes system calls between fork and exec.
        unsafe {
            c.pre_exec(|| {
                libc::setsid();
                libc::ioctl(0, libc::TIOCSCTTY as _, 0);
                Ok(())
            });
        }
        let before = mode(&slave);
        set_size(&master, columns, rows);
        let mut child = c.spawn().unwrap();
        Session {
            term: Emulator::new(columns, rows),
            screen: read_all(master.try_clone().unwrap()),
            output: read_all(child.stdout.take().unwrap()),
            master,
            slave,
            before,
            child,
            dir,
        }
    }

    /// Types keys, given as the bytes that a terminal sends for them.
    pub fn keys(&mut self, keys: &str) {
        self.master.write_all(keys.as_bytes()).unwrap();
    }

    pub fn resize(&mut self, columns: usize, rows: usize) {
        self.term.resize(columns, rows);
        set_size(&self.master, columns, rows);
    }

    /// Processes what the program writes until `timeout` has passed or
    /// something came.
    fn pump(&mut self, timeout: Duration) -> bool {
        match self.screen.recv_timeout(timeout) {
            Ok(bytes) => {
                self.term.feed(&bytes);
                let replies = std::mem::take(&mut self.term.replies);
                _ = self.master.write_all(&replies);
                true
            }
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => panic!("the terminal is gone"),
        }
    }

    pub fn pump_for(&mut self, time: Duration) {
        let end = Instant::now() + time;
        while let Some(left) = end.checked_duration_since(Instant::now()).filter(|t| !t.is_zero()) {
            self.pump(left);
        }
    }

    /// Waits for a condition to hold when no frame is half received.
    pub fn until(&mut self, what: &str, condition: impl Fn(&Session) -> bool) {
        let end = Instant::now() + PATIENCE;
        while !(condition(self) && self.term.is_settled() && !self.term.modes.contains(&2026)) {
            if !self.pump(Duration::from_millis(20)) {
                assert!(Instant::now() < end, "still no {what}\nscreen: {:#?}", self.term.text());
            }
        }
    }

    /// Waits for text to be on the screen.
    pub fn see(&mut self, text: &str) {
        self.until(&format!("{text:?}"), |s| s.shows(text));
    }

    pub fn shows(&self, text: &str) -> bool {
        self.term.text().iter().any(|row| row.contains(text))
    }

    /// Waits until exactly these rows are shown, apart from the empty ones
    /// around them.
    pub fn see_rows(&mut self, rows: &[&str]) {
        let shown = |s: &Session| {
            let text = s.term.text();
            let blank = text.iter().take_while(|r| r.is_empty()).count();
            text[blank..] == *rows
        };
        self.until(&format!("screen with {rows:#?}"), shown);
    }

    /// Waits for a file with this content.
    pub fn see_file(&mut self, name: &str, text: &str) {
        self.until(&format!("{text:?} in {name}"), |s| s.dir.read(name) == text);
    }

    pub fn signal(&self, signal: libc::c_int) {
        // SAFETY: no pointers involved. The shell leads the process group.
        check(unsafe { libc::kill(-(self.child.id() as i32), signal) });
    }

    /// Exit code and output of the line, once it has ended and has left the
    /// terminal as it was. The code is above 128 after a signal.
    pub fn finish(mut self) -> (i32, String) {
        let end = Instant::now() + PATIENCE;
        let mut out = Vec::new();
        // It ends when nobody has it open any more.
        loop {
            match self.output.try_recv() {
                Ok(bytes) => out.extend(bytes),
                Err(TryRecvError::Disconnected) => break,
                Err(TryRecvError::Empty) => _ = self.pump(Duration::from_millis(5)),
            }
            assert!(Instant::now() < end, "it goes on\nscreen: {:#?}", self.term.text());
        }
        // On a busy machine, the last of what it wrote may take a while.
        self.until("the modes from before", |s| s.term.modes == [7, 25].into() && !s.term.alternate());
        while self.pump(Duration::from_millis(20)) {}
        let now = mode(&self.slave);
        let before = &self.before;
        // macOS sets this by itself when raw mode ends.
        let local = |t: &libc::termios| t.c_lflag & !libc::PENDIN;
        assert_eq!((local(&now), now.c_iflag, now.c_oflag), (local(before), before.c_iflag, before.c_oflag), "terminal mode");
        assert_eq!(self.term.modes, [7, 25].into(), "modes left behind");
        assert!(!self.term.alternate(), "alternate screen left on");
        let mut out = String::from_utf8_lossy(&out).into_owned();
        let code = out.split_off(out.rfind('\0').expect("an exit code"));
        (code[1..].parse().unwrap(), out)
    }
}

fn set_size(terminal: &File, columns: usize, rows: usize) {
    let size = libc::winsize { ws_col: columns as u16, ws_row: rows as u16, ws_xpixel: 0, ws_ypixel: 0 };
    // SAFETY: reads a live `winsize`.
    check(unsafe { libc::ioctl(terminal.as_raw_fd(), libc::TIOCSWINSZ, &size) });
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            // SAFETY: no pointers involved.
            unsafe { libc::kill(-(self.child.id() as i32), libc::SIGKILL) };
            _ = self.child.wait();
        }
    }
}
