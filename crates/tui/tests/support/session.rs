//! A pseudo-terminal, a shell on it, and the application that the shell runs.
use crate::emulator::Emulator;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(20);

enum Message {
    Screen(Vec<u8>),
    Line(String),
}

pub struct Session {
    pub term: Emulator,
    /// What the shell and the application reported.
    pub lines: Vec<String>,
    /// How many of them `until_line` has gone past.
    seen: usize,
    master: File,
    /// Without it, there would be moments when nobody has the terminal open,
    /// and reading from the other end fails then.
    _slave: OwnedFd,
    stdin: ChildStdin,
    shell: Child,
    messages: Receiver<Message>,
}

fn check(result: libc::c_int) -> libc::c_int {
    assert!(result >= 0, "{}", std::io::Error::last_os_error());
    result
}

fn set_size(fd: RawFd, columns: usize, rows: usize) {
    let size = libc::winsize { ws_col: columns as u16, ws_row: rows as u16, ws_xpixel: 0, ws_ypixel: 0 };
    // SAFETY: reads a live `winsize`.
    check(unsafe { libc::ioctl(fd, libc::TIOCSWINSZ, &size) });
}

fn mode(fd: RawFd) -> libc::termios {
    // SAFETY: zeroes are a valid `termios`, and the call fills it in.
    unsafe {
        let mut mode = std::mem::zeroed();
        check(libc::tcgetattr(fd, &mut mode));
        mode
    }
}

/// Takes away what would change how the application behaves.
pub fn clean_environment(command: &mut Command) {
    for name in ["NO_COLOR", "COLORTERM", "TERM_PROGRAM", "TMUX", "ESCDELAY", "RUST_BACKTRACE"] {
        command.env_remove(name);
    }
}

impl Session {
    pub fn start(columns: usize, rows: usize, before: &str, app: &str) -> Session {
        Session::with(columns, rows, before, app, |_| {})
    }

    /// `prepare` runs before anything is written to the terminal. Its replies
    /// are sent before the application starts.
    pub fn with(columns: usize, rows: usize, before: &str, app: &str, prepare: impl FnOnce(&mut Emulator)) -> Session {
        let (mut master, mut slave) = (-1, -1);
        let null = std::ptr::null_mut();
        // SAFETY: the pointers are to live integers or null.
        check(unsafe { libc::openpty(&mut master, &mut slave, null, null.cast(), null.cast()) });
        // SAFETY: both were just opened and belong to nobody else.
        let (master, slave) = unsafe { (File::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
        set_size(master.as_raw_fd(), columns, rows);

        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--shell", app, before]).stdin(Stdio::piped()).stdout(Stdio::piped());
        clean_environment(&mut command);
        command.env("TERM", "xterm-256color");
        let fds = (master.as_raw_fd(), slave.as_raw_fd());
        // SAFETY: only makes system calls between fork and exec.
        unsafe {
            command.pre_exec(move || {
                libc::setsid();
                libc::ioctl(fds.1, libc::TIOCSCTTY as _, 0);
                libc::close(fds.0);
                libc::close(fds.1);
                Ok(())
            });
        }
        let mut shell = command.spawn().unwrap();

        let (sender, messages) = channel();
        let mut reader = master.try_clone().unwrap();
        let screen = sender.clone();
        std::thread::spawn(move || {
            let mut buf = [0; 65536];
            while let Ok(n @ 1..) = reader.read(&mut buf) {
                if screen.send(Message::Screen(buf[..n].to_vec())).is_err() {
                    break;
                }
            }
        });
        let output = BufReader::new(shell.stdout.take().unwrap());
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                if sender.send(Message::Line(line)).is_err() {
                    return;
                }
            }
            _ = sender.send(Message::Line("all ended".into()));
        });
        let mut term = Emulator::new(columns, rows);
        prepare(&mut term);
        let stdin = shell.stdin.take().unwrap();
        let mut s = Session { term, lines: Vec::new(), seen: 0, master, _slave: slave, stdin, shell, messages };
        s.reply();
        s
    }

    pub fn send(&mut self, bytes: &[u8]) {
        self.master.write_all(bytes).unwrap();
    }
    pub fn type_keys(&mut self, keys: &str) {
        self.send(keys.as_bytes());
    }
    pub fn write_stdin(&mut self, text: &str) {
        self.stdin.write_all(text.as_bytes()).unwrap();
    }

    fn reply(&mut self) {
        let replies = std::mem::take(&mut self.term.replies);
        if !replies.is_empty() {
            self.send(&replies);
        }
    }

    fn pump(&mut self, timeout: Duration) -> bool {
        match self.messages.recv_timeout(timeout) {
            Ok(Message::Screen(bytes)) => {
                self.term.feed(&bytes);
                self.reply();
            }
            Ok(Message::Line(line)) => self.lines.push(line),
            Err(RecvTimeoutError::Timeout) => return false,
            // A closed terminal and a shell that has ended have nothing to say.
            Err(RecvTimeoutError::Disconnected) => {
                std::thread::sleep(timeout);
                return false;
            }
        }
        true
    }

    pub fn pump_for(&mut self, time: Duration) {
        let end = Instant::now() + time;
        while let Some(left) = end.checked_duration_since(Instant::now()).filter(|t| !t.is_zero()) {
            self.pump(left);
        }
    }

    /// Waits for a condition to hold when no frame is half received. Reports
    /// and the screen come by separate ways, so a report says nothing about
    /// what is on the screen.
    pub fn until(&mut self, what: &str, condition: impl Fn(&Session) -> bool) {
        let end = Instant::now() + PATIENCE;
        while !(condition(self) && self.term.is_settled() && !self.term.modes.contains(&2026)) {
            let left = end.saturating_duration_since(Instant::now());
            if !self.pump(left) && Instant::now() >= end {
                panic!("still no {what}\nscreen: {:#?}\nreports: {:#?}", self.term.text(), self.lines);
            }
        }
    }

    /// Waits for a report after the last one waited for.
    pub fn until_line(&mut self, line: &str) {
        let from = self.seen;
        self.until(&format!("report {line:?}"), |s| s.lines[from..].iter().any(|l| l == line));
        self.seen += self.lines[from..].iter().position(|l| l == line).unwrap() + 1;
    }

    pub fn until_drawn(&mut self) {
        self.until_line("drawn");
        self.until("the first frame", |s| s.term.text().iter().any(|r| r.starts_with("bottom")));
    }

    pub fn resize(&mut self, columns: usize, rows: usize) {
        self.term.resize(columns, rows);
        set_size(self.master.as_raw_fd(), columns, rows);
    }

    /// Sends a signal to the application.
    pub fn signal(&mut self, signal: libc::c_int) {
        self.until("the process id", |s| s.lines.iter().any(|l| l.starts_with("pid ")));
        let report = self.lines.iter().find_map(|l| l.strip_prefix("pid ")).unwrap();
        // SAFETY: no pointers involved.
        check(unsafe { libc::kill(report.parse().unwrap(), signal) });
    }

    /// Ends the shell. As the leader of the session, it takes the terminal
    /// with it.
    pub fn hang_up(&mut self) {
        // SAFETY: no pointers involved.
        check(unsafe { libc::kill(self.shell.id() as i32, libc::SIGKILL) });
        self.shell.wait().unwrap();
    }

    /// Waits until the application ended as expected, and checks that nothing
    /// of it is left.
    pub fn finish(&mut self, end: &str) {
        self.until_line(&format!("{end}, restored"));
        self.until_line("all ended");
        self.until("the prompt", |s| s.term.x >= 2 && s.term.cell(s.term.x - 2, s.term.y).text == "$");
        let mut modes = self.term.modes.clone();
        modes.remove(&1049);
        assert_eq!(modes, [7, 25].into(), "modes left behind");
        assert_eq!(self.term.style, Default::default());
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        _ = self.shell.kill();
        _ = self.shell.wait();
    }
}

/// Prints `before`, runs the application as a job, and continues it whenever
/// it is stopped. With `late` before its name, it does not get the terminal
/// until then.
pub fn shell(args: &[String]) {
    let (late, app) = args[0].strip_prefix("late ").map_or((false, &args[0][..]), |app| (true, app));
    let mut tty = File::options().read(true).write(true).open("/dev/tty").unwrap();
    let fd = tty.as_raw_fd();
    let original = mode(fd);
    // The kernel sets this by itself when raw mode ends, until the next read.
    #[cfg(target_vendor = "apple")]
    const NOT_OURS: libc::tcflag_t = libc::PENDIN;
    #[cfg(not(target_vendor = "apple"))]
    const NOT_OURS: libc::tcflag_t = 0;
    let restored = || {
        let flags = |t: libc::termios| (t.c_lflag & !NOT_OURS, t.c_iflag, t.c_oflag, t.c_cc);
        let (now, before) = (flags(mode(fd)), flags(original));
        if now == before { "restored".into() } else { format!("NOT restored: {now:x?}, was {before:x?}") }
    };
    // Raw output, as the text says where the lines end.
    tty.write_all(args[1].as_bytes()).unwrap();
    // SAFETY: changes how this process treats signals. No pointers involved.
    unsafe { libc::signal(libc::SIGTTOU, libc::SIG_IGN) };
    let mut command = Command::new(std::env::current_exe().unwrap());
    // As in real life, what it says when it fails goes to the terminal.
    command.args(["--app", app]).stderr(tty.try_clone().unwrap()).process_group(0);
    // SAFETY: only makes system calls between fork and exec.
    unsafe {
        command.pre_exec(move || {
            if !late {
                libc::tcsetpgrp(fd, libc::getpid());
            }
            libc::signal(libc::SIGTTOU, libc::SIG_DFL);
            Ok(())
        });
    }
    // `Child` cannot wait for a stop, so `waitpid` does it.
    #[allow(clippy::zombie_processes)]
    let app = command.spawn().unwrap();
    let pid = app.id() as libc::pid_t;
    println!("pid {pid}");
    let end = loop {
        let mut status = 0;
        // SAFETY: writes to a live integer.
        check(unsafe { libc::waitpid(pid, &mut status, libc::WUNTRACED) });
        if libc::WIFSTOPPED(status) {
            println!("stopped, {}", restored());
            tty.write_all(b"[stopped]\r\n").unwrap();
            // SAFETY: no pointers involved.
            unsafe {
                check(libc::tcsetpgrp(fd, libc::getpgrp()));
                check(libc::tcsetpgrp(fd, pid));
                check(libc::kill(-pid, libc::SIGCONT));
            }
        } else if libc::WIFSIGNALED(status) {
            break format!("signal {}", libc::WTERMSIG(status));
        } else {
            break format!("exit {}", libc::WEXITSTATUS(status));
        }
    };
    // SAFETY: no pointers involved.
    check(unsafe { libc::tcsetpgrp(fd, libc::getpgrp()) });
    println!("{end}, {}", restored());
    tty.write_all(b"$ ").unwrap();
}
