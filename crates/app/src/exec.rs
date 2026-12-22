//! Child processes: the shell, quoting for it, and temporary files.
//! Ported from fzf's util_unix.go and functions.go.
use crate::shellwords;
use std::ffi::{OsStr, OsString};
use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::os::fd::{AsRawFd, BorrowedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// Tells git to leave out what it can do without if it needs a lock for that.
const GIT_LOCKS: &str = "GIT_OPTIONAL_LOCKS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quoting {
    Posix,
    Fish,
    Nushell,
}

#[derive(Clone, Debug)]
pub struct Shell {
    program: OsString,
    args: Vec<OsString>,
    quoting: Quoting,
}

impl Shell {
    /// `with_shell` is the value of `--with-shell`, or empty for `$SHELL`.
    pub fn new(with_shell: &str) -> Shell {
        let mut words = shellwords::split(with_shell, false).unwrap_or_default().into_iter().map(OsString::from);
        let (program, args) = match words.next() {
            Some(program) => (program, words.collect()),
            None => {
                let shell = std::env::var_os("SHELL").filter(|s| !s.is_empty());
                (shell.unwrap_or_else(|| "sh".into()), vec!["-c".into()])
            }
        };
        let quoting = match program.as_bytes().rsplit(|&b| b == b'/').next() {
            Some(b"fish") => Quoting::Fish,
            Some(b"nu") => Quoting::Nushell,
            _ => Quoting::Posix,
        };
        Shell { program, args, quoting }
    }

    /// Appends `word` quoted so that the shell reads it back as one word.
    pub fn quote(&self, word: &[u8], out: &mut Vec<u8>) {
        let quote = if self.quoting == Quoting::Nushell { b'"' } else { b'\'' };
        out.push(quote);
        for &b in word {
            match (b, self.quoting) {
                (b'\'', Quoting::Posix) => out.extend_from_slice(b"'\\''"),
                (b'\'' | b'\\', Quoting::Fish) | (b'"' | b'\\', Quoting::Nushell) => out.extend_from_slice(&[b'\\', b]),
                _ => out.push(b),
            }
        }
        out.push(quote);
    }

    pub fn command(&self, line: &[u8]) -> Command {
        let mut c = Command::new(&self.program);
        c.args(&self.args).arg(OsStr::from_bytes(line));
        c
    }

    /// As [`Shell::command`], in a process group that [`kill_group`] can end.
    /// What it complains about would end up in the middle of our screen. It
    /// gets our environment if `env` is empty.
    pub fn background(&self, line: &[u8], env: Vec<(OsString, OsString)>) -> Command {
        let mut c = self.command(line);
        c.process_group(0).stderr(Stdio::null());
        if !env.is_empty() {
            c.env_clear().envs(env);
        }
        // `git status` locks the index to save what it has found out. Ended in
        // the middle of that, it would leave the lock behind, and nothing could
        // be added or committed until somebody removes it.
        if std::env::var_os(GIT_LOCKS).is_none() {
            c.env(GIT_LOCKS, "0");
        }
        c
    }
}

/// Ends a child started by [`Shell::background`] with everything it started.
pub fn kill_group(child: &Child) {
    // SAFETY: kill has no memory effects. The child leads its own group, and
    // its id stays reserved until it is waited for, which its owner does last.
    unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
}

/// Waits for a child that others may signal in the meantime.
pub fn wait(slot: &Mutex<Option<Child>>) -> Option<ExitStatus> {
    let id = slot.lock().unwrap().as_ref()?.id();
    loop {
        // SAFETY: an all-zero siginfo_t is valid, and it is writable.
        let result = unsafe {
            let mut info: libc::siginfo_t = std::mem::zeroed();
            libc::waitid(libc::P_PID, id as libc::id_t, &mut info, libc::WEXITED | libc::WNOWAIT)
        };
        if result == 0 || std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            break;
        }
    }
    // It has ended, but its id stays taken until here, so nobody can have
    // signalled another process.
    slot.lock().unwrap().take()?.wait().ok()
}

/// Waits until there is something to read, or an end or error to find out about.
/// Gives up after `timeout`.
pub fn readable(fd: BorrowedFd, timeout: Duration) -> bool {
    let mut poll = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    let ms = timeout.as_micros().div_ceil(1000).min(i32::MAX as u128) as i32;
    // SAFETY: `poll` is one valid pollfd for the duration of the call.
    unsafe { libc::poll(&mut poll, 1, ms) != 0 }
}

/// Removed when dropped.
#[derive(Debug)]
pub struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl TempFile {
    pub fn with(content: &[u8]) -> std::io::Result<TempFile> {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        loop {
            let name = format!("fzr-temp-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
            let path = std::env::temp_dir().join(name);
            // Never opens what somebody else has put there.
            match OpenOptions::new().write(true).create_new(true).mode(0o600).open(&path) {
                Ok(mut out) => {
                    let file = TempFile(path);
                    out.write_all(content)?;
                    return Ok(file);
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
    }
    pub fn path(&self) -> &[u8] {
        self.0.as_os_str().as_bytes()
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A new directory for one test. The caller removes it.
    pub fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fzr-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn quoted(shell: &str, word: &str) -> String {
        let mut out = Vec::new();
        Shell::new(shell).quote(word.as_bytes(), &mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn quoting_follows_the_shell() {
        assert_eq!(quoted("bash -c", r"it's \ $x"), r"'it'\''s \ $x'");
        assert_eq!(quoted("/usr/bin/fish -c", r"it's \"), r"'it\'s \\'");
        assert_eq!(quoted("nu -c", "say \"it's\" \\"), "\"say \\\"it's\\\" \\\\\"");
    }

    #[test]
    fn a_quoted_word_survives_the_shell() {
        let shell = Shell::new("sh -c");
        for word in ["", "a b", "'", "''\\'", "$(touch x) `y` \"z\" \n\t*", "-n"] {
            let mut line = b"printf %s ".to_vec();
            shell.quote(word.as_bytes(), &mut line);
            let out = shell.command(&line).output().unwrap().stdout;
            assert_eq!(out, word.as_bytes());
        }
    }

    #[test]
    fn temporary_files_are_private_and_removed() {
        use std::os::unix::fs::PermissionsExt;
        let f = TempFile::with(b"a\nb\n").unwrap();
        let path = PathBuf::from(OsStr::from_bytes(f.path()));
        assert_eq!(std::fs::read(&path).unwrap(), b"a\nb\n");
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        drop(f);
        assert!(!path.exists());
    }

    #[test]
    fn killing_a_group_reaches_grandchildren() {
        let mut child = Shell::new("sh -c").background(b"sleep 60 & wait", Vec::new()).spawn().unwrap();
        kill_group(&child);
        assert!(!child.wait().unwrap().success());
    }
}
