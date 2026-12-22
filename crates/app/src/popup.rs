//! `--popup`: runs the finder in a popup of tmux and hands over what it
//! prints. Placement is ported from fzf's tmux.go.
//!
//! The two processes share a private directory. `start` has the arguments and
//! the environment, `input` is a pipe with the standard input, and the finder
//! leaves `output`, and `message` or `become` if there is any.
use crate::border::Border;
use crate::env::Env;
use crate::options::{Options, Popup, Position, Quad};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Tells the finder in the popup about the directory.
const DIRECTORY: &str = "FZR_POPUP";

/// Exit code for "run the command in `become` instead".
pub const BECOME: i32 = 126;

pub fn wanted(o: &Options) -> bool {
    o.filter.is_none() && o.popup_wins() && std::env::var_os("TMUX").is_some_and(|t| !t.is_empty())
}

/// How the finder in the popup ended.
pub struct Outcome {
    pub code: i32,
    pub output: Vec<u8>,
    pub message: Vec<u8>,
    pub become_: Option<(Vec<u8>, Env)>,
}

/// Strings separated by NUL, which none of them can have.
fn join<'a>(parts: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    parts.flat_map(|p| [p, b"\0"]).flatten().copied().collect()
}

fn split(joined: &[u8]) -> impl Iterator<Item = OsString> {
    let joined = joined.strip_suffix(b"\0").unwrap_or(joined);
    joined.split(|&b| b == 0).map(|p| OsString::from_vec(p.to_vec()))
}

fn assignments(env: impl Iterator<Item = (OsString, OsString)>) -> Vec<Vec<u8>> {
    env.map(|(name, value)| [name.as_bytes(), b"=", value.as_bytes()].concat()).collect()
}

fn assigned(s: OsString) -> Option<(OsString, OsString)> {
    let at = s.as_bytes().iter().skip(1).position(|&b| b == b'=')? + 1;
    let value = OsStr::from_bytes(&s.as_bytes()[at + 1..]).to_owned();
    Some((OsStr::from_bytes(&s.as_bytes()[..at]).to_owned(), value))
}

fn arguments(o: &Options, popup: &Popup, args: &[OsString]) -> Vec<OsString> {
    let mut out: Vec<OsString> = vec!["--bind=ctrl-z:ignore".into()];
    if popup.native_border && o.margin == Quad::default() {
        out.push("--margin=0,1".into());
    }
    out.extend_from_slice(args);
    if !popup.native_border && (!o.has_border || o.border == Border::Line) {
        out.push("--border=rounded".into());
    }
    out.extend(["--no-popup".into(), "--no-height".into()]);
    out
}

fn placement(p: &Popup) -> Vec<String> {
    let (x, y) = match p.position {
        Position::Up => ("C", "0"),
        Position::Down => ("C", "9999"),
        Position::Left => ("0", "C"),
        Position::Right => ("R", "C"),
        _ => ("C", "C"),
    };
    let size = |s: crate::options::Size| format!("{}{}", s.value as i64, if s.percent { "%" } else { "" });
    let mut out = vec![format!("-x{x}"), format!("-y{y}"), format!("-w{}", size(p.width)), format!("-h{}", size(p.height))];
    if !p.native_border {
        out.push("-B".into());
    }
    out
}

struct Directory(PathBuf);

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn run(o: &Options, args: &[OsString], stdin_is_tty: bool) -> io::Result<Outcome> {
    let popup = o.popup.as_ref().expect("a popup is wanted");
    let id = std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos());
    let dir = Directory(std::env::temp_dir().join(format!("fzr-popup-{}-{id:x}", std::process::id())));
    // Fails if there is anything already, even a symbolic link.
    fs::DirBuilder::new().mode(0o700).create(&dir.0)?;

    let args = arguments(o, popup, args);
    let env = assignments(std::env::vars_os());
    let count = args.len().to_string();
    let start = [count.as_bytes()].into_iter().chain(args.iter().map(|a| a.as_bytes())).chain(env.iter().map(|e| &e[..]));
    fs::write(dir.0.join("start"), join(start))?;
    if !stdin_is_tty {
        let pipe = dir.0.join("input");
        let name = std::ffi::CString::new(pipe.as_os_str().as_bytes())?;
        // SAFETY: `name` is a NUL-terminated string for the duration of the call.
        if unsafe { libc::mkfifo(name.as_ptr(), 0o600) } != 0 {
            return Err(io::Error::last_os_error());
        }
        std::thread::spawn(move || {
            // Waits for the finder to open the other end. Ends with the
            // process if that never happens.
            let mut pipe = File::options().write(true).open(pipe)?;
            io::copy(&mut io::stdin().lock(), &mut pipe)
        });
    }

    let quote = |s: &OsStr| {
        let mut out = Vec::new();
        crate::exec::Shell::new("sh -c").quote(s.as_bytes(), &mut out);
        OsString::from_vec(out)
    };
    let mut line = OsString::from(format!("{DIRECTORY}="));
    line.push(quote(dir.0.as_os_str()));
    line.push(" exec ");
    line.push(quote(std::env::current_exe()?.as_os_str()));
    let here = std::env::current_dir().unwrap_or_else(|_| ".".into()).into_os_string().into_vec();
    // tmux expands formats in the directory.
    let here: Vec<u8> = here.iter().flat_map(|&b| if b == b'#' { vec![b, b] } else { vec![b] }).collect();
    let mut tmux = Command::new("tmux");
    tmux.arg("display-popup").arg("-E").args(placement(popup));
    tmux.arg("-d").arg(OsStr::from_bytes(&here)).args(["sh", "-c"]).arg(line);
    let status = tmux.status().map_err(|e| io::Error::new(e.kind(), format!("tmux: {e}")))?;

    let read = |name| fs::read(dir.0.join(name)).unwrap_or_default();
    let code = status.code().unwrap_or(crate::app::INTERRUPTED);
    let mut become_ = None;
    if code == BECOME {
        let left = read("become");
        let mut parts = split(&left);
        let line = parts.next().unwrap_or_default().into_vec();
        become_ = Some((line, parts.filter_map(assigned).collect()));
    }
    Ok(Outcome { code, output: read("output"), message: read("message"), become_ })
}

/// The finder's side.
pub struct Inside {
    dir: PathBuf,
    pub args: Vec<OsString>,
}

impl Inside {
    /// Takes over arguments, environment, input and output if this process
    /// has been started for a popup. To be called before any thread starts.
    pub fn detect() -> Option<io::Result<Inside>> {
        std::env::var_os(DIRECTORY).map(|dir| Inside::enter(dir.into()))
    }

    fn enter(dir: PathBuf) -> io::Result<Inside> {
        let start = fs::read(dir.join("start"))?;
        let mut parts = split(&start);
        let count = parts.next().and_then(|c| c.to_str()?.parse().ok()).unwrap_or(0);
        let args = parts.by_ref().take(count).collect();
        for (name, _) in std::env::vars_os() {
            // SAFETY: there are no other threads yet that could read the environment.
            unsafe { std::env::remove_var(name) };
        }
        for (name, value) in parts.filter_map(assigned) {
            // SAFETY: as above.
            unsafe { std::env::set_var(name, value) };
        }
        let input = dir.join("input");
        if input.exists() {
            replace(File::open(input)?, 0)?;
        }
        replace(File::create(dir.join("output"))?, 1)?;
        Ok(Inside { dir, args })
    }

    pub fn leave_message(&self, message: &str) {
        let _ = fs::write(self.dir.join("message"), message);
    }

    pub fn leave_command(&self, line: &[u8], env: &Env) -> io::Result<()> {
        write_command(&self.dir, line, env)
    }
}

fn write_command(dir: &Path, line: &[u8], env: &Env) -> io::Result<()> {
    let env = assignments(env.iter().map(|(n, v)| (n.into(), v.into())));
    fs::write(dir.join("become"), join([line].into_iter().chain(env.iter().map(|e| &e[..]))))
}

/// Makes `fd` refer to `file`.
fn replace(file: File, fd: i32) -> io::Result<()> {
    // SAFETY: `file` is open, and nothing in this process owns the standard
    // descriptors.
    match unsafe { libc::dup2(file.as_raw_fd(), fd) } {
        -1 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options;

    fn parse(args: &[&str]) -> (Options, Vec<OsString>) {
        let args: Vec<OsString> = args.iter().map(OsString::from).collect();
        (options::parse(&args, true).unwrap(), args)
    }

    #[test]
    fn arguments_for_the_popup() {
        let inner = |args: &[&str]| {
            let (o, args) = parse(args);
            let out = arguments(&o, o.popup.as_ref().unwrap(), &args);
            let out: Vec<String> = out.into_iter().map(|a| a.into_string().unwrap()).collect();
            out.join(" ")
        };
        assert_eq!(inner(&["--popup", "-m"]), "--bind=ctrl-z:ignore --popup -m --border=rounded --no-popup --no-height");
        assert_eq!(inner(&["--popup=border-native"]), "--bind=ctrl-z:ignore --margin=0,1 --popup=border-native --no-popup --no-height");
        assert_eq!(inner(&["--popup", "--border=sharp"]), "--bind=ctrl-z:ignore --popup --border=sharp --no-popup --no-height");
    }

    #[test]
    fn placement_of_the_popup() {
        let place = |s: &str| placement(parse(&[&format!("--popup={s}")]).0.popup.as_ref().unwrap()).join(" ");
        assert_eq!(place("center"), "-xC -yC -w50% -h50% -B");
        assert_eq!(place("bottom,30%,border-native"), "-xC -y9999 -w100% -h30%");
        assert_eq!(place("left,40"), "-x0 -yC -w40 -h100% -B");
        assert_eq!(place("right,40,10"), "-xR -yC -w40 -h10 -B");
    }

    #[test]
    fn strings_survive_the_way() {
        let parts = [&b"a b"[..], b"", b"c\n'\"", b"\xff", b""];
        let back: Vec<Vec<u8>> = split(&join(parts.into_iter())).map(|s| s.into_vec()).collect();
        assert_eq!(back, parts);
        assert_eq!(assigned("A=b=c".into()), Some(("A".into(), "b=c".into())));
        assert_eq!(assigned("=".into()), None);
    }
}
