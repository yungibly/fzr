//! `--popup`: runs the finder in a popup of tmux and hands over what it
//! prints. Placement is ported from fzf's tmux.go.
//!
//! The two processes share a private directory. `start` has the arguments and
//! the environment, `input` is a pipe with the standard input, and the finder
//! leaves `output`, and `message` or `become` if there is any.
use crate::border::Border;
use crate::env::Env;
use crate::options::{self, Options, Popup, Position, Quad, Size};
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

/// Where the shell integration of fzf runs `fzf-tmux [LAYOUT] -- [OPTIONS]`,
/// ours has `--fzf-tmux` in front of the same arguments. Leaves the options in
/// `args` and returns the popup that comes nearest to the layout.
pub fn like_fzf_tmux(args: &mut Vec<OsString>) -> Result<Option<Popup>, String> {
    if args.first().is_none_or(|a| a != "--fzf-tmux") {
        return Ok(None);
    }
    let mut position = "bottom";
    let mut sizes = vec!["50%".to_owned()];
    let mut at = None;
    let mut rest = args.split_off(1).into_iter().peekable();
    args.clear();
    while let Some(arg) = rest.next().filter(|a| a != "--") {
        let text = arg.to_string_lossy();
        let Some((letter, attached)) = text.strip_prefix('-').and_then(|s| {
            let letter = s.chars().next().filter(|c| "pwhxydulr".contains(*c))?;
            Some((letter, &s[1..]))
        }) else {
            args.push(arg);
            continue;
        };
        position = match letter {
            'd' => "bottom",
            'u' => "top",
            'l' => "left",
            'r' => "right",
            _ => "center",
        };
        if position != "center" {
            (sizes, at) = (vec!["50%".into()], None);
        } else if at.is_none() {
            (sizes, at) = (vec!["50%".into(); 2], Some(["C".to_owned(), "C".to_owned()]));
        }
        let valid = |s: &str| {
            let letter = matches!(letter, 'x' | 'y') && matches!(s.as_bytes(), [b'A'..=b'Z']);
            letter || !s.is_empty() && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'%' | b','))
        };
        let value = match attached {
            "" => rest.next_if(|s| valid(&s.to_string_lossy())).map(|s| s.to_string_lossy().into_owned()),
            _ => Some(attached.to_owned()).filter(|s| valid(s)),
        };
        let Some(value) = value else { continue };
        match (letter, &mut at) {
            ('p', _) => {
                let ends = (value.split(',').next(), value.rsplit(',').next());
                sizes = [ends.0, ends.1].into_iter().flatten().map(str::to_owned).collect();
            }
            ('h', _) => sizes[1] = value,
            ('x', Some(at)) => at[0] = value,
            ('y', Some(at)) => at[1] = value,
            _ => sizes[0] = value,
        }
    }
    args.extend(rest);
    let mut popup = options::parse_popup(Some(&format!("{position},{}", sizes.join(","))), usize::MAX)?;
    popup.at = at;
    Ok(Some(popup))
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
    let (x, y) = match (&p.at, p.position) {
        (Some([x, y]), _) => (x.as_str(), y.as_str()),
        (_, Position::Up) => ("C", "0"),
        (_, Position::Down) => ("C", "9999"),
        (_, Position::Left) => ("0", "C"),
        (_, Position::Right) => ("R", "C"),
        _ => ("C", "C"),
    };
    let size = |s: Size| format!("{}{}", s.value as i64, if s.percent { "%" } else { "" });
    let mut out = vec![format!("-x{x}"), format!("-y{y}"), format!("-w{}", size(p.width)), format!("-h{}", size(p.height))];
    if !p.native_border {
        out.push("-B".into());
    }
    out
}

/// tmux refuses a popup that is larger than the terminal.
fn fit(popup: &mut Popup) {
    let sizes = [&mut popup.width, &mut popup.height];
    if sizes.iter().all(|s| s.percent) {
        return;
    }
    let ask = ["display-message", "-p", "#{client_width} #{client_height}"];
    let answer = Command::new("tmux").args(ask).output().map_or(Vec::new(), |o| o.stdout);
    let answer = String::from_utf8_lossy(&answer);
    for (size, limit) in sizes.into_iter().zip(answer.split_whitespace()) {
        let limit = limit.parse().unwrap_or(f64::MAX);
        if !size.percent && size.value > limit {
            size.value = limit;
        }
    }
}

/// tmux expands formats in the directory, and ends a command at an argument
/// that ends in `;`.
fn in_format(path: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = path.iter().flat_map(|&b| if b == b'#' { vec![b, b] } else { vec![b] }).collect();
    if out.last() == Some(&b';') {
        out.insert(out.len() - 1, b'\\');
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
    let popup = &mut o.popup.clone().expect("a popup is wanted");
    fit(popup);
    let id = std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos());
    let dir = Directory(std::env::temp_dir().join(format!("fzr-popup-{}-{id:x}", std::process::id())));
    // Fails if there is anything already, even a symbolic link.
    fs::DirBuilder::new().mode(0o700).create(&dir.0)?;

    let args = arguments(o, popup, args);
    let env = assignments(std::env::vars_os());
    let count = args.len().to_string();
    let start = [count.as_bytes()].into_iter().chain(args.iter().map(|a| a.as_bytes())).chain(env.iter().map(|e| &e[..]));
    fs::write(dir.0.join("start"), join(start))?;
    if !stdin_is_tty && !o.force_tty_in {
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
    let here = in_format(&here);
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
    fn layouts_of_fzf_tmux() {
        // What fzf-tmux 0.76.0 hands to tmux, for popups to the letter.
        let translate = |line: &str| {
            let mut args = ["--fzf-tmux"].into_iter().chain(line.split_whitespace()).map(OsString::from).collect();
            let popup = like_fzf_tmux(&mut args).unwrap().unwrap();
            let args: Vec<&str> = args.iter().map(|a| a.to_str().unwrap()).collect();
            [placement(&popup).join(" ").trim_end_matches(" -B"), &args.join(" ")].join(" | ")
        };
        assert_eq!(translate(""), "-xC -y9999 -w100% -h50% | ");
        assert_eq!(translate("-d40% -- -m"), "-xC -y9999 -w100% -h40% | -m");
        assert_eq!(translate("-d 15 -- -p a -- b"), "-xC -y9999 -w100% -h15 | -p a -- b");
        assert_eq!(translate("-u 30% --"), "-xC -y0 -w100% -h30% | ");
        assert_eq!(translate("-l 30 --"), "-x0 -yC -w30 -h100% | ");
        assert_eq!(translate("-r --reverse -- -q -d"), "-xR -yC -w50% -h100% | --reverse -q -d");
        assert_eq!(translate("-p"), "-xC -yC -w50% -h50% | ");
        assert_eq!(translate("-p 80% --"), "-xC -yC -w80% -h80% | ");
        assert_eq!(translate("-p80%,60 --"), "-xC -yC -w80% -h60 | ");
        assert_eq!(translate("-w 62% -h 38% -m"), "-xC -yC -w62% -h38% | -m");
        assert_eq!(translate("-h 38% -xR -y S --"), "-xR -yS -w50% -h38% | ");
        assert_eq!(translate("-p -x 3 -y0 --"), "-x3 -y0 -w50% -h50% | ");
        // The last one decides, but adds to a popup.
        assert_eq!(translate("-p 80% -d --"), "-xC -y9999 -w100% -h50% | ");
        assert_eq!(translate("-l 20 -x 5 -p 90%,70% --"), "-x5 -yC -w90% -h70% | ");
        // Not a size, as in FZF_TMUX_HEIGHT=~40%.
        assert_eq!(translate("-d~40% --"), "-xC -y9999 -w100% -h50% | ");

        let mut args = vec!["--fzf-tmux".into(), "-p%".into()];
        assert!(like_fzf_tmux(&mut args).is_err_and(|e| e.contains("invalid popup option")));
        let mut args = vec!["-d".into(), "--fzf-tmux".into()];
        assert_eq!((like_fzf_tmux(&mut args), args.len()), (Ok(None), 2));
    }

    #[test]
    fn directories_that_mean_something_to_tmux() {
        assert_eq!(in_format(b"/a;/#(b)#;"), b"/a;/##(b)##\\;");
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
