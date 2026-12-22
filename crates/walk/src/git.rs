//! Finds repositories and reads the parts of their configuration that decide
//! which files are ignored.
use crate::glob::Glob;
use crate::hash::{hash, mix};
use crate::ignore::RuleSet;
use crate::index::Index;
use crate::sys::{self, Stamp};
use fzr_core::Pool;
use rustix::fs::CWD;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Ignore files are read up to this size, as git does.
pub const MAX_RULES: u64 = 100 << 20;
const MAX_CONFIG: u64 = 16 << 20;
/// Git gives up on files that include each other in a circle. Every include
/// takes the file's size and `INCLUDE_COST` from this, so that a few small
/// files that name each other many times come to an end too.
const MAX_INCLUDED: usize = 16 << 20;
const INCLUDE_COST: usize = 1 << 10;
/// As in git.
const MAX_DEPTH: usize = 10;

type Contents = Option<Arc<Vec<u8>>>;

/// Where the user keeps configuration and caches.
#[derive(Default)]
pub struct Env {
    pub home: Option<PathBuf>,
    /// Holds `git/config` and `git/ignore`.
    pub config_home: Option<PathBuf>,
    /// `GIT_CONFIG_GLOBAL`: replaces the user's configuration files.
    pub git_global: Option<PathBuf>,
    /// None: `GIT_CONFIG_NOSYSTEM` is set.
    pub git_system: Option<PathBuf>,
    /// Files shared by all repositories.
    files: Mutex<HashMap<PathBuf, Contents>>,
}

impl Env {
    pub fn from_process() -> Env {
        let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = var("HOME");
        let no_system = std::env::var("GIT_CONFIG_NOSYSTEM")
            .is_ok_and(|v| !matches!(v.to_lowercase().as_str(), "" | "0" | "false" | "no" | "off"));
        let system = var("GIT_CONFIG_SYSTEM").unwrap_or_else(|| "/etc/gitconfig".into());
        Env {
            config_home: var("XDG_CONFIG_HOME").or_else(|| Some(home.as_ref()?.join(".config"))),
            git_global: var("GIT_CONFIG_GLOBAL"),
            git_system: (!no_system).then_some(system),
            home,
            files: Mutex::default(),
        }
    }

    /// Reads a file that many repositories share, once.
    fn shared(&self, path: &Path) -> Contents {
        let mut files = self.files.lock().unwrap();
        if let Some(c) = files.get(path) {
            return c.clone();
        }
        let c = sys::read_file(CWD, path, true, MAX_RULES).map(Arc::new);
        files.insert(path.to_path_buf(), c.clone());
        c
    }

    fn expand(&self, path: &[u8]) -> Option<PathBuf> {
        match path.strip_prefix(b"~/") {
            Some(rest) => Some(self.home.as_ref()?.join(OsStr::from_bytes(rest))),
            None => Some(OsStr::from_bytes(path).into()),
        }
    }
}

/// A repository with a work tree.
pub struct Repo {
    /// Length of the work tree's absolute path with a final slash.
    pub top: usize,
    git_dir: PathBuf,
    /// Ignores ASCII case (`core.ignoreCase`).
    pub fold: bool,
    sha256: bool,
    /// `.git/info/exclude`, then the user's own excludes file.
    pub excludes: Vec<Arc<RuleSet>>,
    /// The index file as it was when the repository was opened.
    pub index_stamp: Stamp,
    index: OnceLock<Option<Index>>,
}

impl Repo {
    /// Opens the repository whose work tree is `dir`, an absolute path that
    /// contains a `.git`. None if git would not recognise it.
    pub fn open(dir: &Path, env: &Env) -> Option<Repo> {
        let dot_git = dir.join(".git");
        let git_dir = match sys::read_file(CWD, &dot_git, true, 1 << 20) {
            Some(text) => {
                let path = text.strip_prefix(b"gitdir:")?.trim_ascii();
                dir.join(OsStr::from_bytes(path))
            }
            None => dot_git,
        };
        // Linked work trees share all but a few files with the main one.
        let common = match sys::read_file(CWD, &git_dir.join("commondir"), true, 1 << 20) {
            Some(text) => git_dir.join(OsStr::from_bytes(text.trim_ascii_end())),
            None => git_dir.clone(),
        };
        let exists = |p: PathBuf| p.symlink_metadata().is_ok();
        if !exists(git_dir.join("HEAD")) || !exists(common.join("objects")) || !exists(common.join("refs")) {
            return None;
        }
        let mut config = Config::new(env, &git_dir);
        config.load_all(&common);
        let mut top = dir.as_os_str().len();
        top += !dir.as_os_str().as_bytes().ends_with(b"/") as usize;
        let excludes_file = match config.excludes {
            Some(p) => Some(dir.join(p)),
            None => env.config_home.as_ref().map(|c| c.join("git/ignore")),
        };
        let private = sys::read_file(CWD, &common.join("info/exclude"), true, MAX_RULES);
        let texts = [private.map(Arc::new), excludes_file.and_then(|p| env.shared(&p))];
        let rules = |t: Arc<Vec<u8>>| Arc::new(RuleSet::parse(&t, top, config.fold));
        Some(Repo {
            top,
            excludes: texts.into_iter().flatten().map(rules).collect(),
            fold: config.fold,
            sha256: config.sha256,
            index_stamp: sys::stat_path(&git_dir.join("index")).map_or(Stamp::default(), |s| Stamp::new(&s)),
            git_dir,
            index: OnceLock::new(),
        })
    }

    /// The paths git tracks, read when first asked for. None if the index
    /// cannot be read.
    pub fn index(&self, pool: &Pool) -> Option<&Index> {
        self.index.get_or_init(|| Index::load(&self.git_dir, self.sha256, pool)).as_ref()
    }

    /// Tells repositories apart.
    pub fn name(&self) -> u64 {
        hash(self.git_dir.as_os_str().as_bytes())
    }

    /// Identifies everything but the index that decides what is ignored,
    /// apart from the `.gitignore` files.
    pub fn id(&self) -> u64 {
        self.excludes.iter().fold(mix(self.name(), self.fold as u64), |h, r| mix(h, r.id()))
    }
}

struct Config<'a> {
    env: &'a Env,
    git_dir: &'a Path,
    excludes: Option<PathBuf>,
    fold: bool,
    sha256: bool,
    worktree: bool,
    /// What is left of [`MAX_INCLUDED`].
    left: usize,
}

impl<'a> Config<'a> {
    fn new(env: &'a Env, git_dir: &'a Path) -> Config<'a> {
        let (fold, sha256, worktree) = Default::default();
        Config { env, git_dir, excludes: None, fold, sha256, worktree, left: MAX_INCLUDED }
    }

    /// Later files override earlier ones.
    fn load_all(&mut self, common: &Path) {
        let env = self.env;
        if let Some(p) = &env.git_system {
            self.load(p, 0);
        }
        if let Some(p) = &env.git_global {
            self.load(p, 0);
        } else {
            if let Some(c) = &env.config_home {
                self.load(&c.join("git/config"), 0);
            }
            if let Some(h) = &env.home {
                self.load(&h.join(".gitconfig"), 0);
            }
        }
        // Not shared: every repository has its own.
        let own = |c: &mut Self, p: PathBuf| {
            if let Some(text) = sys::read_file(CWD, &p, true, MAX_CONFIG) {
                c.apply(&text, &p, 0);
            }
        };
        own(self, common.join("config"));
        if self.worktree {
            own(self, self.git_dir.join("config.worktree"));
        }
    }

    fn load(&mut self, path: &Path, depth: usize) {
        if let Some(text) = self.env.shared(path) {
            self.apply(&text, path, depth);
        }
    }

    fn include(&mut self, path: &Path, depth: usize) {
        if depth > MAX_DEPTH {
            self.left = 0;
        } else if let Some(text) = self.env.shared(path) {
            self.left = self.left.saturating_sub(text.len() + INCLUDE_COST);
            self.apply(&text, path, depth);
        }
    }

    fn apply(&mut self, text: &[u8], file: &Path, depth: usize) {
        parse_config(text, &mut |section, sub, key, value| {
            let on = !matches!(
                value.map(|v| v.to_ascii_lowercase()).as_deref(),
                Some(b"" | b"0" | b"false" | b"no" | b"off")
            );
            match (section, key) {
                (b"core", b"excludesfile") => {
                    self.excludes = value.and_then(|v| self.env.expand(v));
                }
                (b"core", b"ignorecase") => self.fold = on,
                (b"extensions", b"worktreeconfig") => self.worktree = on,
                (b"extensions", b"objectformat") => self.sha256 = value == Some(b"sha256"),
                (b"include" | b"includeif", b"path") if self.left > 0 => {
                    let wanted = section == b"include" || self.condition(sub, file);
                    if wanted && let Some(p) = value.and_then(|v| self.env.expand(v)) {
                        let p = file.parent().unwrap_or(Path::new("/")).join(p);
                        self.include(&p, depth + 1);
                    }
                }
                _ => {}
            }
        });
    }

    fn condition(&self, cond: &[u8], file: &Path) -> bool {
        let (kind, pattern) = match cond.iter().position(|&b| b == b':') {
            Some(i) => (&cond[..i], &cond[i + 1..]),
            None => return false,
        };
        let mut pattern = pattern.to_vec();
        if pattern.ends_with(b"/") {
            pattern.extend(b"**");
        }
        match kind {
            b"gitdir" | b"gitdir/i" => {
                if let Some(rest) = pattern.strip_prefix(b"./") {
                    let dir = file.parent().unwrap_or(Path::new("/"));
                    pattern = dir.join(OsStr::from_bytes(rest)).into_os_string().into_encoded_bytes();
                } else if pattern.starts_with(b"~/") {
                    let Some(p) = self.env.expand(&pattern) else { return false };
                    pattern = p.into_os_string().into_encoded_bytes();
                } else if !pattern.starts_with(b"/") {
                    pattern.splice(0..0, *b"**/");
                }
                let Some(g) = Glob::new(&pattern, kind == b"gitdir/i") else { return false };
                let real = self.git_dir.canonicalize();
                g.matches(self.git_dir.as_os_str().as_bytes())
                    || real.is_ok_and(|p| g.matches(p.as_os_str().as_bytes()))
            }
            b"onbranch" => {
                let head = sys::read_file(CWD, &self.git_dir.join("HEAD"), true, 1 << 16);
                let Some(head) = head else { return false };
                let branch = head.trim_ascii_end().strip_prefix(b"ref: refs/heads/");
                branch.is_some_and(|b| Glob::new(&pattern, false).is_some_and(|g| g.matches(b)))
            }
            _ => false,
        }
    }
}

/// Gets section, subsection, key and value of a setting.
type OnSetting<'a> = dyn FnMut(&[u8], &[u8], &[u8], Option<&[u8]>) + 'a;

/// Calls `f` for every setting, section and key in lower case; a key alone has
/// no value. Stops at a syntax error.
fn parse_config(text: &[u8], f: &mut OnSetting) {
    let text = text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text);
    let mut it = text.iter().copied().filter(|&b| b != b'\r').peekable();
    let (mut section, mut sub) = (Vec::new(), Vec::new());
    while let Some(b) = it.next() {
        match b {
            b if b.is_ascii_whitespace() => {}
            b'#' | b';' => while it.next_if(|&b| b != b'\n').is_some() {},
            b'[' => {
                section.clear();
                sub.clear();
                while let Some(b) = it.next_if(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.')) {
                    section.push(b.to_ascii_lowercase());
                }
                while it.next_if(|b| matches!(b, b' ' | b'\t')).is_some() {}
                if it.next_if_eq(&b'"').is_some() {
                    loop {
                        match it.next() {
                            Some(b'"') => break,
                            Some(b'\\') => sub.extend(it.next()),
                            Some(b) if b != b'\n' => sub.push(b),
                            _ => return,
                        }
                    }
                }
                if it.next() != Some(b']') {
                    return;
                }
            }
            b if b.is_ascii_alphabetic() => {
                let mut key = vec![b.to_ascii_lowercase()];
                while let Some(b) = it.next_if(|b| b.is_ascii_alphanumeric() || *b == b'-') {
                    key.push(b.to_ascii_lowercase());
                }
                while it.next_if(|b| matches!(b, b' ' | b'\t')).is_some() {}
                match it.next() {
                    None | Some(b'\n') => f(&section, &sub, &key, None),
                    Some(b'=') => match config_value(&mut it) {
                        Some(v) => f(&section, &sub, &key, Some(&v)),
                        None => return,
                    },
                    Some(b'#' | b';') => {
                        while it.next_if(|&b| b != b'\n').is_some() {}
                        f(&section, &sub, &key, None);
                    }
                    _ => return,
                }
            }
            _ => return,
        }
    }
}

/// Reads a value up to the end of its line, undoing quotes and escapes.
fn config_value(it: &mut impl Iterator<Item = u8>) -> Option<Vec<u8>> {
    let mut v = Vec::new();
    // Length without trailing blanks that are outside quotes.
    let mut end = 0;
    let (mut quoted, mut comment) = (false, false);
    loop {
        match it.next() {
            None | Some(b'\n') if quoted => return None,
            None | Some(b'\n') => break,
            Some(_) if comment => {}
            Some(b' ' | b'\t') if !quoted && v.is_empty() => {}
            Some(b @ (b' ' | b'\t')) if !quoted => v.push(b),
            Some(b'#' | b';') if !quoted => comment = true,
            Some(b'"') => {
                quoted = !quoted;
                end = v.len();
            }
            Some(b) => {
                match b {
                    b'\\' => match it.next()? {
                        b'\n' => continue,
                        b't' => v.push(b'\t'),
                        b'n' => v.push(b'\n'),
                        b'b' => v.push(8),
                        c @ (b'\\' | b'"') => v.push(c),
                        _ => return None,
                    },
                    b => v.push(b),
                }
                end = v.len();
            }
        }
    }
    v.truncate(end);
    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        parse_config(text.as_bytes(), &mut |section, sub, key, value| {
            let show = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
            let value = value.map_or("-".into(), |v| format!("<{}>", show(v)));
            out.push(format!("{}|{}|{}{value}", show(section), show(sub), show(key)));
        });
        out
    }

    #[test]
    fn config_syntax() {
        assert_eq!(settings("[core] excludesFile = a\n"), ["core||excludesfile<a>"]);
        let text = "\u{feff}# c\n[Core \"Sub \\\"x\"]\r\n\tA=\" b \" c  ; d\n B\n[x.Y]c-d = e\\\n f\\t\n";
        assert_eq!(settings(text), ["core|Sub \"x|a< b  c>", "core|Sub \"x|b-", "x.y||c-d<e f\t>"]);
        assert_eq!(settings("[a]b=1\n[c\nd=2\n"), ["a||b<1>"]);
        assert_eq!(settings("[a]b=\"1\nc=2\n"), Vec::<String>::new());
    }
}
