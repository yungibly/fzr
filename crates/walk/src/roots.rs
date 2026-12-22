//! The directories a walk starts from, and the ignore rules that hold there.
use crate::git::{self, Env, Repo};
use crate::ignore::{RuleSet, Rules};
use crate::seed::{Publisher, Seed, Text};
use crate::sys::{self, Dir, Id, Kind, Stamp};
use crate::{Filter, WalkOptions};
use rustix::fs::CWD;
use std::collections::HashMap;
use std::ffi::OsStr;
use std::io;
use std::os::fd::{AsFd, BorrowedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Further roots are not kept open, so that any number of them fits within the
/// limit on descriptors (256 by default on macOS).
const OPEN: usize = 32;

pub struct Root {
    /// What the paths below start with: `dir/`, `/`, or nothing for `.`.
    pub print: Vec<u8>,
    dir: Option<Dir>,
    /// Absolute, free of symbolic links, ending in a slash.
    pub real: Vec<u8>,
    /// `real` and all directories above it. Links to them are not listed.
    pub above: Vec<Id>,
    /// The directories above it going by the path as given. Links to them are
    /// not followed.
    pub outer: Vec<Id>,
    pub scope: Arc<Scope>,
}

/// What a directory's entries have in common with those of its parent, unless
/// an ignore file or a repository begins there.
pub struct Scope {
    /// Index of the root.
    pub root: usize,
    pub rules: Rules,
    /// `rules.id()`.
    pub id: u64,
}

impl Scope {
    pub fn new(root: usize, rules: Rules) -> Arc<Scope> {
        let id = rules.id();
        Arc::new(Scope { root, rules, id })
    }

    /// The scope inside a subdirectory that git ignores.
    pub fn excluded(&self) -> Arc<Scope> {
        Scope::new(self.root, Rules { excluded: true, ..self.rules.clone() })
    }
}

/// Repositories met so far, by their work tree's absolute path.
pub struct Repos<'a> {
    env: &'a Env,
    open: Mutex<HashMap<PathBuf, Option<Arc<Repo>>>>,
}

impl<'a> Repos<'a> {
    pub fn new(env: &'a Env) -> Repos<'a> {
        Repos { env, open: Mutex::default() }
    }

    /// `dir` may end in a slash.
    pub fn at(&self, dir: &[u8]) -> Option<Arc<Repo>> {
        let dir = Path::new(OsStr::from_bytes(match dir {
            [rest @ .., b'/'] if !rest.is_empty() => rest,
            _ => dir,
        }));
        if let Some(r) = self.open.lock().unwrap().get(dir) {
            return r.clone();
        }
        let repo = Repo::open(dir, self.env).map(Arc::new);
        self.open.lock().unwrap().entry(dir.to_path_buf()).or_insert(repo).clone()
    }

    /// Names of repositories and the state their index is in, unless that
    /// changed after `racy_from`.
    pub fn indexes(&self, racy_from: i64) -> Vec<[u64; 2]> {
        let open = self.open.lock().unwrap();
        let settled = open.values().flatten().filter(|r| !r.index_stamp.is_racy(racy_from));
        settled.map(|r| [r.name(), r.index_stamp.hash()]).collect()
    }
}

/// Opens the roots up to the first that does not exist, and returns its error.
/// Roots that are files are returned as items.
pub fn open(opts: &WalkOptions, filter: &Filter, repos: &Repos) -> (Vec<Root>, Text, Option<io::Error>) {
    let mut roots = Vec::new();
    let mut files = Text::new();
    for path in &opts.roots {
        let st = match sys::stat_path(path) {
            Ok(st) => st,
            Err(e) => return (roots, files, Some(e.into())),
        };
        let mut print = path.as_os_str().as_bytes();
        while print.len() > 1 && print.ends_with(b"/") {
            print = &print[..print.len() - 1];
        }
        while let Some(rest) = print.strip_prefix(b"./") {
            print = rest;
        }
        if Kind::of(&st) != Kind::Dir {
            if opts.files {
                files.push(print, b"");
            }
            continue;
        }
        let print = if print == b"." { Vec::new() } else { print.to_vec() };
        let name_at = print.iter().rposition(|&b| b == b'/').map_or(0, |i| i + 1);
        let (dir, name) = print.split_at(name_at);
        if !print.is_empty() && !filter.keeps(dir, name) {
            continue;
        }
        let print = if print.is_empty() || print == b"/" { print } else { [&print, &b"/"[..]].concat() };
        let opened = Dir::open_path(path).map_err(io::Error::from);
        let Ok((dir, real)) = opened.and_then(|d| Ok((d, path.canonicalize()?))) else {
            // Exists but cannot be read.
            if opts.dirs && !print.is_empty() {
                files.push(&print, b"");
            }
            continue;
        };
        let ids = |paths: std::path::Ancestors| {
            let or_dot = |p: &Path| if p == Path::new("") { Path::new(".").into() } else { p.to_path_buf() };
            let stats = paths.filter_map(|p| sys::stat_path(&or_dot(p)).ok());
            stats.map(|st| Stamp::new(&st).id()).collect::<Vec<Id>>()
        };
        let (above, outer) = match opts.follow {
            true => (ids(real.ancestors()), ids(path.ancestors())),
            false => Default::default(),
        };
        let rules = if opts.ignore_files { rules_above(&real, repos) } else { Rules::default() };
        let mut real = real.into_os_string().into_encoded_bytes();
        if !real.ends_with(b"/") {
            real.push(b'/');
        }
        let scope = Scope::new(roots.len(), rules);
        let dir = (roots.len() < OPEN).then_some(dir);
        roots.push(Root { print, dir, real, above, outer, scope });
    }
    (roots, files, None)
}

/// The innermost repository that contains `dir` as part of its work tree, but
/// is not `dir` itself, with its work tree's path.
fn repo_above<'p>(dir: &'p Path, repos: &Repos) -> Option<(Arc<Repo>, &'p Path)> {
    let mut below = dir;
    for up in dir.ancestors().skip(1) {
        if below.file_name() == Some(OsStr::new(".git")) {
            return None;
        }
        if let Some(repo) = repos.at(up.as_os_str().as_bytes()) {
            return Some((repo, up));
        }
        below = up;
    }
    None
}

/// The rules that hold in `dir` because of ignore files in the directories
/// above it. Whether the rules ignore `dir` itself does not matter: somebody
/// asked for it.
fn rules_above(dir: &Path, repos: &Repos) -> Rules {
    let mut rules = Rules::default();
    let (repo, top) = repo_above(dir, repos).unzip();
    let mut ups: Vec<&Path> = dir.ancestors().skip(1).collect();
    ups.reverse();
    for up in ups {
        let len = up.as_os_str().len();
        let base = len + !up.as_os_str().as_bytes().ends_with(b"/") as usize;
        rules.dot.extend(rule_file(&up.join(".ignore"), base, None));
        if let (Some(repo), Some(top)) = (&repo, top)
            && up.starts_with(top)
        {
            rules.git.extend(rule_file(&up.join(".gitignore"), base, Some(repo)));
        }
    }
    rules.repo = repo;
    rules
}

fn rule_file(path: &Path, base: usize, repo: Option<&Repo>) -> Option<Arc<RuleSet>> {
    let text = sys::read_file(CWD, path, repo.is_none(), git::MAX_RULES)?;
    let set = RuleSet::parse(&text, base, repo.is_some_and(|r| r.fold));
    (!set.is_empty()).then(|| Arc::new(set))
}

impl Root {
    /// How to reach what is below: the directory to start from, and what to
    /// put before the path.
    pub fn base(&self) -> (BorrowedFd<'_>, &[u8]) {
        match &self.dir {
            Some(dir) => (dir.as_fd(), b""),
            None => (CWD, &self.real),
        }
    }

    /// Publishes what git tracks here if there is an index of at least
    /// `min_bytes`.
    pub fn seed_from_index(
        &self,
        repos: &Repos,
        min_bytes: u64,
        filter: &Filter,
        publish: &Publisher,
    ) -> Option<Seed> {
        let here = Path::new(OsStr::from_bytes(&self.real));
        let repo = repos.at(&self.real).or_else(|| Some(repo_above(here, repos)?.0))?;
        if repo.index_stamp.size < min_bytes.max(1) {
            return None;
        }
        let seed =
            Seed::from_index(repo.index(publish.pool)?, &self.real[repo.top..], &self.print, filter, publish);
        (!seed.dirs.is_empty()).then_some(seed)
    }
}
