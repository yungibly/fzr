//! Lists files as fzf's `--walker` does, in parallel, and as an option leaves
//! out what git ignores. A list saved by an earlier run, or the paths in git's
//! index, are published before the walk begins; the walk then corrects them.
mod git;
mod glob;
mod hash;
mod ignore;
mod index;
mod roots;
mod saved;
mod seed;
mod sys;
#[cfg(test)]
mod testing;
#[cfg(test)]
mod tests;
mod walk;

use fzr_core::{Cancel, Pool, Store};
use seed::{Publisher, Seed};
use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct WalkOptions {
    /// Directories to list, one after the other.
    pub roots: Vec<PathBuf>,
    pub files: bool,
    /// List directories too, with a slash at the end.
    pub dirs: bool,
    /// Enter directories whose name starts with a dot. Files with such names
    /// are always listed.
    pub hidden: bool,
    /// Enter directories through symbolic links. Without this, links to
    /// directories are not listed.
    pub follow: bool,
    /// Leave out what `.gitignore` files, `.git/info/exclude` and the user's
    /// global excludes file say in a git repository, unless it is tracked, and
    /// what `.ignore` files say anywhere. Also leaves out everything called
    /// `.git`.
    pub ignore_files: bool,
    /// Directories not to enter: names, or paths with a slash inside that
    /// match the end of a directory's path.
    pub skip: Vec<String>,
    /// Save long lists, and start with the saved one next time.
    pub cache: bool,
    /// 0 picks a number that suits the machine.
    pub threads: usize,
}

impl Default for WalkOptions {
    /// As fzf without options.
    fn default() -> Self {
        WalkOptions {
            roots: vec![".".into()],
            files: true,
            dirs: false,
            hidden: true,
            follow: true,
            ignore_files: false,
            skip: vec![".git".into(), "node_modules".into()],
            cache: false,
            threads: 0,
        }
    }
}

/// Where the paths came from that were published before the walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedKind {
    /// A list saved by an earlier run.
    Snapshot,
    GitIndex,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    pub seeded: Option<SeedKind>,
    /// Items the walk appended.
    pub added: usize,
    /// Seeded items the walk killed.
    pub removed: usize,
    pub dirs_read: usize,
    /// Directories that had not changed since the list was saved.
    pub dirs_reused: usize,
    /// Whether the list was saved for the next run.
    pub saved: bool,
}

/// Appends paths, relative as fzf prints them. A saved list or the git index
/// is appended first if available; the walk then adds what is missing and
/// kills what is gone, so the final set equals a fresh walk.
///
/// Directories that cannot be read count as empty. As in fzf, a root that does
/// not exist ends the listing with an error, after the roots before it. If
/// cancelled, returns early with what was done.
pub fn list(
    opts: &WalkOptions,
    store: &Store,
    cancel: &Cancel,
    progress: &(dyn Fn() + Sync),
) -> io::Result<WalkStats> {
    list_with(opts, &Setup::from_process(), store, cancel, progress)
}

/// Everything besides the options that [`list`] depends on.
struct Setup {
    env: git::Env,
    cache_dir: Option<PathBuf>,
    /// Times this close to the start of the walk do not prove that a directory
    /// is unchanged: clocks tick slowly, some file systems only every second
    /// or two.
    slack: Duration,
    /// Lists are saved if they have this many directories or took this long.
    save_dirs: usize,
    save_time: Duration,
    /// Smaller git index files are not worth publishing ahead of the walk.
    index_bytes: u64,
}

impl Setup {
    fn from_process() -> Setup {
        Setup {
            env: git::Env::from_process(),
            cache_dir: saved::cache_dir(),
            slack: Duration::from_secs(2),
            save_dirs: 2000,
            save_time: Duration::from_millis(50),
            index_bytes: 1 << 20,
        }
    }
}

fn default_threads() -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    if cfg!(target_vendor = "apple") {
        // More threads only wait for each other in the kernel.
        return match cpus {
            ..=8 => 4,
            9 | 10 => 6,
            _ => 10,
        };
    }
    cpus.clamp(4, 32)
}

fn list_with(
    opts: &WalkOptions,
    setup: &Setup,
    store: &Store,
    cancel: &Cancel,
    progress: &(dyn Fn() + Sync),
) -> io::Result<WalkStats> {
    let start = Instant::now();
    let racy_from = racy_from(setup.slack);
    let filter = Filter::new(opts);
    let pool = Pool::new(if opts.threads == 0 { default_threads() } else { opts.threads });
    let publish = Publisher { store, pool: &pool, progress };
    let repos = roots::Repos::new(&setup.env);
    let (roots, single_files, error) = roots::open(opts, &filter, &repos);
    if !single_files.items.is_empty() {
        store.push(single_files.into_builder());
        progress();
    }

    let mut kind = None;
    let mut seed = Seed::default();
    let cache = setup.cache_dir.as_ref().filter(|_| opts.cache && error.is_none() && !roots.is_empty());
    let cache = cache.map(|dir| saved::Place::new(dir, opts, &roots));
    if let Some(s) = cache.as_ref().and_then(|c| c.load(&roots, &publish)) {
        (kind, seed) = (Some(SeedKind::Snapshot), s);
    } else if let [root] = &roots[..]
        && opts.files
        && let Some(s) = root.seed_from_index(&repos, setup.index_bytes, &filter, &publish)
    {
        (kind, seed) = (Some(SeedKind::GitIndex), s);
    }

    let walk = walk::Walk::new(walk::Input {
        opts,
        filter: &filter,
        repos: &repos,
        roots: &roots,
        seed: &seed,
        publish: &publish,
        cancel,
        racy_from: cache.is_some().then_some(racy_from),
    });
    let (mut stats, stale, records) = walk.run();
    stats.seeded = kind;
    if let Some(cache) = cache
        && !cancel.is_cancelled()
    {
        let dirs = stats.dirs_read + stats.dirs_reused;
        let worth_it = match kind {
            // Few changes are found quickly next time; writing a large list
            // for them would not be.
            Some(SeedKind::Snapshot) => stale > dirs / 500,
            _ => dirs >= setup.save_dirs || start.elapsed() >= setup.save_time,
        };
        if worth_it {
            stats.saved = cache.save(&seed, &records, &repos.indexes(racy_from), roots.len(), &pool).is_ok();
        }
    }
    match error {
        Some(e) => Err(e),
        None => Ok(stats),
    }
}

/// Nanoseconds since the epoch, `slack` ago.
fn racy_from(slack: Duration) -> i64 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    now.saturating_sub(slack).as_nanos() as i64
}

/// Decides by name which directories to enter. Ported from fzf (see NOTICE).
struct Filter {
    hidden: bool,
    names: Vec<Vec<u8>>,
    /// Whole paths.
    paths: Vec<Vec<u8>>,
    /// Ends of paths, each starting with a slash.
    ends: Vec<Vec<u8>>,
}

impl Filter {
    fn new(opts: &WalkOptions) -> Filter {
        let mut f = Filter { hidden: opts.hidden, names: vec![], paths: vec![], ends: vec![] };
        for s in opts.skip.iter().map(|s| s.as_bytes()).filter(|s| !s.is_empty()) {
            if s[0] == b'/' {
                f.ends.push(s.to_vec());
            } else if s.contains(&b'/') {
                f.paths.push(s.to_vec());
                f.ends.push([b"/", s].concat());
            } else {
                f.names.push(s.to_vec());
            }
        }
        f
    }

    /// Whether to list and enter the directory `name` in `dir`, a printed path
    /// that ends in a slash or is empty.
    fn keeps(&self, dir: &[u8], name: &[u8]) -> bool {
        let is_end = |end: &[u8]| {
            let split = end.len().checked_sub(name.len());
            split.is_some_and(|n| &end[n..] == name && dir.ends_with(&end[..n]))
        };
        let is_path = |p: &[u8]| p.len() == dir.len() + name.len() && is_end(p);
        (self.hidden || name.first() != Some(&b'.') || name == b"..")
            && !self.names.iter().any(|n| n == name)
            && !self.paths.iter().any(|p| is_path(p))
            && !self.ends.iter().any(|e| is_end(e))
    }
}
