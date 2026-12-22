//! Tests of whole walks.
mod git;
mod hostile;
mod lists;
mod saved;

use crate::testing::TempDir;
use crate::{SeedKind, Setup, WalkOptions, WalkStats, git::Env, list_with};
use fzr_core::{Cancel, Store};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Seeds for randomised tests. `FZR_TEST_ROUNDS` multiplies their number and
/// `FZR_TEST_SEED` is the first.
fn rounds(n: u64) -> std::ops::Range<u64> {
    let var = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    let first = var("FZR_TEST_SEED").unwrap_or(0);
    first..first + n * var("FZR_TEST_ROUNDS").unwrap_or(1)
}

/// Independent of the machine's configuration, with `home` as the user's.
fn setup(home: &Path) -> Setup {
    let mut env = Env::default();
    env.home = Some(home.into());
    env.config_home = Some(home.join(".config"));
    Setup {
        env,
        cache_dir: None,
        slack: Duration::from_millis(30),
        save_dirs: 0,
        save_time: Duration::ZERO,
        index_bytes: u64::MAX,
    }
}

fn options(root: &Path) -> WalkOptions {
    WalkOptions { roots: vec![root.into()], threads: 3, ..WalkOptions::default() }
}

fn run(opts: &WalkOptions, setup: &Setup) -> (Vec<String>, WalkStats) {
    let store = Store::new();
    let stats = list_with(opts, setup, &store, &Cancel::new(), &|| {}).unwrap();
    let mut paths = Vec::new();
    for c in store.snapshot().chunks {
        let alive = (0..c.len()).filter(|&i| !c.is_dead(i));
        paths.extend(alive.map(|i| String::from_utf8_lossy(c.text(i)).into_owned()));
    }
    paths.sort();
    (paths, stats)
}

/// The list relative to the only root, sorted.
fn listed(opts: &WalkOptions, setup: &Setup) -> Vec<String> {
    let root = format!("{}/", opts.roots[0].display());
    let (paths, _) = run(opts, setup);
    paths.into_iter().map(|p| p.strip_prefix(&root).unwrap().to_owned()).collect()
}

struct Tree {
    dir: TempDir,
    root: PathBuf,
    setup: Setup,
}

/// An empty directory `t` to walk, and next to it an empty home directory.
fn tree(name: &str) -> Tree {
    let dir = TempDir::new(name);
    dir.dir("home/.config/git");
    dir.dir("t");
    Tree { root: dir.path().join("t"), setup: setup(&dir.path().join("home")), dir }
}
