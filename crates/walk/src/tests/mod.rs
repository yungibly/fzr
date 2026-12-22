//! Tests of whole walks.
mod git;
mod lists;
mod saved;

use crate::testing::TempDir;
use crate::{Setup, WalkOptions, WalkStats, git::Env, list_with};
use fzr_core::{Cancel, Store};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Rounds of randomised tests; `FZR_TEST_ROUNDS` multiplies them.
fn rounds(n: usize) -> std::ops::Range<u64> {
    let more = std::env::var("FZR_TEST_ROUNDS").ok().and_then(|v| v.parse().ok());
    0..(n * more.unwrap_or(1)) as u64
}

/// Independent of the machine's configuration, with `home` as the user's.
fn setup(home: &Path) -> Setup {
    let env = Env {
        home: Some(home.into()),
        config_home: Some(home.join(".config")),
        ..Env::default()
    };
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
