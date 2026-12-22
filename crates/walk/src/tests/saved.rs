//! Saved lists: whatever happens between two runs, starting from the saved
//! list must give the same result as walking afresh.
use super::*;
use crate::testing::Rng;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::process::Command;
use std::time::SystemTime;

impl Tree {
    fn cache(&self) -> PathBuf {
        self.dir.path().join("home/.cache/fzr")
    }
    /// A setup for one run, as files outside the tree are read once per setup.
    fn fresh(&self) -> Setup {
        setup(&self.dir.path().join("home"))
    }
    fn caching(&self) -> Setup {
        Setup { cache_dir: Some(self.cache()), ..self.fresh() }
    }
    fn saved_files(&self) -> Vec<PathBuf> {
        fs::read_dir(self.cache()).map_or(vec![], |d| d.flatten().map(|e| e.path()).collect())
    }
    fn run_git(&self, dir: &str, args: &[&str]) {
        let _ = Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(self.root.join(dir))
            .env("HOME", self.dir.path().join("home"))
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output();
    }
}

/// Longer than `Setup::slack` in tests, so that what was written before counts
/// as settled.
fn settle() {
    std::thread::sleep(Duration::from_millis(45));
}

fn caching_options(root: &Path) -> WalkOptions {
    WalkOptions { cache: true, ..options(root) }
}

fn saved_tree(name: &str) -> Tree {
    let t = tree(name);
    for i in 0..200 {
        t.dir.file(&format!("t/d{}/s{}/file{i}", i % 10, i % 30), "");
    }
    settle();
    t
}

#[test]
fn an_unchanged_tree_is_not_read_again() {
    let t = saved_tree("same");
    let opts = caching_options(&t.root);
    let (first, stats) = run(&opts, &t.caching());
    assert!(stats.saved && stats.seeded.is_none() && first.len() == 200, "{stats:?}");
    let (second, stats) = run(&opts, &t.caching());
    assert_eq!(first, second);
    let dirs = 1 + 10 + 30;
    let want = WalkStats { seeded: Some(SeedKind::Snapshot), dirs_reused: dirs, ..WalkStats::default() };
    assert_eq!(stats, want);

    t.dir.file("t/d3/s3/new", "");
    fs::remove_file(t.root.join("d4/s4/file4")).unwrap();
    settle();
    let (third, stats) = run(&opts, &t.caching());
    assert_eq!(third, run(&options(&t.root), &t.fresh()).0);
    let want = WalkStats { added: 1, removed: 1, dirs_read: 2, dirs_reused: dirs - 2, saved: true, ..want };
    assert_eq!(stats, want);
    assert_eq!(run(&opts, &t.caching()).1.dirs_read, 0);
}

/// A second change within the same tick of the clock would leave no trace.
#[test]
fn what_changed_just_before_a_run_is_read_again() {
    let t = saved_tree("racy");
    let opts = caching_options(&t.root);
    let slow_clock = || Setup { slack: Duration::from_secs(3600), ..t.caching() };
    let (_, first) = run(&opts, &slow_clock());
    let (_, second) = run(&opts, &slow_clock());
    assert_eq!((first.saved, second.seeded), (true, Some(SeedKind::Snapshot)));
    assert_eq!((second.dirs_read, second.dirs_reused), (1 + 10 + 30, 0));
    // Once the changes are old, they are remembered.
    assert!(run(&opts, &t.caching()).1.saved);
    assert_eq!(run(&opts, &slow_clock()).1.dirs_read, 0);
}

/// What a link leads to decides whether it is listed, and that changes without
/// a trace in the link's directory.
#[test]
fn links_are_looked_at_again() {
    let t = saved_tree("links");
    let target = t.dir.path().join("outside");
    t.dir.symlink("../../outside", "t/d1/link");
    settle();
    for follow in [false, true] {
        let opts = WalkOptions { follow, ..caching_options(&t.root) };
        for state in ["nothing", "a file", "a directory", "nothing"] {
            let _ = fs::remove_file(&target);
            let _ = fs::remove_dir_all(&target);
            match state {
                "a file" => t.dir.file("outside", ""),
                "a directory" => t.dir.file("outside/in", ""),
                _ => {}
            }
            settle();
            let (got, stats) = run(&opts, &t.caching());
            let below = |end: &str| got.iter().any(|p| p.ends_with(end));
            assert_eq!(below("d1/link"), state != "a directory", "{state}, {follow}: {stats:?}");
            assert_eq!(below("d1/link/in"), state == "a directory" && follow, "{state}: {stats:?}");
        }
    }
}

/// Of an ignored directory, only what git tracks is listed. That must not be
/// forgotten while the directory above it stays the same.
#[test]
fn ignored_directories_stay_ignored() {
    let t = saved_tree("ignored");
    t.run_git("", &["init", "-q"]);
    t.run_git("", &["add", "-f", "d3"]);
    t.dir.file("t/.gitignore", "d3\nd4\n");
    settle();
    let opts = WalkOptions { ignore_files: true, ..caching_options(&t.root) };
    let (first, _) = run(&opts, &t.caching());
    let (second, stats) = run(&opts, &t.caching());
    assert_eq!((&second, stats.dirs_read), (&first, 0));
    for new in ["d3/untracked", "d3/s3/untracked", "d3/new/untracked", "d4/untracked"] {
        t.dir.file(&format!("t/{new}"), "");
    }
    settle();
    for _ in 0..2 {
        assert_eq!(run(&opts, &t.caching()).0, first);
    }
    assert_eq!(run(&opts, &t.caching()).1.dirs_read, 0);
}

#[test]
fn only_the_user_may_read_saved_lists() {
    let t = saved_tree("mode");
    fs::create_dir_all(t.cache()).unwrap();
    fs::set_permissions(t.cache(), fs::Permissions::from_mode(0o755)).unwrap();
    let stale = t.cache().join("new-1-1");
    fs::write(&stale, "").unwrap();
    let old = SystemTime::now() - Duration::from_secs(10_000);
    fs::File::options().write(true).open(&stale).unwrap().set_modified(old).unwrap();
    assert!(run(&caching_options(&t.root), &t.caching()).1.saved);
    assert_eq!(fs::metadata(t.cache()).unwrap().mode() & 0o777, 0o700);
    let files = t.saved_files();
    assert_eq!(files.len(), 1, "what an interrupted run left is gone: {files:?}");
    assert_eq!(fs::metadata(&files[0]).unwrap().mode() & 0o777, 0o600);
}

#[test]
fn options_and_roots_do_not_share_lists() {
    let t = saved_tree("keys");
    t.dir.file("t/d1/.gitignore", "file1\n");
    t.dir.dir("t/d1/.git");
    t.dir.file("t/.hid/x", "");
    settle();
    let base = caching_options(&t.root);
    let other = |f: &dyn Fn(&mut WalkOptions)| {
        let mut o = base.clone();
        f(&mut o);
        o
    };
    let all = [
        base.clone(),
        other(&|o| o.dirs = true),
        other(&|o| o.hidden = false),
        other(&|o| o.follow = false),
        other(&|o| o.ignore_files = true),
        other(&|o| o.skip = vec!["s1".into()]),
        other(&|o| o.roots = vec![t.root.join("d1")]),
        other(&|o| o.roots.push(t.root.join("d1"))),
    ];
    for round in 0..2 {
        for o in &all {
            let (got, stats) = run(o, &t.caching());
            assert_eq!(got, run(&WalkOptions { cache: false, ..o.clone() }, &t.fresh()).0);
            assert_eq!(stats.seeded.is_some(), round == 1, "{o:?}");
        }
    }
    assert_eq!(t.saved_files().len(), all.len());
}

/// The file must be ignored or repaired from the tree, never trusted.
#[test]
fn damaged_files_do_no_harm() {
    let t = saved_tree("damage");
    let opts = caching_options(&t.root);
    let (want, _) = run(&opts, &t.caching());
    let file = t.saved_files().remove(0);
    let good = fs::read(&file).unwrap();
    let mut rng = Rng::new(1);
    let check = |bytes: &[u8], what: String| {
        fs::write(&file, bytes).unwrap();
        let (got, stats) = run(&opts, &t.caching());
        assert_eq!(got, want, "{what}");
        assert!(stats.dirs_read > 0, "{what} went unnoticed");
    };
    for n in [0, 1, 7, 8, 127, 128, 129, good.len() / 2, good.len() - 1] {
        check(&good[..n], format!("cut to {n}"));
    }
    check(&[&good[..], b"x"].concat(), "a byte more".into());
    for _ in 0..300 {
        let mut bad = good.clone();
        let at = rng.below(bad.len());
        bad[at] ^= 1 << rng.below(8);
        // Bytes that only pad the sections do not matter.
        if bad[at] != 0 && good[at] != 0 {
            check(&bad, format!("a bit of byte {at}"));
        }
    }
    // A list for another place under this one's name.
    fs::write(&file, &good).unwrap();
    let a = t.root.join("d1");
    run(&caching_options(&a), &t.caching());
    let other = t.saved_files().into_iter().find(|f| *f != file).unwrap();
    check(&fs::read(other).unwrap(), "another list".into());
}

/// Changes something in the tree or in what decides about it.
fn edit(t: &Tree, rng: &mut Rng) {
    const NAMES: &[&str] = &["a", "b", "c", "d", "e.o", "f.o", "g", ".h", "sub", "node_modules"];
    let mut dirs = vec![PathBuf::from("t")];
    let mut files = Vec::new();
    let mut at = 0;
    while at < dirs.len() {
        for e in fs::read_dir(t.dir.path().join(&dirs[at])).into_iter().flatten().flatten() {
            let path = dirs[at].join(e.file_name());
            match e.file_type() {
                Ok(k) if k.is_dir() && e.file_name() != ".git" => dirs.push(path),
                Ok(k) if k.is_dir() => {}
                _ => files.push(path),
            }
        }
        at += 1;
    }
    let full = |p: &Path| t.dir.path().join(p);
    let dir = rng.pick(&dirs).clone();
    let new = dir.join(rng.pick(NAMES));
    let file = if files.is_empty() { new.clone() } else { rng.pick(&files).clone() };
    let within = dir.strip_prefix("t").unwrap().to_str().unwrap().to_owned();
    let rules = |rng: &mut Rng| {
        let line =
            |rng: &mut Rng| *rng.pick(&["*.o", "a", "/b", "!e.o", "sub/", "c/d", "!a", "*", "!*/", "g"]);
        format!("{}\n{}\n", line(rng), line(rng))
    };
    match rng.below(24) {
        0..5 => drop(fs::write(full(&new), "")),
        5..8 => drop(fs::create_dir(full(&new))),
        8 | 9 => drop(fs::remove_file(full(&file))),
        10 if dir != Path::new("t") => drop(fs::remove_dir_all(full(&dir))),
        11 if dir != Path::new("t") => drop(fs::rename(full(&dir), full(rng.pick(&dirs)).join("moved"))),
        12 => drop(fs::rename(full(&file), full(&new))),
        // Rewritten in place, which the directory does not show.
        13 | 14 => drop(fs::write(full(&dir.join(".gitignore")), rules(rng))),
        15 => drop(fs::write(full(&dir.join(".ignore")), rules(rng))),
        16 => t.dir.file(rng.pick(&["home/.config/git/ignore", "t/.git/info/exclude"]), &rules(rng)),
        17 => t.run_git(&within, &["init", "-q"]),
        18 => drop(fs::remove_dir_all(full(&dir.join(".git")))),
        19 => t.run_git(&within, &["add", "-f", "."]),
        20 => t.run_git(&within, &["rm", "-rqf", "--cached", "--ignore-unmatch", "."]),
        21 => {
            // To something outside the tree that changes by itself.
            let target = t.dir.path().join(rng.pick(&["outside/x", "outside/y", "t", "t/a"]));
            let _ = std::os::unix::fs::symlink(target, full(&new));
        }
        22 => {
            let x = t.dir.path().join(rng.pick(&["outside/x", "outside/y"]));
            if fs::remove_file(&x).is_err() && fs::remove_dir_all(&x).is_err() {
                let _ = if rng.chance(50) { fs::write(x, "") } else { fs::create_dir_all(x.join("in")) };
            }
        }
        _ => {
            // Changed, and then given its old time back, as archivers do.
            let d = fs::File::open(full(&dir)).unwrap();
            let time = d.metadata().unwrap().modified().unwrap();
            let _ = fs::write(full(&new), "");
            let _ = d.set_modified(time);
        }
    }
}

/// How many of the directories that are entered hold links.
fn dirs_with_links(opts: &WalkOptions, setup: &Setup) -> usize {
    let opts = WalkOptions { files: false, dirs: true, cache: false, ..opts.clone() };
    let has_link = |dir: &String| {
        let entries = fs::read_dir(dir).unwrap().flatten();
        entries.into_iter().any(|e| e.file_type().unwrap().is_symlink())
    };
    run(&opts, setup).0.into_iter().filter(has_link).count()
}

#[test]
fn random_edits_between_runs() {
    let mut total = WalkStats::default();
    for seed in rounds(12) {
        let mut rng = Rng::new(seed);
        let t = tree("edits");
        t.dir.dir("outside");
        if rng.chance(70) {
            t.run_git("", &["init", "-q"]);
        }
        let opts = WalkOptions {
            ignore_files: rng.chance(70),
            follow: rng.chance(50),
            dirs: rng.chance(50),
            hidden: rng.chance(70),
            ..caching_options(&t.root)
        };
        (0..60).for_each(|_| edit(&t, &mut rng));
        if rng.chance(50) {
            // Ignored directories that hold tracked files. One by one, as git
            // adds nothing at all if it cannot add some.
            for file in run(&options(&t.root), &t.fresh()).0 {
                t.run_git("", &["add", "-f", &file]);
            }
            t.dir.file("t/.gitignore", rng.pick(&["*\n", "sub\na\n", "*\n!*/\n", "/*/\n"]));
        }
        for step in 0..12 {
            // Without the pause, directories are too fresh to be relied on.
            let settled = rng.chance(80);
            if settled {
                settle();
            }
            let (got, stats) = run(&opts, &t.caching());
            let (want, _) = run(&WalkOptions { cache: false, ..opts.clone() }, &t.fresh());
            assert_eq!(got, want, "seed {seed}, step {step}, {opts:?}, {stats:?}");
            total.dirs_read += stats.dirs_read;
            total.dirs_reused += stats.dirs_reused;
            total.removed += stats.removed;
            if settled && !opts.follow {
                // What stayed the same is known to be the same.
                let (again, stats) = run(&opts, &t.caching());
                assert_eq!(again, got, "seed {seed}, step {step}, {opts:?}, {stats:?}");
                let links = dirs_with_links(&opts, &t.fresh());
                assert_eq!(stats.dirs_read, links, "seed {seed}, step {step}, {opts:?}, {stats:?}");
            }
            (0..rng.below(4)).for_each(|_| edit(&t, &mut rng));
        }
    }
    // The test means nothing if hardly anything was reused.
    assert!(total.dirs_reused > total.dirs_read / 2 && total.removed > 0, "{total:?}");
}

#[test]
fn an_unusable_cache_directory_changes_nothing() {
    let t = saved_tree("unusable");
    t.dir.file("home/.cache", "a file");
    let (list, stats) = run(&caching_options(&t.root), &t.caching());
    assert_eq!((list.len(), stats.saved), (200, false));
}
