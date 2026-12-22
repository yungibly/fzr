//! Repositories that somebody else has put together.
use super::*;
use crate::testing::Rng;

fn repository(name: &str) -> Tree {
    let t = tree(name);
    t.dir.dir("t/.git/objects");
    t.dir.dir("t/.git/refs");
    t.dir.file("t/.git/HEAD", "ref: refs/heads/main\n");
    t
}

/// An index file, version 2, with these names as they come.
fn index_file(names: &[&str]) -> Vec<u8> {
    let mut out = [&b"DIRC\0\0\0\x02"[..], &(names.len() as u32).to_be_bytes()].concat();
    for name in names {
        let start = out.len();
        out.extend([0; 24]);
        out.extend(0o100_644u32.to_be_bytes());
        out.extend([0; 12 + 20]);
        out.extend((name.len() as u16).to_be_bytes());
        out.extend(name.as_bytes());
        out.resize(start + ((out.len() - start + 8) & !7), 0);
    }
    out.extend([0; 20]);
    out
}

/// Whatever the index says, and in whatever order, only what is there shows.
#[test]
fn an_index_that_git_would_not_write() {
    const NAMES: &[&str] = &[
        "dir/a.o", "dir/z.o", "dir", "dir/", "dir//", "dir//a.o", "dir/./a.o", "dir/../x", "dir\0/a.o",
        "sub/dir/q.o", "sub/dir2/q.o", "sub/dir//q.o", "sub", "x", "x/", "x/y", "/x", "", "/", "../t/x",
        ".git/HEAD", "a", "a\0b", "b\n/c", "zz",
    ];
    let t = repository("forged");
    for f in ["dir/a.o", "dir/z.o", "x", "sub/dir/q.o", "sub/dir2/q.o"] {
        t.dir.file(&format!("t/{f}"), "");
    }
    t.dir.file("t/.gitignore", "*.o\n");
    let home = t.dir.path().join("home");
    for seed in rounds(100) {
        let mut rng = Rng::new(seed);
        let mut names: Vec<&str> = (0..rng.below(14)).map(|_| *rng.pick(NAMES)).collect();
        if rng.chance(50) {
            names.sort_unstable();
            names.dedup();
        }
        std::fs::write(t.root.join(".git/index"), index_file(&names)).unwrap();
        let sub = *rng.pick(&["", "dir", "sub", "sub/dir"]);
        let opts = WalkOptions { ignore_files: true, ..options(&t.root.join(sub)) };
        let fresh = run(&opts, &setup(&home)).0;
        let seeded = run(&opts, &Setup { index_bytes: 1, ..setup(&home) }).0;
        assert_eq!(seeded, fresh, "{sub:?} {names:?}");
        let cache_dir = Some(home.join(format!("cache{seed}")));
        let saving = Setup { cache_dir, slack: Duration::ZERO, ..setup(&home) };
        let saved = run(&WalkOptions { cache: true, ..opts }, &saving).0;
        assert_eq!(saved, fresh, "{sub:?} {names:?}");
    }
}

/// Following all of these would take 100^10 steps.
#[test]
fn configuration_that_includes_itself() {
    let t = repository("include");
    t.dir.file("t/a.o", "");
    t.dir.file("t/ignored", "a.o\n");
    let hundred = |file: &str| format!("[include]\npath = {file}\n").repeat(100);
    let excludes = "[core]\nexcludesFile = ignored\n";
    let list = || {
        let opts = WalkOptions { ignore_files: true, ..options(&t.root) };
        listed(&opts, &setup(&t.dir.path().join("home")))
    };
    t.dir.file("t/.git/config", &(hundred("config") + excludes));
    assert_eq!(list(), ["ignored"]);
    // Many ways to the same file, but no circle.
    for i in 1..10 {
        t.dir.file(&format!("t/.git/level{i}"), &hundred(&format!("level{}", i + 1)));
    }
    t.dir.file("t/.git/config", &(hundred("level1") + excludes));
    assert_eq!(list(), ["ignored"]);
}
