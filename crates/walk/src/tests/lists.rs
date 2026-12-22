//! What is listed, as fzf's walker does it. The expected lists are what fzf
//! 0.76 prints.
use super::*;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

fn opts(walker: &str, skip: &str, roots: &[&Path]) -> WalkOptions {
    let has = |k: &str| walker.split(',').any(|w| w == k);
    WalkOptions {
        roots: roots.iter().map(|r| r.into()).collect(),
        files: has("file"),
        dirs: has("dir"),
        follow: has("follow"),
        hidden: has("hidden"),
        skip: skip.split(',').map(str::to_owned).collect(),
        ..WalkOptions::default()
    }
}

fn sample(name: &str) -> Tree {
    let t = tree(name);
    for f in
        ["top", ".dot", "a/one", "a/.two", "a/b/three", ".h/four", "x/a/b/five", "xa/b/six", ".git/seven"]
    {
        t.dir.file(&format!("t/{f}"), "");
    }
    t.dir.dir("t/empty");
    t.dir.symlink("a", "t/link");
    t.dir.symlink("top", "t/file-link");
    t.dir.symlink("nowhere", "t/broken");
    t.dir.symlink("..", "t/a/b/up");
    t.dir.symlink("../..", "t/a/b/root");
    t
}

#[test]
fn plain() {
    let t = sample("plain");
    let list = |walker, skip| listed(&opts(walker, skip, &[&t.root]), &t.setup);
    let files =
        [".dot", "a/.two", "a/b/three", "a/one", "broken", "file-link", "top", "x/a/b/five", "xa/b/six"];
    let mut want = files.to_vec();
    assert_eq!(list("file", ".git"), want);
    want.extend([".git/seven", ".h/four"]);
    want.sort();
    assert_eq!(list("file,hidden", ""), want);
    assert_eq!(
        list("file,dir", ".git"),
        [
            "",
            ".dot",
            "a/",
            "a/.two",
            "a/b/",
            "a/b/three",
            "a/one",
            "broken",
            "empty/",
            "file-link",
            "top",
            "x/",
            "x/a/",
            "x/a/b/",
            "x/a/b/five",
            "xa/",
            "xa/b/",
            "xa/b/six"
        ]
    );
    assert_eq!(list("dir", "a,xa"), ["", "empty/", "x/"]);
}

#[test]
fn skipping_by_path() {
    let t = sample("skip");
    let list = |skip| listed(&opts("dir", skip, &[&t.root]), &t.setup);
    assert_eq!(list("a/b"), ["", "a/", "empty/", "x/", "x/a/", "xa/", "xa/b/"]);
    assert_eq!(list("/a/b,empty"), ["", "a/", "x/", "x/a/", "xa/", "xa/b/"]);
}

#[test]
fn following_links() {
    let t = sample("follow");
    let list = |walker| listed(&opts(walker, ".git", &[&t.root]), &t.setup);
    assert_eq!(
        list("file,follow,hidden"),
        [
            ".dot",
            ".h/four",
            "a/.two",
            "a/b/three",
            "a/one",
            "broken",
            "file-link",
            "link/.two",
            "link/b/three",
            "link/one",
            "top",
            "x/a/b/five",
            "xa/b/six"
        ]
    );
    // Links that lead back to a directory above them are listed, but not
    // entered. Those that lead to the root are not even listed.
    let dirs = list("dir,follow");
    assert!(dirs.contains(&"a/b/up/".into()) && !dirs.iter().any(|d| d.ends_with("root/")));
}

#[test]
fn printed_paths() {
    let t = sample("print");
    let cwd = std::env::current_dir().unwrap();
    let up = "../".repeat(cwd.components().count() - 1);
    let relative = PathBuf::from(format!("{up}{}", t.root.join("a").strip_prefix("/").unwrap().display()));
    let abs = t.root.join("a");
    let list = |roots: &[&Path]| run(&opts("file", "", roots), &t.setup).0;
    let below = |root: &str| [".two", "b/three", "one"].map(|f| format!("{root}/{f}")).to_vec();
    let root = |p: &Path| p.display().to_string();
    assert_eq!(list(&[&relative]), below(&root(&relative)));
    assert_eq!(list(&[&PathBuf::from(format!("./{}//", root(&relative)))]), below(&root(&relative)));
    assert_eq!(list(&[&abs, &abs]).len(), 6);
    // A root may be a file, or a link to a directory.
    let link = t.root.join("link");
    let both = list(&[&t.root.join("top"), &link]);
    let mut want = below(&root(&link));
    want.push(root(&t.root.join("top")));
    want.sort();
    assert_eq!(both, want);
}

#[test]
fn a_missing_root_ends_the_list_with_an_error() {
    let t = sample("missing");
    let (a, x) = (t.root.join("a"), t.root.join("x"));
    let opts = opts("file", "", &[&a, &t.root.join("none"), &x]);
    let store = Store::new();
    assert!(list_with(&opts, &t.setup, &store, &Cancel::new(), &|| {}).is_err());
    assert_eq!(store.total(), 3);
}

#[test]
fn unreadable_directories_count_as_empty() {
    let t = sample("unreadable");
    let closed = t.root.join("a");
    let set_mode = |m| std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(m)).unwrap();
    // Names can be read, but nothing about them.
    set_mode(0o444);
    let names = listed(&opts("file,dir", ".git", &[&closed]), &t.setup);
    assert!(["", ".two", "b/", "one"].iter().all(|n| names.contains(&n.to_string())), "{names:?}");
    set_mode(0);
    // Root may read it all the same.
    let readable = std::fs::read_dir(&closed).is_ok();
    let got = listed(&opts("file,dir", ".git", &[&t.root]), &t.setup);
    set_mode(0o755);
    assert!(got.contains(&"a/".into()) && got.contains(&"x/a/b/five".into()));
    assert_eq!(got.contains(&"a/one".into()), readable);
}

#[test]
fn one_huge_directory_and_a_deep_one() {
    let t = tree("shapes");
    let mut want: Vec<String> = (0..30_000).map(|i| format!("file-{i}")).collect();
    want.iter().for_each(|f| drop(std::fs::File::create(t.root.join(f)).unwrap()));
    // Longer than any path the system accepts.
    let name = "d".repeat(200);
    let mut dir = rustix::fs::openat(
        rustix::fs::CWD,
        &t.root,
        rustix::fs::OFlags::DIRECTORY,
        rustix::fs::Mode::empty(),
    )
    .unwrap();
    let mut path = String::new();
    for _ in 0..40 {
        rustix::fs::mkdirat(&dir, &*name, 0o755.into()).unwrap();
        let flags = rustix::fs::OFlags::DIRECTORY;
        dir = rustix::fs::openat(&dir, &*name, flags, rustix::fs::Mode::empty()).unwrap();
        rustix::fs::openat(&dir, "f", rustix::fs::OFlags::CREATE, 0o644.into()).unwrap();
        path += &format!("{name}/");
        want.push(format!("{path}f"));
    }
    // A link that leads back to where it is, with a name long enough that the
    // system never sees too many links in one path.
    rustix::fs::symlinkat(".", &dir, "loop".repeat(20)).unwrap();
    want.sort();
    assert_eq!(listed(&options(&t.root), &t.setup), want);
}

#[test]
fn many_roots_with_few_descriptors() {
    const NAME: &str = "tests::lists::many_roots_with_few_descriptors";
    if std::env::var_os("FZR_TEST_FEW_DESCRIPTORS").is_none() {
        // The limit holds for a whole process, so this needs its own.
        let mut child = Command::new("sh");
        child.args(["-c", "ulimit -n 64 && exec \"$0\" --exact \"$1\""]);
        child.arg(std::env::current_exe().unwrap()).arg(NAME).env("FZR_TEST_FEW_DESCRIPTORS", "1");
        let out = child.output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
        return;
    }
    let t = tree("many");
    let roots: Vec<PathBuf> = (0..200).map(|i| t.root.join(format!("root-{i:03}"))).collect();
    let mut want = Vec::new();
    for r in &roots {
        for f in ["a", "d/b", "e/f/c"] {
            let file = r.join(f);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(&file, "").unwrap();
            want.push(file.display().to_string());
        }
    }
    let opts = WalkOptions { roots, threads: 4, cache: true, ..WalkOptions::default() };
    let setup = Setup { cache_dir: Some(t.dir.path().join("cache")), ..setup(t.dir.path()) };
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(run(&opts, &setup).0, want);
    let (got, stats) = run(&opts, &setup);
    assert_eq!(got, want);
    assert_eq!((stats.dirs_read, stats.dirs_reused), (0, 200 * 4));
}

#[test]
fn a_cancelled_walk_stops() {
    let t = tree("cancel");
    (0..500).for_each(|i| t.dir.file(&format!("t/{i}/f"), ""));
    let cancel = Cancel::new();
    cancel.cancel();
    let store = Store::new();
    list_with(&options(&t.root), &t.setup, &store, &cancel, &|| {}).unwrap();
    assert!(store.total() < 500);
}
