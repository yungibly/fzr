//! Ignore rules, compared with what git itself lists.
use super::*;
use crate::testing::Rng;
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::process::Command;

/// Runs git with the tree's home and nothing of the machine's configuration.
fn git(home: &Path, dir: &Path, args: &[&str]) -> Vec<u8> {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"])
        .args(args)
        .current_dir(dir)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", home)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .output()
        .expect("git runs");
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    out.stdout
}

impl Tree {
    fn git(&self, dir: &str, args: &[&str]) -> Vec<u8> {
        git(&self.dir.path().join("home"), &self.root.join(dir), args)
    }

    /// What git lists below `sub`, apart from what is not there and links to
    /// directories. Enters repositories that git only names.
    fn git_list(&self, sub: &str) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut repos = vec![sub.to_owned()];
        while let Some(repo) = repos.pop() {
            let args = ["ls-files", "-z", "--others", "--cached", "--exclude-standard"];
            for name in self.git(&repo, &args).split(|&b| b == 0).filter(|n| !n.is_empty()) {
                let name = String::from_utf8(name.to_vec()).unwrap();
                let path = format!("{repo}{name}");
                let full = self.root.join(&path);
                match full.symlink_metadata() {
                    Err(_) => {}
                    Ok(m) if m.is_dir() => repos.push(format!("{}/", path.trim_end_matches('/'))),
                    Ok(_) if full.is_dir() => {}
                    Ok(_) => drop(found.insert(path[sub.len()..].to_owned())),
                }
            }
        }
        found
    }

    fn git_options(&self, sub: &str) -> WalkOptions {
        let root = match sub.trim_end_matches('/') {
            "" => self.root.clone(),
            sub => self.root.join(sub),
        };
        WalkOptions { ignore_files: true, follow: false, skip: vec![], ..options(&root) }
    }

    /// Compares the walk below `sub` with git.
    fn check(&self, sub: &str, what: &dyn Fn() -> String) {
        let ours: BTreeSet<_> = listed(&self.git_options(sub), &self.setup).into_iter().collect();
        let git = self.git_list(sub);
        if ours != git {
            let missing: Vec<_> = git.difference(&ours).collect();
            let extra: Vec<_> = ours.difference(&git).collect();
            panic!("in {sub:?}: missing {missing:?}, extra {extra:?}\n{}", what());
        }
    }
}

const NAMES: &[&str] = &[
    "a",
    "b",
    "ab",
    "abc",
    "foo",
    "foo.o",
    "bar.c",
    "x.tar.gz",
    ".hid",
    "build",
    "doc",
    "a b",
    "end ",
    "#x",
    "!y",
    "[z]",
    "st*r",
    "q?",
    "back\\slash",
    "-",
    "a-b",
    "Up",
    "tab\tbed",
    "\u{e9}t\u{e9}",
    "~",
    "7",
];

/// A pattern of arbitrary words.
fn random_pattern(rng: &mut Rng) -> String {
    let word = |rng: &mut Rng| -> String {
        let name = *rng.pick(NAMES);
        match rng.below(16) {
            0 => "*".into(),
            1 => "**".into(),
            2 => format!("*{}", name.chars().last().unwrap()),
            3 => format!("{}*", name.chars().next().unwrap()),
            4 => "*.o".into(),
            5 => "?".into(),
            6 => rng
                .pick(&["[a-c]*", "[!a]*", "[^f]oo", "*[]z]*", "[[:space:][:digit:]]", "[a", "[a-"])
                .to_string(),
            7 => rng
                .pick(&[
                    "[]-a]",
                    "[\\]]",
                    "[[:upper:]]*",
                    "[z-a]",
                    "[--0]",
                    "[[:nope:]]",
                    "***",
                    "a**",
                    "**b",
                ])
                .to_string(),
            8 => rng
                .pick(&["\\", "\\a", "\\*", "a\\ b", "st\\*r", "\\[z]", "f*.[co]", "*a*b*", "?*?"])
                .to_string(),
            _ => name.into(),
        }
    };
    let words: Vec<String> = (0..*rng.pick(&[1, 1, 2, 3])).map(|_| word(rng)).collect();
    words.join("/")
}

/// A pattern that matches `path`, or did before a change or two.
fn pattern_for(rng: &mut Rng, path: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    for part in path.split('/') {
        let mut p = String::new();
        for c in part.chars() {
            match rng.below(30) {
                0 => p.push('?'),
                1 => p.push('*'),
                2 => p.push_str(&format!("*{c}")),
                3 => p.push_str(&format!("[{c}]")),
                4 => p.push_str(&format!("[!{c}]")),
                5 => p.push_str("[[:alnum:]_]"),
                6 => p.push_str("[ -z]"),
                7 => p.push_str(&format!("\\{c}")),
                8 => p.push(c.to_ascii_uppercase()),
                _ if "*?[\\".contains(c) && rng.chance(70) => p.push_str(&format!("\\{c}")),
                _ => p.push(c),
            }
        }
        match rng.below(14) {
            0 => parts.push("*".into()),
            1 => parts.push("**".into()),
            2 => parts.extend(["**".into(), p]),
            _ => parts.push(p),
        }
    }
    if rng.chance(30) {
        parts.drain(..rng.below(parts.len()));
        if rng.chance(40) {
            parts.insert(0, "**".into());
        }
    } else if rng.chance(20) {
        parts.truncate(rng.below(parts.len()) + 1);
    }
    let mut p = parts.join("/");
    if p.contains('/') && rng.chance(20) {
        // Whether these match a slash is easy to get wrong.
        p = p.replacen('/', rng.pick(&["?", "*", "**", "[/]", "[+-9]", "[!x]", "\\/", "/**/"]), 1);
    }
    p
}

fn pattern(rng: &mut Rng, paths: &[String]) -> String {
    let mut p = if paths.is_empty() || rng.chance(30) {
        random_pattern(rng)
    } else {
        let path = rng.pick(paths);
        pattern_for(rng, path)
    };
    if rng.chance(20) {
        p.insert(0, '/');
    }
    if rng.chance(20) {
        p.push('/');
    }
    if rng.chance(30) {
        p.insert(0, '!');
    }
    match rng.below(40) {
        0 => p.push_str("  "),
        1 => p.push_str("\\ "),
        2 => p.push('\r'),
        3 => p.push('\t'),
        4 => p.insert(0, ' '),
        5 => p.insert(0, '#'),
        6 => p.insert(0, '\\'),
        _ => {}
    }
    p
}

/// An ignore file for a directory with these `paths` below it.
fn rules(rng: &mut Rng, paths: &[String]) -> String {
    let mut text = String::from(if rng.chance(5) { "\u{feff}" } else { "" });
    for _ in 0..rng.below(6) + 1 {
        text += &pattern(rng, paths);
        text += "\n";
    }
    if rng.chance(20) {
        text.pop();
    }
    text
}

/// Every path below `dir`, for messages.
fn describe(dir: &Path, prefix: &str, out: &mut String) {
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let name = format!("{prefix}{}", e.file_name().to_string_lossy());
        if e.file_name() == ".git" {
            let exclude = std::fs::read_to_string(e.path().join("info/exclude")).unwrap_or_default();
            *out += &format!("{name} exclude {exclude:?}\n");
        } else if e.file_type().unwrap().is_dir() {
            *out += &format!("{name}/\n");
            describe(&e.path(), &format!("{name}/"), out);
        } else {
            let text = std::fs::read_to_string(e.path()).unwrap_or_default();
            *out += &format!("{name} {text:?}\n");
        }
    }
}

/// All paths below `dir`, relative to it.
fn below(t: &Tree, dir: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut dirs = vec![t.root.join(dir)];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten().filter(|e| e.file_name() != ".git") {
            out.push(e.path().strip_prefix(t.root.join(dir)).unwrap().to_str().unwrap().to_owned());
            if e.file_type().unwrap().is_dir() {
                dirs.push(e.path());
            }
        }
    }
    out.sort();
    out
}

/// Makes files and directories at random; returns the directories, each with
/// a slash at the end.
fn grow(t: &Tree, rng: &mut Rng, size: usize) -> Vec<String> {
    let mut dirs = vec![String::new()];
    for _ in 0..size {
        let path = format!("{}{}", rng.pick(&dirs), rng.pick(NAMES));
        if t.root.join(&path).symlink_metadata().is_ok() {
            continue;
        }
        match rng.below(20) {
            0..8 => {
                t.dir.dir(&format!("t/{path}"));
                dirs.push(path + "/");
            }
            8 => t.dir.symlink(rng.pick(NAMES), &format!("t/{path}")),
            _ => t.dir.file(&format!("t/{path}"), ""),
        }
    }
    dirs
}

#[test]
fn random_trees_and_patterns() {
    for seed in rounds(60) {
        let mut rng = Rng::new(seed);
        let t = tree("random");
        let dirs = grow(&t, &mut rng, 60);
        let paths = below(&t, "");
        t.git("", &["init", "-q"]);
        for dir in &dirs {
            if rng.chance(if dir.is_empty() { 80 } else { 25 }) {
                t.dir.file(&format!("t/{dir}.gitignore"), &rules(&mut rng, &below(&t, dir)));
            }
        }
        if rng.chance(30) {
            t.dir.file("t/.git/info/exclude", &rules(&mut rng, &paths));
        }
        if rng.chance(30) {
            t.dir.file("home/.config/git/ignore", &rules(&mut rng, &paths));
        }
        if rng.chance(30) {
            t.dir.file("home/excludes", &rules(&mut rng, &paths));
            t.dir.file("home/.gitconfig", "[core]\n\texcludesFile = ~/excludes\n");
        }
        if rng.chance(20) {
            t.git("", &["config", "core.ignorecase", "true"]);
        }
        // Tracked files, some of them ignored, some deleted later.
        for _ in 0..rng.below(4) {
            let path = format!("./{}{}", rng.pick(&dirs), rng.pick(NAMES));
            if t.root.join(&path).symlink_metadata().is_ok() {
                t.git("", &["--literal-pathspecs", "add", "-f", &path]);
            }
        }
        if rng.chance(20) {
            t.git("", &["--literal-pathspecs", "add", "-A"]);
            let _ = std::fs::remove_file(t.root.join(rng.pick(NAMES)));
        }
        if rng.chance(20) {
            t.git("", &["update-index", "--index-version", "4"]);
        }
        let what = || {
            let mut text = format!("seed {seed}\n");
            describe(t.dir.path(), "", &mut text);
            text
        };
        t.check("", &what);
        // From a directory that is not ignored, git agrees too.
        let dir = rng.pick(&dirs).clone();
        let mut up = dir.trim_end_matches('/');
        let mut ignored = false;
        while !up.is_empty() {
            let args = ["check-ignore", "-q", "--no-index", "--", up];
            let home = t.dir.path().join("home");
            let mut c = Command::new("git");
            c.args(args).current_dir(&t.root).env("HOME", home).env("GIT_CONFIG_NOSYSTEM", "1");
            ignored |= c.env_remove("XDG_CONFIG_HOME").status().unwrap().success();
            up = up.rsplit_once('/').map_or("", |s| s.0);
        }
        if !ignored {
            t.check(&dir, &what);
        }
    }
}

#[test]
fn repositories_inside_repositories() {
    let t = tree("nested");
    for r in ["", "in/one", "in/two", "ignored/three", "in/one/deep"] {
        t.dir.dir(&format!("t/{r}"));
        t.git(r, &["init", "-q"]);
        for f in ["keep", "x.o", "y.log", "sub/x.o", "sub/keep"] {
            t.dir.file(&format!("t/{r}/{f}"), "");
        }
    }
    t.dir.file("t/.gitignore", "*.o\nignored\n");
    t.dir.file("t/in/one/.gitignore", "*.log\n");
    // One of the ignored ones is a submodule.
    for r in ["in/one/deep", "in/two", "ignored/three", "in/one"] {
        t.git(r, &["add", "keep"]);
        t.git(r, &["commit", "-qm", "x"]);
    }
    t.git("", &["-c", "advice.addEmbeddedRepo=false", "add", "-f", "ignored/three"]);
    let list = listed(&t.git_options(""), &t.setup);
    for (path, want) in [
        ("x.o", false),
        ("y.log", true),
        ("in/one/x.o", true),
        ("in/one/y.log", false),
        ("in/one/deep/y.log", true),
        ("in/two/sub/x.o", true),
        ("ignored/three/x.o", true),
        ("ignored/keep", false),
    ] {
        assert_eq!(list.contains(&path.into()), want, "{path}");
    }
    t.check("", &String::new);
    t.check("in/", &String::new);
    t.check("in/one/sub/", &String::new);
}

/// Ignored files that git tracks, in every form an index comes in.
#[test]
fn index_formats() {
    let forms: &[(&str, &[&[&str]])] = &[
        ("sha1", &[]),
        ("sha256", &[]),
        ("sha1", &[&["update-index", "--index-version", "3"], &["add", "-N", "-f", "d/late.o"]]),
        ("sha1", &[&["update-index", "--index-version", "4"]]),
        ("sha256", &[&["update-index", "--index-version", "4"]]),
        ("sha1", &[&["update-index", "--split-index"]]),
        (
            "sha1",
            &[
                &["config", "splitIndex.maxPercentChange", "100"],
                &["update-index", "--split-index"],
                &["rm", "-q", "--cached", "d/1.o"],
                &["add", "-f", "d/late.o"],
                &["add", "-f", "0.o"],
                &["update-index", "--chmod=+x", "d/7.o"],
            ],
        ),
        (
            "sha256",
            &[
                &["config", "splitIndex.maxPercentChange", "100"],
                &["update-index", "--split-index"],
                &["add", "-f", "d/late.o"],
            ],
        ),
    ];
    for (n, (format, commands)) in forms.iter().enumerate() {
        let t = tree("index");
        t.git("", &["init", "-q", "--object-format", format]);
        for i in 0..200 {
            t.dir.file(&format!("t/d/{i}.o"), "");
        }
        t.git("", &["add", "."]);
        t.git("", &["commit", "-qm", "x"]);
        t.dir.file("t/.gitignore", "*.o\n");
        t.dir.file("t/d/late.o", "");
        t.dir.file("t/d/untracked.o", "");
        t.dir.file("t/0.o", "");
        commands.iter().for_each(|c| drop(t.git("", c)));
        let git = t.git_list("");
        assert!(git.len() >= 200 && !git.contains("d/untracked.o"), "form {n}");
        t.check("", &|| format!("form {n}"));
        t.check("d/", &|| format!("form {n}"));

        // Seeding from the index must not change the result.
        let setup = Setup { index_bytes: 1, ..setup(&t.dir.path().join("home")) };
        for sub in ["", "d/"] {
            let (paths, stats) = run(&t.git_options(sub), &setup);
            assert_eq!(stats.seeded, Some(SeedKind::GitIndex), "form {n}");
            assert!(paths.len() - stats.added >= 200, "form {n}: {stats:?}");
            assert_eq!(paths, run(&t.git_options(sub), &t.setup).0, "form {n}");
        }
    }
}

/// During a merge conflict the index has the file up to three times.
#[test]
fn unmerged_files_are_listed_once() {
    for version in ["2", "4"] {
        let t = tree("unmerged");
        t.git("", &["init", "-q", "-b", "one"]);
        t.dir.file("t/d/both.o", "base");
        t.dir.file("t/z", "");
        t.git("", &["add", "."]);
        t.git("", &["commit", "-qm", "x"]);
        t.git("", &["branch", "two"]);
        t.dir.file("t/d/both.o", "one");
        t.git("", &["commit", "-qam", "x"]);
        t.git("", &["checkout", "-q", "two"]);
        t.dir.file("t/d/both.o", "two");
        t.git("", &["commit", "-qam", "x"]);
        t.git("", &["-c", "alias.conflict=!git merge one || true", "conflict"]);
        t.git("", &["update-index", "--index-version", version]);
        assert_eq!(t.git("", &["ls-files", "-u"]).split(|&b| b == b'\n').count(), 3 + 1);
        t.dir.file("t/.git/info/exclude", "*.o");
        let setup = Setup { index_bytes: 1, ..setup(&t.dir.path().join("home")) };
        let (paths, stats) = run(&t.git_options(""), &setup);
        assert_eq!((paths.len(), stats.seeded), (2, Some(SeedKind::GitIndex)));
        assert_eq!((stats.added, stats.removed), (0, 0));
    }
}

/// The index names files outside a sparse checkout, or their directories.
#[test]
fn sparse_checkouts() {
    for form in ["--no-sparse-index", "--sparse-index"] {
        let t = tree("sparse");
        t.git("", &["init", "-q"]);
        for f in ["top", "in/a", "in/b.o", "in/sub/c", "out/d", "out/sub/e", "out/f.o"] {
            t.dir.file(&format!("t/{f}"), "");
        }
        t.git("", &["add", "."]);
        t.git("", &["commit", "-qm", "x"]);
        t.git("", &["sparse-checkout", "set", "--cone", form, "in"]);
        t.dir.file("t/.git/info/exclude", "*.o");
        let setup = Setup { index_bytes: 1, ..setup(&t.dir.path().join("home")) };
        let (paths, stats) = run(&t.git_options(""), &setup);
        let want = ["in/a", "in/b.o", "in/sub/c", "top"].map(|f| t.root.join(f).display().to_string());
        assert_eq!(paths, want, "{form}");
        assert_eq!((stats.seeded, stats.added, stats.removed), (Some(SeedKind::GitIndex), 0, 0), "{form}");
    }
}

#[test]
fn work_trees_and_submodules_have_a_git_file() {
    let t = tree("worktree");
    t.dir.dir("t/main");
    t.git("main", &["init", "-q"]);
    t.dir.file("t/main/tracked.o", "");
    t.git("main", &["add", "."]);
    t.git("main", &["commit", "-qm", "x"]);
    t.dir.file("t/main/.git/info/exclude", "*.o\nshared\n");
    t.git("main", &["worktree", "add", "-q", "../linked"]);
    t.git(
        "main",
        &["-c", "protocol.file.allow=always", "submodule", "--quiet", "add", "-f", "../main", "sub.o"],
    );
    for dir in ["main", "linked", "main/sub.o"] {
        t.dir.file(&format!("t/{dir}/other.o"), "");
        t.dir.file(&format!("t/{dir}/shared"), "");
        t.check(&format!("{dir}/"), &String::new);
        let own = listed(&t.git_options(dir), &t.setup);
        assert!(own.contains(&"tracked.o".into()), "{dir}: {own:?}");
        assert_eq!(own.contains(&"other.o".into()), dir == "main/sub.o");
    }
}

#[test]
fn seeding_from_the_index() {
    for seed in rounds(40) {
        let mut rng = Rng::new(seed);
        let t = tree("seed");
        let dirs = grow(&t, &mut rng, 80);
        t.git("", &["init", "-q"]);
        t.dir.file("t/.gitignore", &rules(&mut rng, &below(&t, "")));
        if let Some(dir) = dirs.get(1) {
            t.dir.file(&format!("t/{dir}.ignore"), &rules(&mut rng, &below(&t, dir)));
        }
        t.git("", &["--literal-pathspecs", "add", "-A"]);
        for _ in 0..10 {
            let path = t.root.join(format!("{}{}", rng.pick(&dirs), rng.pick(NAMES)));
            if path != t.root.join("") && std::fs::remove_file(&path).is_err() && rng.chance(50) {
                let _ = std::fs::remove_dir_all(&path);
            }
        }
        grow(&t, &mut rng, 20);
        let sub = dirs.iter().find(|d| t.root.join(d).is_dir() && rng.chance(30)).map_or("", |d| d);
        let mut opts = t.git_options(sub);
        opts.ignore_files = rng.chance(70);
        opts.dirs = rng.chance(30);
        opts.follow = rng.chance(30);
        opts.hidden = rng.chance(50);
        opts.skip = [".git", rng.pick(NAMES), "a/b"].map(str::to_owned).into();
        let fresh = run(&opts, &t.setup);
        let setup = Setup { index_bytes: 1, ..setup(&t.dir.path().join("home")) };
        let seeded = run(&opts, &setup);
        assert_eq!(seeded.0, fresh.0, "seed {seed}, {opts:?}");
        // There is nothing to start with if all is ignored, or the root itself
        // is to be skipped.
        let expected = !fresh.0.is_empty() && t.root.join(".git/index").exists();
        assert!(seeded.1.seeded.is_some() || !expected, "seed {seed}, {opts:?}");
    }
}

/// `.ignore` files beat `.gitignore` files and work outside of repositories,
/// where `.gitignore` files mean nothing.
#[test]
fn dot_ignore_files() {
    let t = tree("dot-ignore");
    for f in ["a.o", "b.o", "c.txt", "d/a.o", "d/b.o", "d/e/c.txt"] {
        t.dir.file(&format!("t/{f}"), "");
    }
    t.dir.file(".ignore", "/t/d/a.o\n");
    t.dir.file("t/.gitignore", "*.o\n");
    t.dir.file("t/.ignore", "!b.o\n");
    t.dir.file("t/d/.ignore", "c.*\n!a.o\n");
    let list = |sub| listed(&t.git_options(sub), &t.setup);
    assert_eq!(list(""), [".gitignore", ".ignore", "a.o", "b.o", "c.txt", "d/.ignore", "d/a.o", "d/b.o"]);
    t.git("", &["init", "-q"]);
    assert_eq!(list(""), [".gitignore", ".ignore", "b.o", "c.txt", "d/.ignore", "d/a.o", "d/b.o"]);
    t.git("", &["add", "-A", "-f"]);
    assert_eq!(list(""), [".gitignore", ".ignore", "a.o", "b.o", "c.txt", "d/.ignore", "d/a.o", "d/b.o"]);
    assert_eq!(list("d"), [".ignore", "a.o", "b.o"]);
    // Asked for by name, an ignored directory is listed.
    t.dir.file("t/.ignore", "d\n");
    assert_eq!(list("d/e"), Vec::<String>::new());
    assert_eq!(list("d"), [".ignore", "a.o", "b.o"]);
}

/// Nobody ever writes to these FIFOs, so opening one would block.
#[test]
fn ignore_files_that_are_not_files() {
    let t = tree("odd-files");
    t.git("", &["init", "-q"]);
    t.dir.file("t/a/b.o", "");
    t.dir.dir("t/a/.gitignore");
    for f in [".gitignore", ".ignore", ".git/index", ".git/info/exclude"] {
        let _ = std::fs::remove_file(t.root.join(f));
        assert!(Command::new("mkfifo").arg(t.root.join(f)).status().unwrap().success());
    }
    t.dir.file("home/.config/git/ignore", "a\n");
    assert_eq!(listed(&t.git_options(""), &t.setup), [".gitignore", ".ignore"]);
}

#[test]
fn configuration_files() {
    let t = tree("config");
    t.git("", &["init", "-q"]);
    for f in ["one", "two", "three", "four", "Five"] {
        t.dir.file(&format!("t/{f}"), "");
        t.dir.file(&format!("home/ex-{f}"), &f.to_lowercase());
    }
    let home = t.dir.path().join("home");
    let include = |cond: &str, file: &str| format!("[includeIf \"{cond}\"]\npath = {file}\n");
    let settings = [
        "[core]\nexcludesfile = ~/ex-one # comment\n".to_owned(),
        format!("[CORE]\nExcludesFile = \"{}/ex-two\"\n", home.display()),
        "[include]\npath = inc\n".to_owned(),
        include(&format!("gitdir:{}/", t.root.display()), "inc"),
        include("gitdir:t/", "~/inc"),
        include("gitdir/i:T/.GIT", "inc"),
        include("gitdir:nowhere/", "inc"),
        include("onbranch:mai*", "inc"),
        include("onbranch:other", "inc"),
        "[core]\nexcludesfile = ~/ex-five\nignorecase\n".to_owned(),
    ];
    t.dir.file("home/inc", "[core]\n\texcludesfile = ex-three\n[core]excludesfile=~/ex-four\n");
    t.git("", &["symbolic-ref", "HEAD", "refs/heads/main"]);
    for s in settings {
        t.dir.file("home/.gitconfig", &s);
        // Reads the files anew.
        let fresh = Tree { setup: setup(&home), root: t.root.clone(), dir: TempDir::new("unused") };
        let ours: BTreeSet<_> = listed(&fresh.git_options(""), &fresh.setup).into_iter().collect();
        assert_eq!(ours, t.git_list(""), "{s}");
    }
}

#[test]
fn names_that_are_not_utf8() {
    let t = tree("bytes");
    t.git("", &["init", "-q"]);
    let name = OsStr::from_bytes(b"caf\xe9.o");
    if std::fs::write(t.root.join(name), "").is_err() {
        // Not every file system takes such names.
        return;
    }
    assert_eq!(listed(&t.git_options(""), &t.setup).len(), 1);
    std::fs::write(t.root.join(".gitignore"), b"*\xe9.o\n").unwrap();
    assert_eq!(listed(&t.git_options(""), &t.setup), [".gitignore"]);
}
