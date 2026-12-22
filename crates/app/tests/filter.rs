//! Command lines that need no terminal: what they print and how they exit.
mod support;

use support::{Dir, run, run_in};

/// Output of a line that must succeed without a word.
fn out(line: &str, input: &str) -> String {
    let (code, out, err) = run(line, input.as_bytes());
    assert_eq!((code, &err[..]), (0, ""), "{line}");
    out
}

#[test]
fn matches_come_best_first() {
    let input = "foo/barbaz\nxbxaxr\nbar\nnothing\nfoo-bar\n";
    assert_eq!(out("$FZR -f bar", input), "bar\nfoo/barbaz\nfoo-bar\nxbxaxr\n");
    assert_eq!(out("$FZR +s -f bar", input), "foo/barbaz\nxbxaxr\nbar\nfoo-bar\n");
    assert_eq!(out("$FZR --tac +s -f bar", input), "foo-bar\nbar\nxbxaxr\nfoo/barbaz\n");
    assert_eq!(out("$FZR -e -f 'bar | ^x !baz'", input), "bar\nfoo-bar\nxbxaxr\n");
}

#[test]
fn exit_codes() {
    assert_eq!(run("$FZR -f x", b"a\n"), (1, String::new(), String::new()));
    assert_eq!(run("$FZR -f ''", b""), (1, String::new(), String::new()));
    assert_eq!(run("$FZR -f x --print-query", b"a\n"), (1, "x\n".into(), String::new()));
    for (options, message) in [
        ("--no-such-option", "unknown option: --no-such-option"),
        ("--bind ctrl-a:zork", "unknown action: zork"),
        ("--bind zork:up", "unsupported key: zork"),
        ("--tiebreak zork", "invalid sort criterion: zork"),
    ] {
        let (code, out, err) = run(&format!("$FZR {options}"), b"");
        assert_eq!((code, &out[..], err.trim_end()), (2, "", message));
    }
}

#[test]
fn unsupported_options_are_named() {
    for option in ["--listen", "--man"] {
        let (code, _, err) = run(&format!("$FZR {option}"), b"");
        assert!(code == 2 && err.contains("not supported") && err.contains(option), "{err}");
    }
}

#[test]
fn what_is_printed() {
    assert_eq!(out("$FZR --print0 --print-query -f b", "ab\nb\n"), "b\0b\0ab\0");
    assert_eq!(out("$FZR --read0 -f b", "a\nb\0c\0"), "a\nb\n");
    assert_eq!(out("$FZR -d: -n2 -f b", "b:a\na:b\n"), "a:b\n");
    assert_eq!(out("$FZR -d: --with-nth 2 -f b", "b:a\na:b\n"), "a:b\n", "the whole line");
    assert_eq!(out("$FZR -d: --with-nth 2 --accept-nth '{1}-{n}' -f b", "b:a\na:b\n"), "a-1\n");
    assert_eq!(out("$FZR --ansi -f a", "\x1b[31mab\x1b[m\n"), "ab\n");
    assert_eq!(out("$FZR --tail 2 -f a", "a1\na2\na3\n"), "a2\na3\n");
    assert_eq!(out("$FZR --header-lines 1 -f a", "a1\na2\na3\n"), "a2\na3\n");
}

#[test]
fn bytes_that_are_no_text_survive() {
    let dir = Dir::new();
    let (code, ..) = run_in(&dir, "$FZR -f b > out", b"a\xffb\n\xfe\n");
    assert_eq!(code, 0);
    assert_eq!(std::fs::read(dir.path().join("out")).unwrap(), b"a\xffb\n");
}

/// Enough to be split between threads, in reading, matching and writing.
#[test]
fn many_items_stay_in_order() {
    let mut input = String::new();
    let mut expected = String::new();
    for i in 0..300_000 {
        input += &format!("{i}:item {}\n", i % 7);
        if i % 7 == 3 {
            expected += &format!("{i}:item 3\n");
        }
    }
    for options in ["", "+s", "--with-nth 1..", "--with-nth 1.. +s"] {
        let found = out(&format!("$FZR {options} --tiebreak index -d: -n2 -f \"'item' 3\""), &input);
        assert!(found == expected, "{options}: {} bytes instead of {}", found.len(), expected.len());
    }
    let reversed: String = expected.split_inclusive('\n').rev().collect();
    assert!(out("$FZR --tac +s -f \"'item' 3$\"", &input) == reversed);
}

#[test]
fn nobody_reads_the_output() {
    let input = "some line\n".repeat(1_000_000);
    let (code, out, err) = run("$FZR -f line | head -1", input.as_bytes());
    assert_eq!((code, &out[..], &err[..]), (0, "some line\n", ""));
}

#[test]
fn where_options_come_from() {
    let dir = Dir::new();
    dir.write("options", "# mine\n--print-query\n");
    let with = |env: &str| run_in(&dir, &format!("{env} $FZR -f a"), b"b\na\n").1;
    assert_eq!(with(""), "a\n");
    assert_eq!(with("FZF_DEFAULT_OPTS='--tac -f b'"), "a\n", "the command line comes last");
    assert_eq!(with("FZF_DEFAULT_OPTS=--print-query"), "a\na\n");
    if std::env::var_os("FZR_UNDER_TEST").is_some() {
        return;
    }
    assert_eq!(with("FZR_DEFAULT_OPTS=--print-query"), "a\na\n");
    assert_eq!(with("FZR_DEFAULT_OPTS= FZF_DEFAULT_OPTS=--print-query"), "a\n", "ours replaces fzf's");
    assert_eq!(with("FZR_DEFAULT_OPTS_FILE=options"), "a\na\n");
    let (code, _, err) = run_in(&dir, "FZR_DEFAULT_OPTS=--zork $FZR -f a", b"");
    assert_eq!((code, err.trim_end()), (2, "$FZR_DEFAULT_OPTS: unknown option: --zork"));
}

#[test]
fn version_and_help() {
    assert!(out("$FZR --version", "").starts_with(char::is_numeric));
    let help = out("$FZR --help", "");
    assert!(help.contains("--grep") && help.contains("--filter"));
}

#[test]
fn contents_behind_links_are_found_once() {
    let dir = Dir::new();
    dir.write("tree/real/a", "needle\n");
    std::os::unix::fs::symlink("real", dir.path().join("tree/link")).unwrap();
    std::os::unix::fs::symlink("real/a", dir.path().join("tree/b")).unwrap();
    std::os::unix::fs::symlink("tree", dir.path().join("root")).unwrap();
    let grep = |options: &str| {
        let (code, out, err) = run_in(&dir, &format!("$FZR --grep {options} -f needle"), b"");
        assert_eq!((code, &err[..]), (0, ""), "{options}");
        let mut files: Vec<_> = out.lines().filter_map(|l| Some(l.split_once(':')?.0.to_owned())).collect();
        files.sort();
        files.join(" ")
    };
    assert_eq!(grep("--walker-root tree"), "tree/real/a");
    assert_eq!(grep("--walker-root tree --walker file,follow"), "tree/b tree/link/a tree/real/a");
    // One that is named is searched all the same.
    assert_eq!(grep("--walker-root root"), "root/real/a");
}
