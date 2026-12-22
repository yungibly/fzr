//! Habits and set-ups made for fzf, and what they lead to here.
mod support;

use std::process::Command;
use support::{Dir, Session, run, run_in};

const BACKSPACE: &str = "\x7f";

/// Waits for the file `go`, but not for ever: nobody stops the command when a
/// test fails.
const WAIT: &str = "for i in $(seq 400); do [ -e go ] && break; sleep 0.05; done";

#[test]
fn waiting_for_the_input_from_the_start() {
    let bind = "start:wait+last+transform-prompt(echo {}...)";
    let mut s = Session::start(&format!("(seq 9; {WAIT}; echo last) | $FZR --bind '{bind}'"));
    s.see("9/9 (..)");
    s.dir.write("go", "");
    s.see("last...");
}

/// As with a search tool that is run for every key and does not like what has
/// been typed so far.
#[test]
fn complaints_of_a_reloading_command_stay_off_the_screen() {
    let mut s = Session::start(
        "$FZR --disabled --bind 'start:reload(echo one; echo oops >&2),change:reload(echo oops >&2; echo {q})' \
         2> errors",
    );
    s.see("1/1");
    s.keys("(");
    s.see("▌ (");
    assert_eq!(s.dir.read("errors"), "");
}

/// Runs a function of the zsh integration, with a stand-in for `fzr`.
#[test]
fn completion_in_zsh_keeps_the_default_options() {
    if Command::new("zsh").arg("--version").output().is_err() {
        return;
    }
    let dir = Dir::new();
    let line = "$FZR --zsh > init && zsh -fic '
        source ./init
        _fzf_compgen_path() { }
        fzr() { print -r -- $FZR_DEFAULT_OPTS > seen }
        LBUFFER= __fzf_generic_path_completion \"\" \"cat \" _fzf_compgen_path -m \"\" \" \"'";
    let cases = [("FZF_DEFAULT_OPTS=--cycle", "--cycle"), ("FZR_DEFAULT_OPTS=--tac FZF_DEFAULT_OPTS=", "--tac")];
    for (set, expected) in cases {
        run_in(&dir, &format!("export {set}; {line}"), b"");
        assert!(dir.read("seen").contains(expected), "{set}: {}", dir.read("seen"));
    }
}

/// Editor plug-ins ask for the version before they use anything, and take
/// whatever is called `fzf` for it.
#[test]
fn in_the_place_of_fzf_the_version_is_that_of_fzf() {
    let (code, out, _) = run("ln -s \"$FZR\" fzf && ./fzf --version && $FZR --version", b"");
    let versions: Vec<&str> = out.lines().map(|l| l.split(' ').next().unwrap()).collect();
    assert_eq!((code, &versions[..]), (0, &["0.76.0", env!("CARGO_PKG_VERSION")][..]));
}

/// As a transform does when it has nothing to type.
#[test]
fn put_of_nothing_is_not_put_of_the_key() {
    let mut s = Session::start("seq 9 | $FZR --bind 'a:transform(echo \"put($NONE)\")+put(x),b:put()+put'");
    s.see("9/9");
    s.keys("ab");
    s.see("> xb");
}

/// The way to change the query of a finder without an input line.
#[test]
fn editing_while_the_input_is_shown_for_a_moment() {
    let mut s = Session::start(
        "seq 100 | $FZR --no-input --bind 'a:show-input+change-query(55)+hide-input,b:change-query(66)+up'",
    );
    s.see("▌ 9");
    s.keys("b");
    s.keys("a");
    s.see_rows(&["▌ 55"]);
}

/// Later keys must not take the place of the one that began it.
#[test]
fn put_in_the_background_types_the_key_that_asked_for_it() {
    let mut s = Session::start(&format!("seq 9 | $FZR --bind 'a:bg-transform:{WAIT}; echo put'"));
    s.see("9/9");
    s.keys("ab");
    s.see("> b");
    s.dir.write("go", "");
    s.see("> ba");
}

/// Until its replacement arrives, a list stays as it was filtered.
#[test]
fn reloading_with_the_search_turned_off() {
    let line = format!("seq 100 | $FZR -q 99 --bind 'b:exclude' --bind 'a:disable-search+reload:{WAIT}; seq 200'");
    let mut s = Session::start(&line);
    s.see("1/100");
    s.keys("a");
    // What is left of the old list has been searched after the reload began.
    s.keys("b");
    s.see("0/100");
    s.dir.write("go", "");
    s.see("200/200");
    s.keys(BACKSPACE);
    s.see("> 9");
    assert!(s.shows("200/200"));
}

/// The other end of the pipe that all have open sees its end only when none is
/// left.
#[test]
fn commands_end_with_us_even_while_they_start() {
    let line = "for i in $(seq 100); do $FZR --bind 'start:reload(sleep 60)+abort' < /dev/null; done \
                9>&1 > /dev/null | cat; echo ended >&2";
    Session::start(line).see("ended");
}

/// Stands in for tmux where the popup is as large as the terminal. Notes what
/// it is asked for.
const TMUX: &str = r#"#!/bin/sh
case $1 in
  display-message) echo 60 12 ;;
  *) echo "$@" > asked
     while [ "$1" != sh ]; do shift; done
     exec "$@" < /dev/tty > /dev/tty 2>&1 ;;
esac
"#;

/// Goes in front of a line, to run it as if in tmux.
const IN_TMUX: &str = "chmod +x bin/tmux; export PATH=\"$PWD/bin:$PATH\" TMUX=x TMUX_PANE=%1; ";

fn in_tmux(line: &str) -> Session {
    let dir = Dir::new();
    dir.write("bin/tmux", TMUX);
    Session::with(60, 12, dir, &format!("{IN_TMUX}{line}"))
}

#[test]
fn a_popup_where_fzf_tmux_would_split_the_pane() {
    let mut s = in_tmux("seq 9 | $FZR --height 5 --fzf-tmux -d");
    s.see("option");
    let _ = s.finish();

    // As much of the terminal as there is.
    let mut s = in_tmux("seq 9 | $FZR --fzf-tmux -d 99 -m -- --height 5 --query 7");
    s.see("1/9 (0)");
    s.keys("\r");
    let asked = s.dir.read("asked");
    assert!(asked.starts_with("display-popup -E -xC -y9999 -w100% -h12 -B "), "{asked}");
    assert_eq!(s.finish(), (0, "7\n".into()));
}

/// Vim cannot start a program without an input, so its plug-in says that
/// there is none.
#[test]
fn a_popup_that_reads_nothing() {
    let mut s = in_tmux("echo input | FZR_DEFAULT_COMMAND='echo walked' $FZR --tmux 90%,60% --force-tty-in");
    s.see("walked");
}

/// What the shells run for the settings of fzf-tmux, in the function that
/// people call in widgets of their own, and in ours.
#[test]
fn shells_ask_for_a_popup_in_place_of_fzf_tmux() {
    // A stand-in for `fzr` notes its arguments. The rest of each function
    // fails, as there is no line to edit.
    let shells = [
        ("bash", "bash --norc -ic", "fzr() { echo \"$@\" >> seen; }", "__fzf_select__; __fzf_comprun cat -m"),
        ("zsh", "zsh -fic", "fzr() { echo \"$@\" >> seen }", "LBUFFER=; fzf-history-widget; __fzf_comprun cat -m"),
        ("fish", "fish --no-config -c", "function fzr; echo $argv >> seen; end", "fzf-file-widget; echo a | fzf_complete"),
    ];
    let cases = [
        ("FZF_TMUX=", ""),
        ("FZF_TMUX=1", "--fzf-tmux -d40% --"),
        ("FZF_TMUX=1 FZF_TMUX_HEIGHT=9", "--fzf-tmux -d9 --"),
        ("FZF_TMUX_OPTS='-p 80%,60%'", "--fzf-tmux -p 80%,60% --"),
    ];
    for (shell, start, stand_in, ours) in shells {
        if Command::new(shell).arg("--version").output().is_err() {
            continue;
        }
        for (set, layout) in cases {
            let line = format!(
                "mkdir bin; ln -s \"$FZR\" bin/fzr; export PATH=\"$PWD/bin:$PATH\" TMUX_PANE=%1 {set}; \
                 $FZR --{shell} > init; {start} 'source ./init; {stand_in}; __fzfcmd > command; {ours}'"
            );
            let dir = Dir::new();
            run_in(&dir, &line, b"");
            assert_eq!(dir.read("command").trim_end(), format!("fzr {layout}").trim_end(), "{shell} {set}");
            let seen = dir.read("seen").replace("-d ", "-d");
            let seen: Vec<&str> = seen.lines().collect();
            assert_eq!(seen.len(), 2, "{shell} {set}: {seen:#?}");
            assert!(seen[0].starts_with(layout), "widget in {shell} {set}: {seen:#?}");
            // The completion of fish only looks at $FZF_TMUX, as that of fzf.
            let layout = if shell == "fish" && !set.contains("FZF_TMUX=1") { "" } else { layout };
            assert!(seen[1].starts_with(layout), "completion in {shell} {set}: {seen:#?}");
            assert_eq!(seen[1].contains("--fzf-tmux"), !layout.is_empty(), "completion in {shell} {set}: {seen:#?}");
        }
    }
}

/// A click is a press and a release.
#[test]
fn the_last_action_before_a_click_is_one_of_the_mouse() {
    let mut s = Session::start(
        "seq 9 | $FZR --header head --footer foot --style full --bind 'a:up' \
         --bind 'click-header,click-footer:execute-silent:echo $FZF_ACTION >> actions'",
    );
    s.see("9/9");
    let row = |s: &Session, text: &str| s.term.text().iter().position(|r| r.contains(text)).unwrap() + 1;
    for (text, seen) in [("head", "mouse\n"), ("foot", "mouse\nmouse\n")] {
        let at = format!("\x1b[<0;6;{}", row(&s, text));
        s.keys(&format!("a{at}M{at}m"));
        s.see_file("actions", seen);
    }
}

/// Like the keys, while the finder waits for something.
#[test]
fn the_mouse_does_nothing_during_wait() {
    let mut s = Session::start(&format!(
        "(seq 9; {WAIT}) | $FZR --bind 'a:wait,b:transform-header:echo item $FZF_POS' --bind 'left-click:change-header:clicked'"
    ));
    s.see("9/9");
    // ctrl-g ends the waiting.
    s.keys("a\x1b[<0;6;5M\x1b[<0;6;5m\x07b");
    s.see("item 1");
    s.keys("\x1b[<0;6;8M\x1b[<0;6;8m");
    s.see("clicked");
    s.dir.write("go", "");
}

/// Programs that ask for the name of the terminal, such as emacsclient, get
/// one that means something elsewhere.
#[test]
fn a_terminal_with_a_name() {
    for option in ["--no-tty-default", "--tty-default \"$(tty)\"", "--tty-default /dev/null"] {
        let mut s = Session::start(&format!("tty > name; seq 9 | $FZR {option} --bind 'a:execute:tty > seen'"));
        s.see("9/9");
        s.keys("a");
        let name = s.dir.read("name");
        s.see_file("seen", &name);
        assert_ne!(name, "/dev/tty\n");
    }
}

/// Commands that may be ended at any time must not leave the index of git
/// locked. Those that somebody waits for may do all they want.
#[test]
fn git_locks_nothing_in_the_background() {
    let show = "echo \"<${GIT_OPTIONAL_LOCKS-unset}>\"";
    let line = format!(
        "$FZR --preview '{show}' --bind 'start:reload({show}),a:bg-transform-header({show}),\
         b:execute({show} > foreground)'"
    );
    let count = |s: &Session, text: &str| s.term.text().concat().matches(text).count();
    let mut s = Session::start(&format!("unset GIT_OPTIONAL_LOCKS; {line}"));
    s.until("the list and the preview", |s| count(s, "<0>") == 2);
    s.keys("a");
    s.until("the header", |s| count(s, "<0>") == 3);
    s.keys("b");
    s.see_file("foreground", "<unset>\n");
    let mut s = Session::start(&format!("export GIT_OPTIONAL_LOCKS=1; {line}"));
    s.until("what was asked for", |s| count(s, "<1>") == 2);
}
