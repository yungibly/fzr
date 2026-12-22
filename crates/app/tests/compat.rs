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
