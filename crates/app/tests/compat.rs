//! Habits and set-ups made for fzf, and what they lead to here.
mod support;

use std::process::Command;
use support::{Dir, Session, run_in};

const ENTER: &str = "\r";

fn ends(s: Session, code: i32, output: &str) {
    assert_eq!(s.finish(), (code, output.into()));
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
    s.keys(ENTER);
    ends(s, 0, "(\n");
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
