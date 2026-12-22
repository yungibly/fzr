//! Habits and set-ups made for fzf, and what they lead to here.
mod support;

use support::Session;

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
