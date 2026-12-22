//! The finder on a terminal, used with keys.
mod support;

use std::time::{Duration, Instant};
use support::{Dir, Session};

const ENTER: &str = "\r";
const ESC: &str = "\x1b";
const TAB: &str = "\t";
const UP: &str = "\x1b[A";
const BACKSPACE: &str = "\x7f";
const CTRL_A: &str = "\x01";
const CTRL_B: &str = "\x02";
const CTRL_G: &str = "\x07";
const CTRL_P: &str = "\x10";

fn is_fzf() -> bool {
    std::env::var_os("FZR_UNDER_TEST").is_some()
}

fn ends(s: Session, code: i32, output: &str) {
    assert_eq!(s.finish(), (code, output.into()));
}

#[test]
fn type_and_accept() {
    let mut s = Session::start("seq 100 | $FZR --no-unicode --no-separator --no-scrollbar");
    s.see_rows(&[
        "  10", "  9", "  8", "  7", "  6", "  5", "  4", "  3", "  2", "> 1", "  100/100", ">",
    ]);
    s.keys("3");
    s.see("  19/100");
    s.keys("9");
    s.see_rows(&["> 39", "  1/100", "> 39"]);
    s.keys(BACKSPACE);
    s.see("  19/100");
    s.keys(UP);
    s.see("> 30");
    s.keys(ENTER);
    ends(s, 0, "30\n");
}

#[test]
fn leave_without_a_choice() {
    let mut s = Session::start("seq 100 | $FZR --height 5");
    s.see("100/100");
    s.keys(ESC);
    ends(s, 130, "");

    let mut s = Session::start("seq 100 | $FZR --print-query");
    s.keys("zz");
    s.see("0/100");
    s.keys(ENTER);
    ends(s, 1, "zz\n");
}

/// Enter must not take what was found for only a part of the query. fzf does.
#[test]
fn typing_ahead_of_the_search() {
    if is_fzf() {
        return;
    }
    for bind in ["enter:accept", "enter:transform:echo accept"] {
        let mut s = Session::start(&format!("seq 500000 | $FZR --bind '{bind}'"));
        s.see("500000/500000");
        s.keys("499999\r");
        ends(s, 0, "499999\n");
    }
}

#[test]
fn typing_while_input_goes_on() {
    let mut s = Session::start("(seq 1000; while sleep 0.2; do echo; done) | $FZR");
    s.see("▌ 1");
    s.keys("77");
    s.see("> 77");
    s.see(" 28/10");
    let start = Instant::now();
    s.keys(ENTER);
    ends(s, 0, "77\n");
    assert!(start.elapsed() < Duration::from_secs(5), "waited for the input");
}

#[test]
fn choose_several() {
    let mut s = Session::start("seq 9 | $FZR -m2 --bind up:up,ctrl-a:select-all");
    s.see("9/9 (0/2)");
    s.keys(UP);
    s.keys(TAB);
    s.see("(1/2)");
    s.keys(UP);
    s.keys(UP);
    s.keys(TAB);
    s.see("(2/2)");
    s.keys(UP);
    s.keys(UP);
    s.keys(UP);
    s.keys(TAB);
    s.keys(ENTER);
    // In the order they were selected, and no more than two.
    ends(s, 0, "2\n3\n");
}

#[test]
fn one_or_none() {
    ends(Session::start("seq 100 | $FZR -1 -q 77"), 0, "77\n");
    ends(Session::start("seq 100 | $FZR -0 -q zz"), 1, "");
    let mut s = Session::start("seq 100 | $FZR -1 -0 -q 7");
    s.see("19/100");
    s.keys(ESC);
    ends(s, 130, "");
}

#[test]
fn expected_keys() {
    let mut s = Session::start("seq 9 | $FZR --expect ctrl-b,a --print-query");
    s.see("9/9");
    s.keys(CTRL_B);
    ends(s, 0, "\nctrl-b\n1\n");
}

#[test]
fn events_run_actions() {
    let line = "seq 100 | $FZR --bind 'start:change-prompt(S>),load:change-header(loaded),\
                change:transform-footer(echo q={q} n=$FZF_MATCH_COUNT),\
                result:execute-silent(echo $FZF_MATCH_COUNT >> results),\
                one:execute-silent(echo one >> singles),zero:execute-silent(echo zero >> singles),\
                focus:transform-border-label(echo at {}),backward-eof:abort' --border";
    let mut s = Session::start(line);
    s.see("S>");
    s.see("loaded");
    s.see("at 1");
    s.keys("55");
    s.see("q=55");
    s.see("at 55");
    s.until("the event for one", |s| s.dir.read("singles").ends_with("one\n"));
    s.keys("5");
    s.until("the event for none", |s| s.dir.read("singles").ends_with("zero\n"));
    s.keys(&BACKSPACE.repeat(3));
    s.see("100/100");
    s.keys(BACKSPACE);
    ends(s, 130, "");
}

#[test]
fn actions_in_a_row() {
    let line = "seq 100 | $FZR --bind 'ctrl-a:change-query(4),a:put(5)+print(x{q}),ctrl-b:trigger(a,a)+transform(echo first+accept)'";
    let mut s = Session::start(line);
    s.see("100/100");
    s.keys(CTRL_A);
    s.see("19/100");
    s.keys(CTRL_B);
    // `print` does not fill in placeholders, and there is no search between
    // the actions.
    ends(s, 0, "x{q}\nx{q}\n4\n");
}

/// The list has become shorter than the cursor was far up.
#[test]
fn accept_after_the_list_has_shrunk() {
    for accept in ["ctrl-a:change-query(99)+wait+accept", "ctrl-a:change-query(99),result-final:transform:[ $FZF_QUERY ] && echo accept"] {
        let mut s = Session::start(&format!("seq 100 | $FZR --no-unicode --bind 'load:pos(50),{accept}'"));
        s.see("> 50");
        s.keys(CTRL_A);
        ends(s, 0, "99\n");
    }
}

#[test]
fn jump_labels() {
    let mut s = Session::start("seq 100 | $FZR --bind ctrl-a:jump-accept --no-unicode --no-info --no-scrollbar");
    s.see("> 1");
    s.keys(CTRL_A);
    s.see("l 9");
    s.see("q 10");
    s.keys("q");
    ends(s, 0, "10\n");
}

/// Raw mode shows what does not match, and that includes excluded items.
#[test]
fn raw_mode_keeps_excluded_items() {
    let mut s = Session::start("seq 5 | $FZR --raw --bind ctrl-a:exclude --no-unicode --no-scrollbar --gutter-raw ' ' --info=inline --no-separator");
    s.see("> 1");
    s.keys(CTRL_A);
    s.until("item 1 to stop matching", |s| s.shows("4/5"));
    s.see_rows(&["  5", "  4", "  3", "  2", "> 1", ">   < 4/5"]);
    s.keys(ESC);
    ends(s, 130, "");
}

#[test]
fn reload_replaces_the_items() {
    let mut s = Session::start("seq 5 | $FZR --bind 'ctrl-a:reload(sleep 0.3; seq 10 {q}2),ctrl-b:reload-sync(sleep 0.3; echo last)'");
    s.see("5/5");
    s.keys("1");
    s.see("1/5");
    s.keys(CTRL_A);
    s.see("3/3");
    s.see("> 1");
    s.keys(CTRL_B);
    if is_fzf() {
        // It never loads the items if the query changes at once.
        s.pump_for(Duration::from_millis(50));
    }
    s.keys(BACKSPACE);
    // Still the old items while the new ones are on their way.
    s.see("3/3");
    s.see("1/1");
    s.keys(ENTER);
    ends(s, 0, "last\n");
}

/// A command that is only just being started ends with the finder, too.
#[test]
fn leave_while_a_command_starts() {
    // The shell takes a while to be found.
    let path = "PATH=$(printf '/none%.0s:' $(seq 10000))$PATH";
    let finder = "$FZR --with-shell 'sh -c' --prompt \"$i> \" --bind 'change:reload(sleep 0.5; echo > late)'";
    let runs = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let list = runs.join(" ");
    let mut s = Session::start(&format!("for i in {list}; do echo 1 | {path} {finder}; done; sleep 1; test ! -e late"));
    for (ms, run) in runs.iter().enumerate() {
        s.until("next one", |s| s.shows(&format!("{run}>")) && s.shows("1/1"));
        s.keys("x");
        std::thread::sleep(Duration::from_millis(ms as u64));
        s.keys("\x03");
    }
    ends(s, 0, "");
}

#[test]
fn other_programs() {
    let line = "seq 9 | $FZR -m --bind 'ctrl-a:execute(echo hello {}; read line < /dev/tty; echo \"$line\" {} > read),\
                ctrl-b:become(echo {+1} {q} \"$FZF_POS\")'";
    let mut s = Session::start(line);
    s.see("9/9");
    s.keys(UP);
    s.keys(CTRL_A);
    s.see("hello 2");
    // The program gets the keys, and the terminal in its usual mode.
    s.keys("typed\n");
    s.see_file("read", "typed 2\n");
    s.see("9/9");
    s.keys(TAB);
    s.keys(TAB);
    s.see("(2)");
    s.keys(CTRL_B);
    ends(s, 0, "2 1  1\n");
}

/// ctrl-c ends a command that everything waits for. fzf waits for its output.
#[test]
fn interrupted_commands() {
    if is_fzf() {
        return;
    }
    // The shell is not the only one to have the output open.
    let bind = "ctrl-a:transform-query(echo > started; sleep 60 | cat; echo late),ctrl-b:transform-query(echo abc)";
    let mut s = Session::start(&format!("seq 100 | $FZR --bind '{bind}'"));
    s.see("100/100");
    s.keys(CTRL_A);
    s.see_file("started", "\n");
    s.keys("\x03");
    s.keys(CTRL_B);
    s.see("> abc");
    s.keys(ESC);
    ends(s, 130, "");
}

#[test]
fn preview_of_a_command() {
    let line = "printf 'a b\\nc d\\n' | $FZR --preview 'echo {2}-{q}-{n}; seq 100' --preview-window 'right,50%,noinfo,+50' --bind ctrl-a:toggle-preview";
    let mut s = Session::start(line);
    s.see("│ 49");
    s.keys(CTRL_A);
    s.until("a hidden preview", |s| !s.shows("49"));
    s.keys(CTRL_A);
    s.see("│ 49");
    let mut s = Session::start("printf 'a b\\nc d\\n' | $FZR --preview 'echo {2}-{q}-{n}'");
    s.see("│ b--0");
    s.keys("d");
    s.see("│ d-d-1");
    s.keys(ESC);
    ends(s, 130, "");

    // As many lines as fit in the window are one too many: its last row is
    // left with a line break.
    let mut s = Session::start("echo a | $FZR --preview 'seq 3' --preview-window up,3,border-line");
    s.see("1/3");
    s.keys(ESC);
    ends(s, 130, "");
}

/// A slow preview must neither hold up the finder nor outlive it.
#[test]
fn slow_previews_are_stopped() {
    let mut s = Session::start("seq 9 | $FZR --preview 'echo $$ > pid; echo shown; sleep 100'");
    s.see("shown");
    s.keys("7");
    s.see("1/9");
    let id = s.dir.read("pid");
    s.keys(ENTER);
    let gone = format!("for i in $(seq 100); do kill -0 {} 2> /dev/null || exit 0; sleep 0.05; done; exit 1", id.trim());
    ends(s, 0, "7\n");
    assert_eq!(support::run(&gone, b"").0, 0, "the preview still runs");
}

#[test]
fn history() {
    let dir = Dir::new();
    dir.write("history", "one\ntwo\n");
    let mut s = Session::with(40, 8, dir, "echo 2 two | $FZR --history history; cat history");
    s.see("1/1");
    s.keys("2");
    s.keys(CTRL_P);
    s.see("> two");
    s.keys(CTRL_P);
    s.see("> one");
    s.keys("\x0e\x0e");
    s.see("> 2");
    s.keys(ENTER);
    ends(s, 0, "2 two\none\ntwo\n2\n");
}

#[test]
fn mouse() {
    let mut s = Session::start("seq 100 | $FZR --no-separator --bind 'double-click:accept'");
    s.see("100/100");
    // Rows from the top: 10 to 1, the counter, the prompt.
    s.keys("\x1b[<0;5;6M\x1b[<0;5;6m");
    s.until("item 5 to be current", |s| s.term.cell(2, 5).style.bg != s.term.cell(2, 4).style.bg);
    std::thread::sleep(Duration::from_millis(600));
    s.keys("\x1b[<0;5;8M\x1b[<0;5;8m\x1b[<0;5;8M\x1b[<0;5;8m");
    ends(s, 0, "3\n");
}

#[test]
fn ghost_text_and_tracking() {
    let mut s = Session::start("seq 9 | $FZR --no-unicode --ghost type --info inline --bind ctrl-a:track,ctrl-b:toggle-track --no-separator");
    s.see("> type < 9/9");
    s.keys("5");
    s.see("> 5  < 1/9");
    s.keys(CTRL_A);
    s.see("1/9 +t");
    s.keys(CTRL_B);
    s.keys("x");
    s.see("> 5x  < 0/9");
    // Without an item there is nothing to stay on.
    s.keys(CTRL_A);
    s.see("0/9 +T");
    s.keys(ESC);
    ends(s, 130, "");
}

#[test]
fn pasted_text_is_no_keys() {
    if is_fzf() {
        return;
    }
    let mut s = Session::start("printf 'a\\nb\\n' | $FZR --bind b:abort");
    s.see("2/2");
    s.keys("\x1b[200~b\x1b[201~");
    s.see("> b");
    s.keys(ENTER);
    ends(s, 0, "b\n");
}

#[test]
fn resize() {
    let mut s = Session::start("seq 100 | $FZR --bind 'resize:transform-header(echo $FZF_COLUMNS x $FZF_LINES)'");
    s.see("100/100");
    s.resize(40, 8);
    s.see("40 x 8");
    assert!(!s.shows("▌ 7"));
    s.resize(80, 20);
    s.see("80 x 20");
    s.see("▌ 16");
    s.keys(ESC);
    ends(s, 130, "");
}

#[test]
fn signals() {
    for (signal, code) in [(libc::SIGTERM, 130), (libc::SIGHUP, 130), (libc::SIGINT, 130)] {
        // `exec` leaves nobody else to die of the signal.
        let mut s = Session::start("exec $FZR --bind start:reload:'seq 9'");
        s.see("9/9");
        s.signal(signal);
        ends(s, code, "");
    }
}

/// Neither work nor output while nothing happens.
#[test]
fn idle() {
    let mut s = Session::start("seq 100 | $FZR --preview 'echo {}'");
    s.see("100/100");
    s.see("│ 1");
    s.pump_for(Duration::from_millis(300));
    let before = s.term.bytes;
    s.pump_for(Duration::from_millis(500));
    assert_eq!(s.term.bytes, before);
}

/// Input that comes in steadily must not be drawn more often than useful.
#[test]
fn few_frames_while_loading() {
    // Not `seq`, which rounds numbers this large on macOS.
    let mut s = Session::start("yes | head -n 3000000 | $FZR");
    s.see("3000000/3000000");
    assert!(s.term.bytes < 200_000, "{} bytes", s.term.bytes);
    s.keys(ESC);
    ends(s, 130, "");
}

fn tree() -> Dir {
    let dir = Dir::new();
    dir.write(".gitignore", "target\n");
    dir.write(".git/HEAD", "ref: refs/heads/main\n");
    dir.write(".git/objects/none", "");
    dir.write(".git/refs/none", "");
    dir.write("src/main.rs", "fn main() {\n    let needle = 1;\n}\n");
    dir.write("src/lib.rs", "needle one\nneedle two\n");
    dir.write("target/built.rs", "needle\n");
    dir
}

#[test]
fn files_of_the_directory() {
    if is_fzf() {
        return;
    }
    let mut s = Session::with(60, 12, tree(), "$FZR -q .rs");
    s.see("2/3");
    s.keys(" m");
    s.keys(ENTER);
    ends(s, 0, "src/main.rs\n");

    let mut s = Session::with(60, 12, tree(), "$FZR --no-ignore --no-cache -q .rs");
    s.see("3/4");
    s.keys(" built");
    s.keys(ENTER);
    ends(s, 0, "target/built.rs\n");
}

#[test]
fn contents_of_files() {
    if is_fzf() {
        return;
    }
    let mut s = Session::with(100, 12, tree(), "$FZR --grep --preview");
    s.see("grep>");
    s.keys("needle");
    s.see("3/3");
    // The line itself, in its surroundings.
    s.keys(CTRL_G);
    s.see("filter>");
    s.keys("main");
    s.see("1/3");
    s.see("fn main() {");
    s.see("    let needle = 1;");
    s.keys(CTRL_G);
    s.see("grep> needle");
    s.see("3/3");
    s.keys(" two");
    s.see("1/1");
    s.keys(ENTER);
    ends(s, 0, "src/lib.rs:2:1:needle two\n");
}

/// Enter waits for the contents to be searched, too.
#[test]
fn typing_ahead_of_a_content_search() {
    if is_fzf() {
        return;
    }
    let dir = tree();
    // Enough to be busy for a moment.
    let line = "all work and no play makes a dull boy\n".repeat(200);
    (0..200).for_each(|i| dir.write(&format!("work/{i}"), &line));
    let mut s = Session::with(100, 12, dir, "$FZR --grep");
    s.see("0/0");
    s.keys(&format!("needle two{ENTER}"));
    ends(s, 0, "src/lib.rs:2:1:needle two\n");
}

#[test]
fn an_incomplete_regular_expression() {
    if is_fzf() {
        return;
    }
    let mut s = Session::with(80, 8, tree(), "$FZR --grep=regex");
    s.keys("(one");
    s.see("invalid regex");
    s.keys("|two)$");
    s.see("2/2");
    s.keys(ESC);
    ends(s, 130, "");
}

#[test]
fn builtin_preview_of_files() {
    if is_fzf() {
        return;
    }
    let mut s = Session::with(80, 10, tree(), "$FZR --preview=builtin -q main");
    s.see("let needle = 1;");
    s.keys(&BACKSPACE.repeat(4));
    s.keys("lib");
    s.see("needle two");
    s.keys(ENTER);
    ends(s, 0, "src/lib.rs\n");
}
