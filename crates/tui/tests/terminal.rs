//! Runs a small application on a pseudo-terminal, started by a small shell
//! with job control, and looks at what a terminal would show. The same binary
//! plays all three parts.
#[path = "support/app.rs"]
mod app;
#[path = "support/emulator.rs"]
mod emulator;
#[path = "support/session.rs"]
mod session;
#[path = "support/tmux.rs"]
mod tmux;

use session::Session;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

const TESTS: &[(&str, fn())] = &[
    ("full_screen", full_screen),
    ("area_below_the_cursor", area_below_the_cursor),
    ("area_at_the_bottom", area_at_the_bottom),
    ("area_after_a_partial_line", area_after_a_partial_line),
    ("area_with_the_cursor_below", area_with_the_cursor_below),
    ("heights", heights),
    ("adaptive_height", adaptive_height),
    ("no_clear", no_clear),
    ("keys_reach_the_application", keys_reach_the_application),
    ("mouse_in_an_area", mouse_in_an_area),
    ("resize", resize),
    ("resize_moves_the_area", resize_moves_the_area),
    ("resize_makes_room", resize_makes_room),
    ("zoom", zoom),
    ("another_program_gets_the_terminal", another_program_gets_the_terminal),
    ("stop_and_continue", stop_and_continue),
    ("continue_without_a_stop", continue_without_a_stop),
    ("continued_without_a_reason", continued_without_a_reason),
    ("restored_however_it_ends", restored_however_it_ends),
    ("signals_end_the_event_loop", signals_end_the_event_loop),
    ("paste_mode_is_left_as_found", paste_mode_is_left_as_found),
    ("terminals_that_know_less", terminals_that_know_less),
    ("typed_before_the_start", typed_before_the_start),
    ("standard_streams_stay_free", standard_streams_stay_free),
    ("frames_are_small", frames_are_small),
    ("hangup", hangup),
    ("tmux_shows_the_same", tmux_shows_the_same),
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--app") => return app::run(&args[1..]),
        Some("--shell") => return session::shell(&args[1..]),
        _ => {}
    }
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let mut failed = 0;
    for (name, test) in TESTS {
        if !filters.is_empty() && !filters.iter().any(|f| name.contains(f.as_str())) {
            continue;
        }
        let ok = catch_unwind(AssertUnwindSafe(test)).is_ok();
        failed += !ok as i32;
        println!("test {name} ... {}", if ok { "ok" } else { "FAILED" });
    }
    std::process::exit((failed > 0) as i32);
}

/// Two lines of output and the line that started the application.
const BEFORE: &str = "one\r\ntwo\r\n$ app\r\n";

fn start(app: &str) -> Session {
    Session::start(80, 24, BEFORE, app)
}

fn full_screen() {
    let mut s = start("full");
    s.until_drawn();
    assert!(s.term.alternate());
    assert_eq!(s.term.text()[..3], ["> ", "80x24", "item 0"].map(str::trim_end));
    assert_eq!(s.term.row(23), "bottom");
    assert_eq!((s.term.x, s.term.y), (2, 0));
    s.type_keys("ab");
    s.until("the query", |s| s.term.row(0) == "> ab");
    assert_eq!((s.term.x, s.term.y), (4, 0));
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["one", "two", "$ app", "$"]);
}

fn area_below_the_cursor() {
    let mut s = start("6");
    s.until_drawn();
    assert!(!s.term.alternate());
    assert_eq!(
        s.term.text(),
        ["one", "two", "$ app", ">", "80x6", "item 0", "item 1", "item 2", "bottom"]
    );
    assert_eq!((s.term.x, s.term.y), (2, 3));
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["one", "two", "$ app", "$"]);
}

fn area_at_the_bottom() {
    let mut s = Session::start(40, 8, "1\r\n2\r\n3\r\n4\r\n5\r\n6\r\n$ app\r\n", "5");
    s.until_drawn();
    assert_eq!(s.term.text(), ["5", "6", "$ app", ">", "40x5", "item 0", "item 1", "bottom"]);
    assert_eq!(s.term.history, ["1", "2", "3", "4"]);
    // The mouse still points at the right row.
    s.type_keys("\x1b[<0;1;5M");
    s.until_line("mouse Down(Left) 0,1");
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["5", "6", "$ app", "$"]);
}

fn area_after_a_partial_line() {
    for (rows, before) in [(24, "one\r\n$ cd "), (4, "one\r\ntwo\r\nthree\r\n$ cd ")] {
        let mut s = Session::start(40, rows, before, "3");
        s.until_drawn();
        let text = s.term.text();
        assert_eq!(text[text.len() - 4..], ["$ cd", ">", "40x3", "bottom"]);
        s.type_keys(&format!("\x1b[<0;1;{}M", text.len() - 1));
        s.until_line("mouse Down(Left) 0,1");
        s.type_keys("\r");
        // The shell goes on where the line had ended.
        s.finish("exit 0");
        assert_eq!(s.term.text().last().unwrap(), "$ cd $", "{:?}", s.term.text());
    }
}

/// As with the prompt at the bottom, which is the default layout
fn area_with_the_cursor_below() {
    for (end, before) in [("\r", BEFORE), ("\x1bOP", BEFORE), ("\r", "one\r\n$ cd ")] {
        let mut s = Session::start(80, 12, before, "~100%,items=2,cursor-last");
        s.until("the cursor", |s| s.term.row(s.term.y) == "bottom");
        let first = s.term.y - 4;
        // Each frame has the cursor on another row.
        s.type_keys("\x1b[17~\x1b[17~");
        s.until("more rows", |s| s.term.y == first + 6);
        s.type_keys("\x1b[18~\x1b[18~\x1b[18~");
        s.until("fewer rows", |s| s.term.y == first + 3);
        assert_eq!(s.term.text()[first..], [">", "80x4", "item 0", "bottom"]);
        s.type_keys(end);
        if end == "\r" {
            s.finish("exit 0");
            let last = if before == BEFORE { "$" } else { "$ cd $" };
            assert_eq!(s.term.text()[first - 1..].last().unwrap(), last);
        } else {
            s.finish(if cfg!(panic = "abort") { "signal 6" } else { "exit 101" });
        }
        assert!(!s.term.text().iter().any(|r| r.starts_with('>') || r == "80x4"), "{:?}", s.term.text());
    }
}

fn heights() {
    for (height, size) in [
        ("50%", "80x12"),
        ("33%", "80x7"),
        ("10%,min=5", "80x5"),
        ("10", "80x10"),
        ("100", "80x24"),
        ("-4", "80x20"),
        ("-40,min=3", "80x3"),
        ("1", ""),
    ] {
        let mut s = start(height);
        s.until_drawn();
        let text = s.term.text().join("\n");
        assert!(text.contains(size), "{height}: {text}");
        s.type_keys("\r");
        s.finish("exit 0");
        assert_eq!(s.term.text().last().unwrap(), "$");
    }
}

fn adaptive_height() {
    let mut s = Session::start(40, 12, "1\r\n2\r\n3\r\n4\r\n5\r\n$ app\r\n", "~100%,items=2");
    s.until_drawn();
    let before = ["1", "2", "3", "4", "5", "$ app"];
    assert_eq!(s.term.text(), [&before[..], &[">", "40x5", "item 0", "item 1", "bottom"]].concat());
    // Grows within the screen, then by scrolling it.
    s.type_keys("\x1b[17~");
    s.until("one more item", |s| s.term.text().contains(&"item 2".to_owned()));
    assert_eq!(s.term.text(), [&before[..], &[">", "40x6", "item 0", "item 1", "item 2", "bottom"]].concat());
    s.type_keys("\x1b[17~\x1b[17~");
    s.until("three more items", |s| s.term.text().contains(&"item 4".to_owned()));
    s.until("the bottom", |s| s.term.row(11) == "bottom");
    assert_eq!(
        s.term.text(),
        [&before[2..], &[">", "40x8", "item 0", "item 1", "item 2", "item 3", "item 4", "bottom"]].concat()
    );
    assert_eq!((s.term.x, s.term.y), (2, 4));
    s.type_keys("\x1b[<0;1;5M");
    s.until_line("mouse Down(Left) 0,0");
    // Shrinks in place.
    s.type_keys("\x1b[18~\x1b[18~\x1b[18~\x1b[18~");
    s.until("fewer items", |s| s.term.text().last().unwrap() == "bottom" && s.term.text().len() == 8);
    assert_eq!(s.term.text(), [&before[2..], &[">", "40x4", "item 0", "bottom"]].concat());
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), [&before[2..], &["$"]].concat());
}

fn no_clear() {
    let mut s = start("5,no-clear");
    s.until_drawn();
    s.type_keys("x\x1b[B");
    s.until("the query", |s| s.term.row(3) == "> x");
    s.type_keys("\r");
    s.finish("exit 0");
    // The next one draws over it from the same place.
    assert_eq!(s.term.text(), ["one", "two", "$ app", "$ x", "80x5", "item 0", "item 1", "bottom"]);

    let mut s = Session::start(40, 8, "1\r\n2\r\n3\r\n4\r\n5\r\n6\r\n$ app\r\n", "5,no-clear");
    s.until_drawn();
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["5", "6", "$ app", "$", "40x5", "item 0", "item 1", "bottom"]);

    // It grows over what another program left there.
    let before = "$ app\r\nold 1\r\nold 2\r\nold 3\r\nold 4\r\nold 5\x1b[4A\r";
    let mut s = Session::start(40, 12, before, "~100%,items=0,no-clear");
    s.until_drawn();
    assert_eq!(s.term.text(), ["$ app", ">", "40x3", "bottom", "old 4", "old 5"]);
    s.type_keys("\x1b[17~");
    s.until("one more item", |s| s.term.row(3) == "item 0");
    assert_eq!(s.term.text(), ["$ app", ">", "40x4", "item 0", "bottom"]);
    s.type_keys("\r");
    s.finish("exit 0");

    let mut s = start("full,no-clear");
    s.until_drawn();
    s.type_keys("\r");
    s.finish("exit 0");
    assert!(s.term.alternate());
    assert_eq!(s.term.row(23), "bottom");
}

fn keys_reach_the_application() {
    let mut s = start("6");
    s.until_drawn();
    s.type_keys("a\x1b[1;5A");
    s.until_line("key a");
    s.until_line("key ctrl-up");
    // One character in two reads, further apart than the delay for Esc
    s.send(&[0xed, 0x95]);
    s.pump_for(Duration::from_millis(200));
    s.send(&[0x9c]);
    s.until_line("key 한");
    // One key in two reads, likewise
    s.type_keys("\x1b[1;");
    s.pump_for(Duration::from_millis(200));
    s.type_keys("5B");
    s.until_line("key ctrl-down");
    s.type_keys("\x1b");
    s.until_line("key esc");
    s.type_keys("\x1b[200~x y\rz\x1b[201~");
    s.until_line("paste \"x y\\rz\"");
    s.until("the pasted text", |s| s.term.row(3) == "> a한x y z");
    s.type_keys("\x03");
    s.until_line("key ctrl-c");
    s.type_keys("\r");
    s.finish("exit 0");
    assert!(s.lines.contains(&"query a한x y z".to_owned()), "{:?}", s.lines);
}

fn mouse_in_an_area() {
    let mut s = start("6");
    s.until_drawn();
    assert!(s.term.modes.contains(&1000));
    s.type_keys("\x1b[<0;5;6M\x1b[<32;7;7M\x1b[<0;7;7m");
    s.until_line("mouse Down(Left) 4,2");
    s.until_line("mouse Drag(Left) 6,3");
    s.until_line("mouse Up { button: Left, double: false } 6,3");
    s.type_keys("\x1b[<65;1;1M");
    s.until_line("mouse ScrollDown 0,-3");
    s.type_keys("\r");
    s.finish("exit 0");

    let mut s = start("6,no-mouse");
    s.until_drawn();
    assert!(!s.term.modes.contains(&1000));
    s.type_keys("\r");
    s.finish("exit 0");
}

fn resize() {
    let mut s = start("full");
    s.until_drawn();
    for (w, h) in [(60, 10), (100, 40), (20, 3), (1, 1), (80, 24)] {
        s.resize(w, h);
        s.until_line(&format!("resize {w}x{h}"));
        s.until("the new size", |s| s.term.row(h - 1).starts_with(&"bottom"[..w.min(6)]));
        if w > 10 {
            assert_eq!(s.term.row(1), format!("{w}x{h}"));
        }
    }
    s.type_keys("\r");
    s.finish("exit 0");
    assert!(!s.term.alternate());
}

fn resize_moves_the_area() {
    let mut s = start("50%");
    s.until_drawn();
    assert_eq!(s.term.row(14), "bottom");
    s.resize(50, 10);
    s.until("a smaller area", |s| s.term.text().contains(&"50x5".to_owned()));
    let text = s.term.text();
    assert_eq!(text[text.len() - 5..], [">", "50x5", "item 0", "item 1", "bottom"]);
    let top = text.len() - 5;
    assert_eq!(s.term.text().iter().filter(|r| *r == "bottom").count(), 1, "{text:?}");
    // Clicks count from where the area is now.
    s.type_keys(&format!("\x1b[<0;1;{}M", top + 3));
    s.until_line("mouse Down(Left) 0,2");
    // Until the terminal says where that is, clicks go nowhere.
    s.term.answers = false;
    s.resize(50, 12);
    s.until("a new size", |s| s.term.text().contains(&"50x6".to_owned()));
    s.type_keys("\x1b[<0;1;5Mq");
    s.until_line("key q");
    assert_eq!(s.lines.iter().filter(|l| l.starts_with("mouse")).count(), 1);
    s.term.answers = true;
    s.resize(50, 30);
    s.until("a larger area", |s| s.term.text().contains(&"50x15".to_owned()));
    assert_eq!(s.term.text().len(), top + 15);
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text().len(), top + 1);
}

/// The terminal keeps the cursor on the screen, but there may be too little
/// room below it.
fn resize_makes_room() {
    let before = "x\r\n".repeat(15);
    let mut s = Session::start(80, 24, &before, "8");
    s.until_drawn();
    s.resize(80, 10);
    let area = [">", "80x8", "item 0", "item 1", "item 2", "item 3", "item 4", "bottom"];
    s.until("the area", |s| s.term.text() == [&["x", "x"], &area[..]].concat());
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["x", "x", "$"]);
}

fn zoom() {
    let mut s = start("6");
    s.until_drawn();
    let before = s.term.text();
    s.type_keys("\x1bOR");
    s.until("the alternate screen", |s| s.term.alternate() && s.term.row(23) == "bottom");
    assert_eq!(s.term.row(1), "80x24");
    s.type_keys("\x1b[<0;1;5M");
    s.until_line("mouse Down(Left) 0,4");
    s.type_keys("\x1bOR");
    s.until("the area", |s| !s.term.alternate());
    s.until("the same as before", |s| s.term.text() == before);
    s.type_keys("\x1bOR");
    s.until("the alternate screen", |s| s.term.alternate());
    // Continues on the alternate screen, with the area below the shell's words.
    s.type_keys("\x1a");
    s.until_line("stopped, restored");
    s.until_line("resize 80x24");
    s.until("all of it", |s| s.term.alternate() && s.term.row(23) == "bottom");
    s.type_keys("\x1bOR");
    s.until("the area", |s| !s.term.alternate() && s.term.text().contains(&"bottom".to_owned()));
    assert_eq!(s.term.text()[..6], ["one", "two", "$ app", "[stopped]", ">", "80x6"]);
    s.type_keys("\x1bOR");
    s.until("the alternate screen", |s| s.term.alternate());
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["one", "two", "$ app", "[stopped]", "$"]);

    // Where the cursor was on the alternate screen says nothing about the area.
    let mut s = start("6,cursor-last");
    s.until_drawn();
    s.type_keys("\x1bOR");
    s.until("the cursor", |s| s.term.alternate() && s.term.y == 23);
    s.type_keys("\r");
    s.finish("exit 0");
    assert_eq!(s.term.text(), ["one", "two", "$ app", "$"]);
}

fn another_program_gets_the_terminal() {
    for mode in ["full", "6"] {
        let mut s = start(mode);
        s.until_drawn();
        let before = s.term.text();
        s.type_keys("\x1bOQ");
        s.until("its prompt", |s| s.term.text().iter().any(|r| r.contains("name?")));
        // An area does not see what the program prints; it is on the
        // alternate screen, and a full-screen application's on the main one.
        assert_eq!(s.term.alternate(), mode != "full");
        assert!(!s.term.modes.contains(&1000) && !s.term.modes.contains(&2004) && s.term.modes.contains(&25));
        // ctrl-c is for that program.
        s.type_keys("\x03");
        s.until("its reaction", |s| s.term.text().iter().any(|r| r.contains("caught")));
        // ctrl-z stops both, and the application leaves the screen alone.
        s.type_keys("\x1a");
        s.until_line("stopped, restored");
        s.until("the stop", |s| s.term.text().iter().any(|r| r.contains("[stopped]")));
        // The terminal echoes and edits lines for it.
        s.type_keys("jax\x7fne\r");
        s.until_line("child said jane");
        s.until("the application", |s| s.term.alternate() == (mode == "full") && s.term.modes.contains(&1000));
        s.until("the same as before", |s| s.term.text() == before);
        assert!(s.term.modes.contains(&2004));
        s.type_keys("z");
        s.until_line("key z");
        s.type_keys("\r");
        s.finish("exit 0");
    }
}

fn stop_and_continue() {
    // By the application, and by a signal from elsewhere.
    for how in ["\x1a", "TSTP"] {
        for mode in ["full", "6"] {
            let mut s = start(mode);
            s.until_drawn();
            s.type_keys("a");
            s.until_line("key a");
            match how {
                "TSTP" => s.signal(libc::SIGTSTP),
                key => s.type_keys(key),
            }
            // The shell checks that the terminal is back to normal.
            s.until_line("stopped, restored");
            s.until_line(if mode == "full" { "resize 80x24" } else { "resize 80x6" });
            if mode == "6" {
                let start = ["one", "two", "$ app", "[stopped]", "> a"].map(String::from);
                s.until("the new area", |s| s.term.text().starts_with(&start));
            }
            s.type_keys("b\r");
            s.finish("exit 0");
            assert!(s.lines.contains(&"query ab".to_owned()));
            assert_eq!(s.term.text(), ["one", "two", "$ app", "[stopped]", "$"]);
        }
    }
}

/// Nobody has restored the terminal before SIGSTOP or the like.
fn continue_without_a_stop() {
    for mode in ["full", "6"] {
        let mut s = start(mode);
        s.until_drawn();
        s.signal(libc::SIGCONT);
        s.until_line(if mode == "full" { "resize 80x24" } else { "resize 80x6" });
        s.type_keys("b\r");
        s.finish("exit 0");
        assert!(s.lines.contains(&"query b".to_owned()));
        assert!(!s.term.modes.contains(&2004), "{mode}");
    }
}

/// Shells do that while they start a pipeline and when a part of it ends.
/// There must be no second area, with a rest of the first above it.
fn continued_without_a_reason() {
    for (mode, stopped) in [("6", None), ("late 6", Some("[stopped]"))] {
        let mut s = start(mode);
        s.until_drawn();
        s.signal(libc::SIGCONT);
        s.until_line("resize 80x6");
        s.type_keys("a");
        s.until("the key", |s| s.term.text().contains(&"> a".to_owned()));
        let before = ["one", "two", "$ app"].into_iter().chain(stopped);
        let area = ["> a", "80x6", "item 0", "item 1", "item 2", "bottom"];
        assert_eq!(s.term.text(), before.clone().chain(area).collect::<Vec<_>>());
        s.type_keys("\r");
        s.finish("exit 0");
        assert_eq!(s.term.text(), before.chain(["$"]).collect::<Vec<_>>());
    }
}

fn restored_however_it_ends() {
    for mode in ["full", "6"] {
        for (key, end) in [
            ("\x1bOP", if cfg!(panic = "abort") { "signal 6" } else { "exit 101" }), // panic!()
            ("\x1bOS", "exit 3"),      // process::exit
            ("\x1b[15~", "signal 6"),  // abort
            ("\x1b[19~", "exit 1"),    // main returns an error
            ("\x1b[20~", "signal 11"), // invalid memory access
            ("\x1b[21~", "exit 130"),  // SIGTERM twice without an event loop
        ] {
            let mut s = start(mode);
            s.until_drawn();
            s.type_keys(key);
            s.finish(end);
            let text = s.term.text();
            assert_eq!(text[..3], ["one", "two", "$ app"], "{mode} {end}");
            assert!(!text.iter().any(|row| row.contains("item 0")), "{mode} {end}: {text:?}");
            if key == "\x1bOP" {
                // The message comes after the restoration. Otherwise it would
                // be erased, or its lines would not start on the left.
                assert!(text.contains(&"as requested".to_owned()), "{mode}: {text:?}");
            }
        }
    }
}

fn signals_end_the_event_loop() {
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        let mut s = start("6");
        s.until_drawn();
        s.signal(signal);
        s.finish("exit 130");
        assert_eq!(s.term.text(), ["one", "two", "$ app", "$"]);
    }
}

fn paste_mode_is_left_as_found() {
    let mut s = Session::with(80, 24, BEFORE, "6", |t| _ = t.modes.insert(2004));
    s.until_drawn();
    s.type_keys("\r");
    s.until_line("exit 0, restored");
    s.until("the prompt", |s| s.term.text().last().is_some_and(|r| r == "$"));
    assert!(s.term.modes.contains(&2004));
}

fn terminals_that_know_less() {
    // One that prints part of the query for the paste mode
    for mode in ["6", "full"] {
        let mut s = Session::with(80, 24, "one\r\n$ app ", mode, |t| t.knows_modes = false);
        s.until_drawn();
        assert_eq!(s.term.text().last().unwrap(), "bottom");
        if mode == "6" {
            assert_eq!(s.term.row(1), "$ app"); // without a p
        }
        s.type_keys("\r");
        s.finish("exit 0");
        assert_eq!(s.term.text(), ["one", "$ app $"]);
    }
    // One that answers nothing. Clicks would be useless, so there are none.
    let mut s = Session::with(80, 24, BEFORE, "6", |t| t.answers = false);
    s.until_drawn();
    assert_eq!(s.term.row(3), ">");
    assert!(!s.term.modes.contains(&1000));
    s.type_keys("\r");
    s.finish("exit 0");
}

fn typed_before_the_start() {
    let mut s = Session::with(80, 24, BEFORE, "6,slow-start", |t| t.replies.extend(b"early"));
    s.until("the query", |s| s.term.text().iter().any(|r| r == "> early"));
    s.type_keys("\r");
    s.finish("exit 0");
}

fn standard_streams_stay_free() {
    let mut s = start("6,stdin");
    s.write_stdin("from a pipe\n");
    s.until_drawn();
    s.type_keys("x\r");
    s.until_line("stdin from a pipe");
    s.finish("exit 0");
    assert!(s.lines.contains(&"query x".to_owned()));
}

fn frames_are_small() {
    let mut s = start("full");
    s.until_drawn();
    let bytes = |s: &mut Session, keys: &str, what: fn(&Session) -> bool| {
        let before = s.term.bytes;
        s.type_keys(keys);
        s.until("a change", what);
        s.term.bytes - before
    };
    let typed = bytes(&mut s, "a", |s| s.term.row(0) == "> a");
    assert!(typed <= 50, "{typed}");
    let moved = bytes(&mut s, "\x1b[B", |s| s.term.cell(0, 3).style.bg != fzr_core::Color::Default);
    assert!(moved <= 80 + 80, "{moved}"); // one bar across 80 columns
    // Only the cursor moves.
    let cursor = bytes(&mut s, "\x1b[D", |s| s.term.x == 2);
    assert!(cursor <= 5, "{cursor}");
    s.type_keys("\r");
    s.finish("exit 0");
}

/// The application must not run on when the terminal goes away.
fn hangup() {
    let mut s = start("6");
    s.until_drawn();
    s.hang_up();
    s.until_line("all ended");
}

/// Runs the application in tmux as well, and compares every cell.
fn tmux_shows_the_same() {
    if !tmux::available() {
        return println!("tmux is not installed");
    }
    let keys: &[(&str, &str)] = &[
        ("a", "a"),
        ("한글", "한글"),
        ("e\u{301}", "e\u{301}"),
        ("Down", "\x1b[B"),
        ("Down", "\x1b[B"),
        ("Up", "\x1b[A"),
        ("C-Up", "\x1b[1;5A"),
        ("BSpace", "\x7f"),
        ("F3", "\x1bOR"), // zoom
        ("Down", "\x1b[B"),
        ("F3", "\x1bOR"),
        ("F7", "\x1b[18~"), // fewer items
        ("F6", "\x1b[17~"),
        ("Left", "\x1b[D"),
        ("Enter", "\r"),
    ];
    for app in ["full", "6", "~100%,items=12"] {
        for before in [BEFORE, &format!("{BEFORE}{}", "more\r\n".repeat(18)), "one\r\n$ cd "] {
            let mut s = Session::start(80, 24, before, app);
            s.until_drawn();
            let real = tmux::Tmux::start(80, 24, before, app);
            real.compare(&mut s, &format!("{app}, the first frame"));
            for (name, bytes) in keys {
                s.type_keys(bytes);
                real.type_key(name);
                // Whatever the key does is done when its last report is in.
                s.until_line(if *name == "Enter" { "all ended" } else { "drawn" });
                s.pump_for(Duration::from_millis(20));
                real.compare(&mut s, &format!("{app}, after {name}"));
            }
        }
    }
    // tmux moves lines to fit a new width, so compare what is redrawn.
    let mut s = start("full");
    s.until_drawn();
    let real = tmux::Tmux::start(80, 24, BEFORE, "full");
    for (w, h) in [(50, 12), (100, 30)] {
        s.resize(w, h);
        real.resize(w, h);
        s.until("the new size", |s| s.term.row(1) == format!("{w}x{h}"));
        real.compare(&mut s, &format!("{w}x{h}"));
    }
}
