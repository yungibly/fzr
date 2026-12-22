//! The previewer as an app uses it, on real files.
use fzr_core::{Attr, Color, Style};
use fzr_preview::{Class, Doc, Kind, PreviewOptions, Previewer, Request, Theme};
use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(20);

struct Rig {
    previewer: Previewer,
    notes: Receiver<()>,
    dir: PathBuf,
}

impl Rig {
    fn new(name: &str) -> Self {
        Rig::with(name, PreviewOptions::default())
    }

    fn with(name: &str, opts: PreviewOptions) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("previewer-{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (tx, notes) = channel();
        let notify = move || {
            let _ = tx.send(());
        };
        Rig { previewer: Previewer::new(opts, Box::new(notify)), notes, dir }
    }

    fn file(&self, name: &str, contents: impl AsRef<[u8]>) -> Request {
        let path = self.dir.join(name);
        fs::write(&path, contents).unwrap();
        // Past the time in which a file counts as still being written.
        std::thread::sleep(Duration::from_millis(60));
        Request { path, line: None }
    }

    /// Waits, as an event loop would, until `done` holds for the document.
    fn until(&self, r: &Request, done: impl Fn(&Doc) -> bool) -> Arc<Doc> {
        let start = Instant::now();
        loop {
            if let Some(doc) = self.previewer.get(r).filter(|doc| done(doc)) {
                return doc;
            }
            let left = PATIENCE.checked_sub(start.elapsed()).expect("no such document in time");
            self.notes.recv_timeout(left).expect("no notification although the document is not there yet");
        }
    }

    fn show(&self, r: &Request) -> Arc<Doc> {
        self.previewer.want(r, &[]);
        self.until(r, |_| true)
    }

    fn is_quiet(&self) -> bool {
        self.notes.recv_timeout(Duration::from_millis(150)).is_err()
    }
}

fn texts(doc: &Doc) -> Vec<&str> {
    doc.lines.iter().map(|l| l.text.as_str()).collect()
}

/// Colours of the characters of a line, by position.
fn style_at(doc: &Doc, line: usize, at: usize) -> Style {
    let line = &doc.lines[line];
    let hit = line.spans.iter().find(|s| (s.start as usize..s.end as usize).contains(&at));
    hit.map_or(Style::default(), |s| s.style)
}

#[test]
fn large_files_come_in_windows() {
    let rig = Rig::new("windows");
    let text: String = (0..100_000).map(|n| format!("line {n}\n")).collect();
    let r = rig.file("large.txt", text);
    let doc = rig.show(&r);
    assert_eq!((doc.first, doc.truncated, doc.kind), (0, true, Kind::Text));
    assert!(doc.lines.len() >= 64 && doc.lines.len() < 10_000);
    assert_eq!(rig.until(&r, |d| d.total().is_some()).total(), Some(100_000));

    let at = |lines: std::ops::Range<usize>| {
        rig.previewer.scroll(&r, lines.clone());
        let doc = rig.until(&r, |d| d.line(lines.start).is_some() && d.line(lines.end - 1).is_some());
        for n in lines {
            assert_eq!(doc.line(n).unwrap().text, format!("line {n}"));
        }
        assert!(doc.line(doc.end()).is_none());
    };
    at(50_000..50_050);
    at(99_950..100_000);
    at(0..50);
    // Step by step, as with the arrow keys.
    for n in 0..1000 {
        rig.previewer.scroll(&r, n..n + 50);
        at(n..n + 50);
    }

    rig.previewer.scroll(&r, usize::MAX - 50..usize::MAX);
    let doc = rig.until(&r, |d| !d.truncated);
    assert_eq!((doc.end(), doc.lines.last().unwrap().text.as_str()), (100_000, "line 99999"));
    assert!(doc.lines.len() >= 50);
}

#[test]
fn colours_do_not_depend_on_the_way_there() {
    let rig = Rig::new("state");
    let mut text = String::new();
    for n in 0..60_000 {
        text += match n {
            500 => "/* a comment begins\n",
            50_000 => "and ends */\n",
            _ => "let x = 1;\n",
        };
    }
    let r = rig.file("a.rs", text);
    let comment = Theme::default().style(Class::Comment);
    let keyword = Theme::default().style(Class::Keyword);
    rig.show(&r);
    for (line, style) in [(30_000, comment), (55_000, keyword), (49_999, comment), (100, keyword), (50_001, keyword)] {
        rig.previewer.scroll(&r, line..line + 1);
        let doc = rig.until(&r, |d| d.line(line).is_some());
        assert_eq!(style_at(&doc, line - doc.first, 0), style, "line {line} after scrolling");
        // And straight away, without a history.
        let r = Request { line: Some(line + 1), ..r.clone() };
        let fresh = Rig::with("state-fresh", PreviewOptions { theme: unmarked(), ..PreviewOptions::default() });
        let doc = fresh.show(&r);
        assert_eq!(style_at(&doc, doc.focus.unwrap(), 0), style, "line {line} at once");
    }
}

fn unmarked() -> Theme {
    let mut theme = Theme::default();
    theme.focus = Style::default();
    theme
}

#[test]
fn a_line_is_brought_into_focus() {
    let rig = Rig::new("focus");
    let text: String = (1..=20_000).map(|n| format!("fn f{n}() {{}}\n")).collect();
    let path = rig.file("a.rs", text).path;
    let at = |line| Request { path: path.clone(), line: Some(line) };
    for line in [1, 2, 300, 12_345, 20_000] {
        let doc = rig.show(&at(line));
        let focus = doc.focus.expect("the line is in the window");
        assert_eq!(doc.lines[focus].text, format!("fn f{line}() {{}}"));
        assert_eq!(doc.first + focus + 1, line);
        let ends = [style_at(&doc, focus, 0), style_at(&doc, focus, doc.lines[focus].text.len() - 1)];
        assert!(ends.iter().all(|s| s.attr.has(Attr::UNDERLINE)), "the whole line is marked");
        assert!(doc.lines.iter().enumerate().all(|(i, l)| i == focus
            || l.spans.iter().all(|s| !s.style.attr.has(Attr::UNDERLINE))));
        // There is something to see around it.
        assert!(line == 1 || focus > 0);
    }
    // The same file at different lines is cached side by side.
    assert_eq!(rig.previewer.get(&at(300)).unwrap().focus, Some(299 - rig.previewer.get(&at(300)).unwrap().first));
    // Too far: the end of the file, with nothing marked.
    let doc = rig.show(&at(1_000_000));
    assert_eq!((doc.focus, doc.end(), doc.truncated), (None, 20_000, false));
    assert_eq!(rig.show(&at(0)).focus, None);
}

#[test]
fn nothing_that_is_no_file_can_block() {
    let rig = Rig::new("special");
    let path = |name: &str| rig.dir.join(name);
    let fifo = path("fifo");
    assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    // Sockets need a short path, which the target directory may not have.
    let socket = std::env::temp_dir().join(format!("fzr-{}", std::process::id()));
    let _ = fs::remove_file(&socket);
    let _listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
    symlink("nowhere", path("broken")).unwrap();
    symlink("loop", path("loop")).unwrap();
    symlink("fifo", path("to-fifo")).unwrap();
    rig.file("empty.rs", "");
    fs::create_dir(path("dir")).unwrap();
    let cases = [
        (fifo.clone(), Kind::Special, "named pipe"),
        (path("to-fifo"), Kind::Special, "named pipe"),
        (socket.clone(), Kind::Special, "socket"),
        ("/dev/zero".into(), Kind::Special, "character device"),
        ("/dev/tty".into(), Kind::Special, "character device"),
        (path("broken"), Kind::Error, "broken link to nowhere"),
        (path("loop"), Kind::Error, ""),
        (path("missing"), Kind::Error, "no such file"),
        (path("empty.rs/x"), Kind::Error, ""),
        ("".into(), Kind::Error, "no such file"),
        (path("empty.rs"), Kind::Empty, "empty file"),
        (path("dir"), Kind::Directory, "empty directory"),
    ];
    for (path, kind, text) in cases {
        let start = Instant::now();
        let doc = rig.show(&Request { path: path.clone(), line: Some(3) });
        assert!(start.elapsed() < Duration::from_secs(5));
        assert_eq!(doc.kind, kind, "{path:?}");
        assert_eq!((doc.lines.len(), doc.focus, doc.truncated), (1, None, false), "{path:?}");
        assert!(doc.lines[0].text.starts_with(text), "{path:?}: {:?}", doc.lines[0].text);
    }
    let _ = fs::remove_file(&socket);
}

#[test]
fn unreadable_files_say_so() {
    use std::os::unix::fs::PermissionsExt;
    if rustix::process::geteuid().is_root() {
        return; // Root may read everything.
    }
    let rig = Rig::new("unreadable");
    let r = rig.file("secret", "x");
    fs::set_permissions(&r.path, fs::Permissions::from_mode(0o000)).unwrap();
    let doc = rig.show(&r);
    assert_eq!((doc.kind, texts(&doc)), (Kind::Error, vec!["permission denied"]));
}

#[cfg(target_os = "linux")]
#[test]
fn files_without_a_size_are_read() {
    let rig = Rig::new("proc");
    let doc = rig.show(&Request { path: "/proc/self/status".into(), line: None });
    assert!(doc.kind == Kind::Text && doc.lines[0].text.starts_with("Name:"));
}

#[test]
fn directories_are_listed() {
    let rig = Rig::new("directory");
    let dir = rig.dir.join("dir");
    fs::create_dir_all(dir.join("Sub")).unwrap();
    fs::write(dir.join("b\x1b[31m\n.txt"), vec![b'x'; 2048]).unwrap();
    fs::write(dir.join("a"), "").unwrap();
    symlink("a", dir.join("link")).unwrap();
    let doc = rig.show(&Request { path: dir, line: None });
    assert_eq!(doc.kind, Kind::Directory);
    let expected =
        ["1 directory, 3 files", "          Sub/", "     0 B  a", "  2.0 KB  b^[[31m^J.txt", "          link -> a"];
    assert_eq!(texts(&doc), expected);
}

#[test]
fn binary_files_are_described() {
    let rig = Rig::new("binary");
    let mut bytes = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x01\0\0\0\0\x80".to_vec();
    bytes.resize(100_000, 7);
    let doc = rig.show(&rig.file("a.rs", bytes));
    assert_eq!(doc.kind, Kind::Binary);
    assert_eq!(doc.lines[0].text, "PNG image, 256 x 128, 98 KB");
    assert_eq!(doc.lines[2].text, "00000000  89 50 4e 47 0d 0a 1a 0a  00 00 00 0d 49 48 44 52  .PNG........IHDR");
    assert!(doc.lines.len() < 100);
}

#[test]
fn encodings_and_line_ends() {
    let rig = Rig::new("encodings");
    let doc = rig.show(&rig.file("crlf.txt", "a\r\n\r\nb\rc\r\n"));
    assert_eq!(texts(&doc), ["a", "", "b^Mc"]);
    let doc = rig.show(&rig.file("bom.json", "\u{feff}{\"a\": 1}\n"));
    assert_eq!(texts(&doc), ["{\"a\": 1}"]);
    assert_eq!(doc.language(), Some("JSON"));
    let utf16: Vec<u8> = "\u{feff}h\u{e9}\u{1F600}\r\nfn\n".encode_utf16().flat_map(u16::to_le_bytes).collect();
    let doc = rig.show(&rig.file("utf16.rs", utf16));
    assert_eq!((texts(&doc), doc.kind), (vec!["h\u{e9}\u{1F600}", "fn"], Kind::Text));
    let doc = rig.show(&rig.file("latin1.txt", b"caf\xe9\nx"));
    assert_eq!(texts(&doc), ["caf\u{fffd}", "x"]);
}

#[test]
fn files_cannot_talk_to_the_terminal() {
    let rig = Rig::new("escapes");
    let evil = b"\x1b[31mred\x1b[0m \x1b]0;title\x07 \x1b[2J\x1bc \xc2\x9b2J \x07 \xe2\x80\xae end\n";
    for name in ["a.rs", "a.md", "a.json", "a.html", "a.sh", "log", "a.txt"] {
        let doc = rig.show(&rig.file(name, evil));
        for line in &doc.lines {
            let bad = |c: char| c.is_control() || ('\u{202a}'..='\u{202e}').contains(&c);
            assert!(!line.text.contains(bad), "{name}: {:?}", line.text);
        }
    }
    // Text without a language keeps its colours, across lines too.
    let doc = rig.show(&rig.file("build.log", "\x1b[1;31mred\nstill\x1b[0m not\n\tx\n"));
    assert_eq!(texts(&doc), ["red", "still not", "    x"]);
    let red = Style { fg: Color::Indexed(1), attr: Attr::BOLD, ..Style::default() };
    assert_eq!([style_at(&doc, 0, 0), style_at(&doc, 1, 4)], [red; 2]);
    assert_eq!(style_at(&doc, 1, 5), Style::default());
}

#[test]
fn long_lines_are_cut() {
    let rig = Rig::with("long", PreviewOptions { max_line: 1000, ..PreviewOptions::default() });
    let mut text = "{\"a\": \"\u{e9}".to_string();
    text += &"\u{4f60}".repeat(1_000_000);
    text += "\"}\nnext\n";
    text += &"y".repeat(1000);
    text += "\n";
    text += &"z".repeat(1001);
    let doc = rig.show(&rig.file("a.json", &text));
    assert_eq!(doc.lines.len(), 4);
    let first = &doc.lines[0];
    assert!(first.text.len() < 1020 && first.text.ends_with("\u{4f60} \u{2026} 2.9 MB more"), "{:?}", first.text);
    assert!(first.spans.iter().all(|s| s.end as usize <= first.text.len()));
    assert_eq!(doc.lines[1].text, "next");
    assert_eq!(doc.lines[2].text.len(), 1000);
    assert!(doc.lines[3].text.ends_with("z \u{2026} 1 B more"));
}

/// Lines are cut at the same place whether or not their end is already in
/// memory, and what is cut off does not colour the lines after it.
#[test]
fn a_long_line_does_not_disturb_the_next() {
    let rig = Rig::new("long-between");
    for len in [15_000, 30_000, 60_000, 2_000_000] {
        // The string closes after what is read of the line.
        let text = format!("let a = \"{}\"; /* b */\nlet c = 1;\n/* d\n{}\nstill */ let e;\n", "x".repeat(len), "y".repeat(len));
        let doc = rig.show(&rig.file(&format!("{len}.rs"), text));
        let theme = Theme::default();
        assert_eq!(doc.lines.len(), 5, "{len}");
        assert!(doc.lines[0].text.ends_with(" more"));
        for (line, class) in [(1, Class::Keyword), (2, Class::Comment), (3, Class::Comment), (4, Class::Comment)] {
            assert_eq!(style_at(&doc, line, 0), theme.style(class), "{len}, line {line}");
        }
    }
}

#[test]
fn windows_reach_lines_beyond_many_long_ones() {
    let rig = Rig::new("many-long");
    let rest = "x".repeat(1 << 20);
    let text: String = (0..40).map(|n| format!("{n} {rest}\n")).collect();
    let r = rig.file("a.txt", text);
    let doc = rig.show(&r);
    assert!(doc.truncated && doc.lines[0].text.starts_with("0 x"));
    rig.previewer.scroll(&r, 35..37);
    let doc = rig.until(&r, |d| d.line(35).is_some());
    assert!(doc.line(35).unwrap().text.starts_with("35 x"));
    let doc = rig.show(&Request { line: Some(39), ..r });
    assert!(doc.lines[doc.focus.unwrap()].text.starts_with("38 x"));

    // One line that is too long to look for its end.
    let r = rig.file("one.txt", "y".repeat(20 << 20));
    assert!(rig.show(&r).lines[0].text.ends_with("y \u{2026} 20 MB more"));
    rig.previewer.scroll(&r, usize::MAX - 50..usize::MAX);
    let doc = rig.until(&r, |d| !d.truncated);
    assert_eq!((doc.total(), doc.lines.len()), (Some(1), 1));
}

#[test]
fn changes_are_noticed_and_only_changes() {
    let rig = Rig::new("changes");
    let r = rig.file("a.txt", "one\n");
    let old = rig.show(&r);
    assert!(rig.is_quiet() || rig.is_quiet());
    rig.previewer.want(&r, &[]);
    assert!(rig.is_quiet(), "nothing has changed");
    assert!(Arc::ptr_eq(&old, &rig.previewer.get(&r).unwrap()));

    // Same size: only the time tells.
    rig.file("a.txt", "two\n");
    rig.previewer.want(&r, &[]);
    assert!(rig.previewer.get(&r).is_some(), "the old document stays until the new one is there");
    rig.until(&r, |d| texts(d) == ["two"]);

    fs::remove_file(&r.path).unwrap();
    rig.previewer.want(&r, &[]);
    rig.until(&r, |d| d.kind == Kind::Error);
    rig.file("a.txt", "three\n");
    rig.previewer.want(&r, &[]);
    rig.until(&r, |d| texts(d) == ["three"]);
}

#[test]
fn a_change_below_the_first_window_reaches_the_view() {
    let rig = Rig::new("changes-below");
    let text = |last: &str| (0..5000).map(|n| format!("{n}\n")).collect::<String>() + last;
    let r = rig.file("a.txt", text("old"));
    rig.show(&r);
    let end = usize::MAX - 10..usize::MAX;
    rig.previewer.scroll(&r, end);
    rig.until(&r, |d| d.lines.last().unwrap().text == "old");
    rig.file("a.txt", text("new"));
    rig.previewer.want(&r, &[]);
    rig.until(&r, |d| d.lines.last().unwrap().text == "new");
}

#[test]
fn a_file_that_keeps_growing_can_be_followed() {
    let rig = Rig::new("growing");
    let r = rig.file("a.log", (0..3000).map(|n| format!("{n}\n")).collect::<String>());
    rig.show(&r);
    let path = r.path.clone();
    let writer = std::thread::spawn(move || {
        let mut file = fs::OpenOptions::new().append(true).open(path).unwrap();
        for n in 3000..13_000 {
            writeln!(file, "{n}").unwrap();
        }
    });
    let mut turn = 0;
    while !writer.is_finished() {
        turn += 1;
        rig.previewer.scroll(&r, usize::MAX - 10 - turn % 2..usize::MAX);
        rig.previewer.want(&r, &[]);
        rig.until(&r, |d| !d.truncated);
    }
    writer.join().unwrap();
    std::thread::sleep(Duration::from_millis(60));
    rig.previewer.want(&r, &[]);
    rig.until(&r, |d| d.lines.last().unwrap().text == "12999");
}

#[test]
fn neighbours_are_ready_before_they_are_wanted() {
    let rig = Rig::new("neighbours");
    let files: Vec<Request> = (0..20).map(|n| rig.file(&format!("{n}.txt"), format!("{n}"))).collect();
    rig.previewer.want(&files[0], &files);
    rig.until(&files[0], |_| true);
    let start = Instant::now();
    while files.iter().any(|f| rig.previewer.get(f).is_none()) {
        assert!(start.elapsed() < PATIENCE);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(rig.is_quiet(), "neighbours make no noise");
    rig.previewer.want(&files[7], &[]);
    assert_eq!(texts(&rig.previewer.get(&files[7]).unwrap()), ["7"]);
    assert!(rig.is_quiet(), "it was there already");
}

#[test]
fn a_fast_cursor_ends_up_in_the_right_place() {
    let rig = Rig::new("fast");
    let text: String = (0..20_000).map(|n| format!("let line_{n} = \"{n}\";\n")).collect();
    let files: Vec<Request> = (0..30)
        .map(|n| {
            let path = rig.dir.join(format!("{n}.rs"));
            fs::write(&path, format!("// {n}\n{text}")).unwrap();
            Request { path, line: (n % 3 == 0).then_some(15_000) }
        })
        .collect();
    for turn in 1..3001usize {
        let n = turn * 7 % files.len();
        let around = [n.wrapping_sub(1), n + 1, n + 2];
        let around: Vec<Request> = around.iter().filter_map(|&i| files.get(i).cloned()).collect();
        rig.previewer.want(&files[n], &around);
        rig.previewer.scroll(&files[n], turn..turn + 50);
        if turn % 100 == 0 {
            let doc = rig.until(&files[n], |d| d.line(turn).is_some() && d.line(turn + 49).is_some());
            assert_eq!(doc.line(turn).unwrap().text, format!("let line_{} = \"{0}\";", turn - 1));
        }
        if turn % 50 == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[test]
fn dropping_does_not_wait() {
    let rig = Rig::new("drop");
    let r = rig.file("large.txt", "x\n".repeat(20_000_000));
    rig.previewer.want(&r, &[]);
    rig.previewer.scroll(&r, usize::MAX - 50..usize::MAX);
    let start = Instant::now();
    drop(rig.previewer);
    assert!(start.elapsed() < Duration::from_millis(100));
}
