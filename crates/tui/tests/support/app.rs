//! The application under test: a prompt, some items, and keys that end it in
//! various ways. It reports events on stdout.
use fzr_core::{Attr, Color, Style};
use fzr_tui::{Code, Event, Height, Key, LineEditor, Mods, TermOptions, Terminal};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

/// `args`: one word such as `50%,min=5,no-clear`.
pub fn run(args: &[String]) {
    let mut opts = TermOptions::default();
    let (mut items, mut read_stdin, mut cursor_last) = (1000, false, false);
    for option in args[0].split(',') {
        let height = option.trim_start_matches('~');
        if let Some(n) = option.strip_prefix("items=") {
            items = n.parse().unwrap();
        } else if let Some(n) = option.strip_prefix("min=") {
            opts.min_height = n.parse().unwrap();
        } else if option == "no-clear" {
            opts.clear_on_exit = false;
        } else if option == "no-mouse" {
            opts.mouse = false;
        } else if option == "cursor-last" {
            cursor_last = true;
        } else if option == "stdin" {
            read_stdin = true;
        } else if option == "slow-start" {
            std::thread::sleep(Duration::from_millis(100));
        } else {
            opts.adaptive = height != option;
            opts.height = match height {
                "full" => Height::Full,
                h if h.ends_with('%') => Height::Percent(h[..h.len() - 1].parse().unwrap()),
                h if h.starts_with('-') => Height::AllBut(h[1..].parse().unwrap()),
                h => Height::Lines(h.parse().unwrap()),
            };
        }
    }
    let query = match main_loop(opts, &mut items, cursor_last) {
        Ok(query) => query,
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => std::process::exit(130),
        Err(e) => {
            // Nobody may be reading this any more.
            _ = writeln!(std::io::stdout(), "error {e}");
            std::process::exit(1);
        }
    };
    println!("query {query}");
    if read_stdin {
        let mut text = String::new();
        std::io::stdin().read_line(&mut text).unwrap();
        println!("stdin {}", text.trim_end());
    }
}

fn main_loop(opts: TermOptions, items: &mut usize, cursor_last: bool) -> std::io::Result<String> {
    let mut term = Terminal::open(opts)?;
    let mut line = LineEditor::new("", false);
    let mut selected = 0;
    let mut zoomed = false;
    let mut events = Vec::new();
    loop {
        term.set_content_height(*items as u16 + 3);
        term.draw(|f| {
            let (w, h) = f.size();
            let plain = Style::default();
            let blue = Style { fg: Color::Indexed(110), ..plain };
            let current = Style { bg: Color::Indexed(236), attr: Attr::BOLD, ..plain };
            let x = f.put(0, 0, w, "> ", blue);
            let view = line.view(w.saturating_sub(x) as usize);
            let end = f.put(x, 0, w, view.before, plain);
            f.put(end, 0, w, view.after, plain);
            f.put(0, 1, w, &format!("{w}x{h}"), blue);
            for i in 0..*items.min(&mut (h.saturating_sub(3) as usize)) {
                let y = i as u16 + 2;
                let style = if i == selected { current } else { plain };
                f.fill(0, y, w, 1, Style { bg: style.bg, ..plain });
                f.put(0, y, w, &format!("item {i}"), style);
            }
            if h > 2 || h == 1 {
                f.put(0, h - 1, w, "bottom", plain);
            }
            let row = if cursor_last { h - 1 } else { 0 };
            f.cursor(Some((x + view.cursor as u16, row)));
        })?;
        println!("drawn");
        events.clear();
        term.events(None, &mut events)?;
        for event in &events {
            let key = match event {
                Event::Key(key) => key,
                Event::Paste(text) => {
                    println!("paste {text:?}");
                    line.paste(text);
                    continue;
                }
                Event::Mouse(m) => {
                    println!("mouse {:?} {},{}", m.kind, m.x, m.y);
                    continue;
                }
                Event::Resize => {
                    let (w, h) = term.size();
                    println!("resize {w}x{h}");
                    continue;
                }
                Event::Wake => {
                    println!("wake");
                    continue;
                }
            };
            println!("key {key}");
            match key.code {
                Code::Enter => return Ok(line.as_str().to_owned()),
                Code::Char('z') if key.mods == Mods::CTRL => term.stop()?,
                Code::Down => selected += 1,
                Code::Up => selected = selected.saturating_sub(1),
                Code::Left => line.backward_char(),
                Code::F(1) => panic!("as requested"),
                Code::F(2) => {
                    term.suspend()?;
                    let script = "trap 'echo caught' INT; printf 'name? '; read x || read x; echo \"$x\" >&3";
                    let mut child = Command::new("sh")
                        .args(["-c", &format!("exec 3>&1 >/dev/tty; {script}")])
                        .stdin(fzr_tui::open_tty(false)?)
                        .stdout(Stdio::piped())
                        .spawn()?;
                    let mut said = String::new();
                    child.stdout.take().unwrap().read_to_string(&mut said)?;
                    child.wait()?;
                    term.resume()?;
                    println!("child said {}", said.trim_end());
                }
                Code::F(3) => {
                    zoomed = !zoomed;
                    term.zoom(zoomed)?;
                }
                Code::F(4) => std::process::exit(3),
                Code::F(5) => std::process::abort(),
                Code::F(6) => *items += 1,
                Code::F(7) => *items -= 1,
                Code::F(8) => return Err(std::io::Error::other("as requested")),
                // SAFETY: none, this is meant to crash.
                Code::F(9) => unsafe { std::ptr::null_mut::<u8>().write_volatile(1) },
                Code::F(10) => loop {
                    // SAFETY: no pointers involved.
                    unsafe { libc::raise(libc::SIGTERM) };
                },
                Code::Char(_) => {
                    if let Some(c) = Key::typed(*key) {
                        line.insert_char(c);
                    }
                }
                _ => {}
            }
        }
    }
}
