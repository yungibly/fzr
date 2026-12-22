//! Bytes and time per frame for a finder with a preview on a pseudo-terminal
//! of 200x60. The time includes filling the frame and writing to the terminal.
//!
//!     cargo run --release -p fzr-tui --example frame_bench [file with items]
use fzr_core::{Attr, Color, Style};
use fzr_tui::{Frame, TermOptions, Terminal, text};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SIZE: (u16, u16) = (200, 60);
const FRAMES: usize = 1000;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--child") {
        return child(args.get(1));
    }
    let (mut master, mut slave) = (-1, -1);
    let size = libc::winsize { ws_col: SIZE.0, ws_row: SIZE.1, ws_xpixel: 0, ws_ypixel: 0 };
    let null = std::ptr::null_mut();
    // SAFETY: the pointers are to live values or null.
    let opened = unsafe { libc::openpty(&mut master, &mut slave, null, null.cast(), &raw const size as *mut _) };
    assert_eq!(opened, 0, "{}", std::io::Error::last_os_error());
    // SAFETY: both were just opened and belong to nobody else.
    let (mut master, slave) = unsafe { (File::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
    let fd = slave.as_raw_fd();
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.arg("--child").args(&args).stdout(Stdio::piped());
    command.env("TERM", "xterm-256color").env("COLORTERM", "truecolor").env_remove("NO_COLOR");
    // SAFETY: only makes system calls between fork and exec.
    unsafe {
        command.pre_exec(move || {
            libc::setsid();
            libc::ioctl(fd, libc::TIOCSCTTY as _, 0);
            Ok(())
        });
    }
    let mut child = command.spawn().unwrap();
    // The child rings the bell after each scenario.
    let terminal = std::thread::spawn(move || {
        let mut bytes = vec![0usize];
        let mut buf = vec![0; 1 << 16];
        while let Ok(n @ 1..) = master.read(&mut buf) {
            for part in buf[..n].split_inclusive(|&b| b == 7) {
                *bytes.last_mut().unwrap() += part.len();
                if part.ends_with(&[7]) {
                    bytes.push(0);
                }
            }
        }
        bytes
    });
    let reports: Vec<String> = BufReader::new(child.stdout.take().unwrap()).lines().map(Result::unwrap).collect();
    assert!(child.wait().unwrap().success());
    drop(slave);
    let bytes = terminal.join().unwrap();
    println!("{:<34}{:>12}{:>12}{:>12}", "", "median us", "p99 us", "bytes");
    // The first count is for starting up.
    for (report, bytes) in reports.iter().zip(&bytes[1..]) {
        println!("{report}{:>12}", bytes / FRAMES);
    }
}

struct App {
    items: Vec<String>,
    query: String,
    top: usize,
    selected: usize,
    preview: usize,
    count: usize,
}

impl App {
    fn draw(&self, f: &mut Frame) {
        let (w, h) = f.size();
        let half = w / 2;
        let plain = Style::default();
        let dim = Style { fg: Color::Indexed(59), ..plain };
        let hit = Style { fg: Color::Indexed(108), ..plain };
        let x = f.put(0, 0, half, "> ", Style { fg: Color::Indexed(110), ..plain });
        let x = f.put(x, 0, half, &self.query, plain);
        f.put(0, 1, half, &format!("  {}/{}", self.count, self.items.len()), Style { fg: Color::Indexed(144), ..plain });
        for y in 2..h {
            let i = (self.top + y as usize - 2) % self.items.len();
            let item = &self.items[i];
            let on = i == self.selected;
            let bar = |s: Style| if on { Style { bg: Color::Indexed(236), attr: Attr::BOLD, ..s } } else { s };
            f.fill(0, y, half - 1, 1, bar(plain));
            let mut x = f.put(0, y, half, if on { "> " } else { "  " }, bar(Style { fg: Color::Indexed(161), ..plain }));
            // The query matches wherever its first letter is.
            for (n, part) in item.split_inclusive(|c| self.query.starts_with(c)).enumerate() {
                x = f.put(x, y, half - 1, part, bar(if n % 2 == 1 { hit } else { plain }));
            }
        }
        for y in 0..h {
            f.put(half, y, w, "│", dim);
            let line = &self.items[(self.preview + y as usize) % self.items.len()];
            for (n, word) in line.split_inclusive('/').enumerate() {
                let start: u16 = line.split_inclusive('/').take(n).map(|w| text::width(w) as u16).sum();
                let color = Color::Rgb(40 * (n % 5) as u8 + 60, 180, 120);
                f.put(half + 2 + start, y, w, word, Style { fg: color, ..plain });
            }
        }
        f.cursor(Some((x, 0)));
    }
}

fn made_up_items() -> Vec<String> {
    let words = ["src", "tests", "kernel", "parser", "drivers", "net", "include", "한국어", "docs", "índice", "lib"];
    let mut n = 1u32;
    let mut next = |below: usize| {
        n = n.wrapping_mul(1664525).wrapping_add(1013904223);
        (n >> 8) as usize % below
    };
    (0..5000)
        .map(|i| {
            let mut path = String::new();
            for _ in 0..2 + next(5) {
                path += words[next(words.len())];
                path.push('/');
            }
            path + &format!("file_{i}.rs")
        })
        .collect()
}

fn child(file: Option<&String>) {
    let items = match file {
        Some(file) => BufReader::new(File::open(file).unwrap()).lines().take(5000).map(Result::unwrap).collect(),
        None => made_up_items(),
    };
    let mut app = App { items, query: "s".into(), top: 0, selected: 3, preview: 0, count: 5000 };
    let mut term = Terminal::open(TermOptions::default()).unwrap();
    term.draw(|f| app.draw(f)).unwrap();
    let mut reports = Vec::new();
    let mut run = |name: &str, step: &mut dyn FnMut(&mut App, &mut Terminal, usize)| {
        step(&mut app, &mut term, 0);
        term.draw(|f| app.draw(f)).unwrap();
        term.bell().unwrap();
        let mut times: Vec<Duration> = (1..=FRAMES)
            .map(|i| {
                step(&mut app, &mut term, i);
                let start = Instant::now();
                term.draw(|f| app.draw(f)).unwrap();
                start.elapsed()
            })
            .collect();
        times.sort();
        let us = |i: usize| times[i].as_nanos() as f64 / 1000.0;
        reports.push(format!("{name:<34}{:>12.1}{:>12.1}", us(FRAMES / 2), us(FRAMES * 99 / 100)));
    };
    run("nothing changes", &mut |_, _, _| {});
    run("a character of the query", &mut |app, _, i| {
        app.query.truncate(1 + i % 20);
        app.query.push('x');
    });
    run("the count", &mut |app, _, i| app.count = 1000 + i);
    run("the selection moves", &mut |app, _, i| app.selected = app.top + i % 50);
    run("the list scrolls by a line", &mut |app, _, i| app.top = i);
    run("another list and count", &mut |app, _, i| {
        app.top = i * 61;
        app.count = 5000 - i;
    });
    run("the preview scrolls by a line", &mut |app, _, i| app.preview = i);
    run("everything changes", &mut |app, _, i| {
        app.top = i * 61;
        app.preview = i * 67;
    });
    run("redraw from nothing", &mut |_, term, _| term.redraw());
    term.bell().unwrap();
    drop(term);
    println!("{}", reports.join("\n"));
}
