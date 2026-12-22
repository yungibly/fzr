//! A real terminal to compare the emulator with.
use crate::emulator::Emulator;
use crate::session::{Session, clean_environment};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub struct Tmux {
    /// Each has a server of its own.
    socket: String,
}

pub fn available() -> bool {
    let version = Command::new("tmux").arg("-V").stdout(Stdio::null()).stderr(Stdio::null()).status();
    version.is_ok_and(|s| s.success())
}

fn quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

impl Tmux {
    pub fn start(columns: usize, rows: usize, before: &str, app: &str) -> Tmux {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed);
        let tmux = Tmux { socket: format!("fzr-test-{}-{count}", std::process::id()) };
        let exe = std::env::current_exe().unwrap();
        let command = format!(
            "{} --shell {} {} >/dev/null; sleep 60",
            quote(exe.to_str().unwrap()),
            quote(app),
            quote(before)
        );
        let (columns, rows) = (columns.to_string(), rows.to_string());
        tmux.run(&["-f", "/dev/null", "new-session", "-d", "-x", &columns, "-y", &rows, "sh", "-c", &command]);
        tmux.run(&["set-option", "-g", "status", "off"]);
        tmux
    }

    fn run(&self, args: &[&str]) -> String {
        let mut command = Command::new("tmux");
        command.args(["-u", "-L", &self.socket]).args(args);
        clean_environment(&mut command);
        // Without a UTF-8 locale, tmux may show underscores.
        let output = command.env("LC_ALL", "C.UTF-8").output().unwrap();
        assert!(output.status.success(), "tmux {args:?}: {}", String::from_utf8_lossy(&output.stderr));
        String::from_utf8(output.stdout).unwrap()
    }

    /// `key` is one of tmux's key names or text.
    pub fn type_key(&self, key: &str) {
        self.run(&["send-keys", key]);
    }

    pub fn resize(&self, columns: usize, rows: usize) {
        self.run(&["resize-window", "-x", &columns.to_string(), "-y", &rows.to_string()]);
    }

    /// Fails unless tmux comes to show what the emulator does.
    pub fn compare(&self, s: &Session, context: &str) {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            let difference = self.difference(&s.term);
            match difference {
                None => return,
                Some(d) if Instant::now() > end => panic!("{context}: {d}\nwanted {:#?}", s.term.text()),
                _ => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }

    fn difference(&self, want: &Emulator) -> Option<String> {
        // Escape sequences for the styles are the emulator's own language.
        let screen = self.run(&["capture-pane", "-p", "-e", "-N"]);
        let mut got = Emulator::new(want.columns, want.height());
        got.feed(screen.trim_end_matches('\n').replace('\n', "\r\n").as_bytes());
        for y in 0..want.height() {
            for x in 0..want.columns {
                if got.cell(x, y) != want.cell(x, y) {
                    let (a, b) = (got.cell(x, y), want.cell(x, y));
                    return Some(format!("{a:?} at {x},{y}, not {b:?}\ntmux shows {:#?}", got.text()));
                }
            }
        }
        let format = "#{cursor_x} #{cursor_y} #{cursor_flag} #{alternate_on}";
        let state = self.run(&["display-message", "-p", format]);
        let visible = want.modes.contains(&25) as i32;
        let expected = format!("{} {} {visible} {}", want.x, want.y, want.alternate() as i32);
        (state.trim() != expected).then(|| format!("cursor and screen {:?}, not {expected:?}", state.trim()))
    }
}

impl Drop for Tmux {
    fn drop(&mut self) {
        _ = Command::new("tmux").args(["-L", &self.socket, "kill-server"]).stderr(Stdio::null()).status();
    }
}
