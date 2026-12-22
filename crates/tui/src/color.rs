//! How many colours the terminal has, and the nearest ones to those asked for.
use fzr_core::{Color, Style};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Colors {
    /// Attributes only.
    None,
    Ansi16,
    Ansi256,
    True,
}

impl Colors {
    /// What to write to the terminal. Nothing but attributes if `NO_COLOR` is
    /// set.
    pub fn detect() -> Colors {
        match std::env::var_os("NO_COLOR") {
            Some(v) if !v.is_empty() => Colors::None,
            _ => Colors::of_terminal(),
        }
    }

    /// The most the terminal can be expected to show, whatever `NO_COLOR` says.
    ///
    /// Few terminals announce true colour, and `COLORTERM` does not survive
    /// ssh. So it is ruled out only for those known not to have it, which
    /// leaves the others as fzf treats all of them.
    pub fn of_terminal() -> Colors {
        let var = |name| std::env::var(name).unwrap_or_default();
        of_terminal(&var("TERM"), &var("COLORTERM"), &var("TERM_PROGRAM"), !var("TMUX").is_empty())
    }

    /// Which palette suits a default theme: as in fzf, 256 colours if `TERM`
    /// or its terminfo entry says so and 16 otherwise.
    pub fn palette() -> Colors {
        let term = std::env::var("TERM").unwrap_or_default();
        if term.contains("256") || terminfo_colors(&term).is_some_and(|n| n > 16) {
            Colors::Ansi256
        } else {
            Colors::Ansi16
        }
    }

    pub(crate) fn adapt(self, style: Style) -> Style {
        Style { fg: self.nearest(style.fg), bg: self.nearest(style.bg), attr: style.attr }
    }

    fn nearest(self, color: Color) -> Color {
        match (self, color) {
            (Colors::True, _) | (_, Color::Default) => color,
            (Colors::None, _) => Color::Default,
            (Colors::Ansi256, Color::Rgb(r, g, b)) => Color::Indexed(nearest_256(r, g, b)),
            (Colors::Ansi16, Color::Rgb(r, g, b)) => Color::Indexed(nearest_16([r, g, b])),
            (Colors::Ansi16, Color::Indexed(n @ 16..)) => Color::Indexed(nearest_16(palette_rgb(n))),
            (_, Color::Indexed(_)) => color,
        }
    }
}

fn of_terminal(term: &str, colorterm: &str, program: &str, tmux: bool) -> Colors {
    let first = term.split(['-', '.']).next().unwrap_or("");
    match first {
        "dumb" => Colors::None,
        _ if colorterm == "truecolor" || colorterm == "24bit" => Colors::True,
        "linux" | "ansi" | "cygwin" | "cons25" | "vt100" | "vt102" | "vt220" => Colors::Ansi16,
        // tmux also calls itself screen, but translates what it cannot show.
        "screen" if !tmux => Colors::Ansi256,
        _ if program == "Apple_Terminal" => Colors::Ansi256,
        _ => Colors::True,
    }
}

const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
const ANSI: [[u8; 3]; 16] = [
    [0, 0, 0],
    [205, 0, 0],
    [0, 205, 0],
    [205, 205, 0],
    [0, 0, 238],
    [205, 0, 205],
    [0, 205, 205],
    [229, 229, 229],
    [127, 127, 127],
    [255, 0, 0],
    [0, 255, 0],
    [255, 255, 0],
    [92, 92, 255],
    [255, 0, 255],
    [0, 255, 255],
    [255, 255, 255],
];

fn palette_rgb(n: u8) -> [u8; 3] {
    match n {
        0..=15 => ANSI[n as usize],
        16..=231 => {
            let n = n as usize - 16;
            [LEVELS[n / 36], LEVELS[n / 6 % 6], LEVELS[n % 6]]
        }
        232.. => [8 + 10 * (n - 232); 3],
    }
}

fn distance(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter().zip(b).map(|(&a, b)| (a as i32 - b as i32).pow(2) as u32).sum()
}

fn nearest_256(r: u8, g: u8, b: u8) -> u8 {
    let level = |v: u8| match v {
        0..=47 => 0,
        48..=114 => 1,
        _ => (v - 35) / 40,
    };
    let cube = 16 + 36 * level(r) + 6 * level(g) + level(b);
    let mean = (r as u32 + g as u32 + b as u32) / 3;
    let grey = 232 + (mean.saturating_sub(3) / 10).min(23) as u8;
    let to = |n| distance(palette_rgb(n), [r, g, b]);
    if to(grey) < to(cube) { grey } else { cube }
}

fn nearest_16(rgb: [u8; 3]) -> u8 {
    (0..16).min_by_key(|&n| distance(ANSI[n as usize], rgb)).unwrap_or(7)
}

/// `max_colors` from the compiled terminfo entry, as `tput colors` prints it.
fn terminfo_colors(term: &str) -> Option<u32> {
    let first = *term.as_bytes().first()?;
    if term.contains('/') {
        return None;
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    dirs.extend(std::env::var_os("TERMINFO").map(PathBuf::from));
    dirs.extend(std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".terminfo")));
    if let Some(list) = std::env::var_os("TERMINFO_DIRS") {
        dirs.extend(std::env::split_paths(&list).filter(|d| !d.as_os_str().is_empty()));
    }
    let system = ["/etc/terminfo", "/lib/terminfo", "/usr/share/terminfo", "/usr/lib/terminfo", "/usr/local/share/terminfo"];
    dirs.extend(system.map(PathBuf::from));
    // macOS names the directories by the hexadecimal code of the letter.
    let names = [format!("{}/{term}", first as char), format!("{first:x}/{term}")];
    let entry = dirs.iter().flat_map(|d| names.iter().map(move |n| d.join(n))).find_map(|p| std::fs::read(p).ok())?;
    max_colors(&entry)
}

/// See term(5): a header of six shorts, names, booleans, then numbers.
fn max_colors(entry: &[u8]) -> Option<u32> {
    const MAX_COLORS: usize = 13;
    let short = |at: usize| Some(u16::from_le_bytes(entry.get(at..at + 2)?.try_into().ok()?));
    let size = match short(0)? {
        0o432 => 2,
        0o1036 => 4,
        _ => return None,
    };
    let (names, bools, numbers) = (short(2)? as usize, short(4)? as usize, short(6)? as usize);
    if numbers <= MAX_COLORS {
        return None;
    }
    let start = (12 + names + bools).next_multiple_of(2);
    let at = start + MAX_COLORS * size;
    let value = match size {
        2 => short(at)? as i16 as i32,
        _ => i32::from_le_bytes(entry.get(at..at + 4)?.try_into().ok()?),
    };
    u32::try_from(value).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_palette_entry() {
        for n in 16..=255u8 {
            let [r, g, b] = palette_rgb(n);
            let m = nearest_256(r, g, b);
            assert_eq!(palette_rgb(m), [r, g, b], "{n}");
        }
        // The shortcut agrees with trying every entry.
        for i in 0..20_000u32 {
            let v = i.wrapping_mul(2_654_435_761);
            let rgb = [(v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8];
            let best = (16..=255).map(|n| distance(palette_rgb(n), rgb)).min().unwrap();
            assert_eq!(distance(palette_rgb(nearest_256(rgb[0], rgb[1], rgb[2])), rgb), best, "{rgb:?}");
        }
        assert_eq!(nearest_16([250, 10, 10]), 9);
        assert_eq!(Colors::Ansi16.nearest(Color::Indexed(196)), Color::Indexed(9));
        assert_eq!(Colors::Ansi16.nearest(Color::Indexed(5)), Color::Indexed(5));
        assert_eq!(Colors::Ansi256.nearest(Color::Rgb(255, 0, 0)), Color::Indexed(196));
        assert_eq!(Colors::None.nearest(Color::Rgb(255, 0, 0)), Color::Default);
    }

    #[test]
    fn terminals() {
        assert_eq!(of_terminal("xterm-256color", "", "", false), Colors::True);
        assert_eq!(of_terminal("xterm-256color", "", "Apple_Terminal", false), Colors::Ansi256);
        assert_eq!(of_terminal("xterm-256color", "truecolor", "Apple_Terminal", false), Colors::True);
        assert_eq!(of_terminal("screen-256color", "", "", false), Colors::Ansi256);
        assert_eq!(of_terminal("screen-256color", "", "", true), Colors::True);
        assert_eq!(of_terminal("linux", "", "", false), Colors::Ansi16);
        assert_eq!(of_terminal("dumb", "truecolor", "", false), Colors::None);
    }

    #[test]
    fn terminfo_entry() {
        for (magic, size) in [(0o432u16, 2usize), (0o1036, 4)] {
            let mut entry = Vec::new();
            for short in [magic, 5, 2, 14, 0, 0] {
                entry.extend(short.to_le_bytes());
            }
            entry.extend(b"abcd\0\x01\x01");
            entry.push(0); // numbers start at an even offset
            for i in 0..14i32 {
                entry.extend(&(if i == 13 { 256i32 } else { -1 }).to_le_bytes()[..size]);
            }
            assert_eq!(max_colors(&entry), Some(256));
            entry.truncate(entry.len() - 1);
            assert_eq!(max_colors(&entry), None);
        }
        assert_eq!(max_colors(b"garbage garbage"), None);
    }
}
