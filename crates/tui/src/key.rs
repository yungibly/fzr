//! Keys and their names in fzf's `--bind` notation. Ported from fzf's
//! tui.go and options.go.
use std::fmt;

/// Bit set of modifier keys.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Mods(pub u8);

impl Mods {
    pub const NONE: Mods = Mods(0);
    pub const SHIFT: Mods = Mods(1);
    pub const ALT: Mods = Mods(2);
    pub const CTRL: Mods = Mods(4);
    pub const CTRL_ALT: Mods = Mods(6);
    pub const fn has(self, other: Mods) -> bool {
        self.0 & other.0 == other.0
    }
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}
impl std::ops::BitOr for Mods {
    type Output = Mods;
    fn bitor(self, o: Mods) -> Mods {
        Mods(self.0 | o.0)
    }
}

/// Prints as the prefix of a key name: `ctrl-alt-shift-`.
impl fmt::Display for Mods {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (bit, name) in [(Mods::CTRL, "ctrl-"), (Mods::ALT, "alt-"), (Mods::SHIFT, "shift-")] {
            if self.has(bit) {
                f.write_str(name)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Code {
    Char(char),
    Enter,
    Tab,
    Esc,
    Backspace,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    Insert,
    Delete,
    PageUp,
    PageDown,
    /// F1 to F12.
    F(u8),
}

/// A key press.
///
/// Terminals send the same byte for some pairs of keys, and only one of them
/// is ever reported: Tab for ctrl-i, Enter for ctrl-m, ctrl-backspace for
/// ctrl-h, and ctrl-alt-m for alt-enter. [`Key::parse`] maps both names to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub mods: Mods,
    pub code: Code,
}

/// Keys whose modifiers terminals report. Insert is the exception: fzf knows
/// it only without modifiers.
const EDITING: [(Code, &str); 10] = [
    (Code::Up, "up"),
    (Code::Down, "down"),
    (Code::Left, "left"),
    (Code::Right, "right"),
    (Code::Home, "home"),
    (Code::End, "end"),
    (Code::Delete, "delete"),
    (Code::PageUp, "page-up"),
    (Code::PageDown, "page-down"),
    (Code::Insert, "insert"),
];

impl Key {
    pub const fn new(mods: Mods, code: Code) -> Key {
        Key { mods, code }
    }
    pub const fn plain(code: Code) -> Key {
        Key::new(Mods::NONE, code)
    }
    pub const fn char(c: char) -> Key {
        Key::plain(Code::Char(c))
    }
    pub const fn alt(c: char) -> Key {
        Key::new(Mods::ALT, Code::Char(c))
    }
    /// The key for ctrl and a letter, which may be one with its own name.
    pub const fn ctrl(c: char) -> Key {
        match c {
            'h' => Key::new(Mods::CTRL, Code::Backspace),
            'i' => Key::plain(Code::Tab),
            'm' => Key::plain(Code::Enter),
            _ => Key::new(Mods::CTRL, Code::Char(c)),
        }
    }
    pub const fn ctrl_alt(c: char) -> Key {
        match c {
            'h' => Key::new(Mods::CTRL_ALT, Code::Backspace),
            _ => Key::new(Mods::CTRL_ALT, Code::Char(c)),
        }
    }

    /// The character this key types, if it types one.
    pub fn typed(self) -> Option<char> {
        match self {
            Key { mods: Mods::NONE, code: Code::Char(c) } if !c.is_control() => Some(c),
            _ => None,
        }
    }

    /// Parses exactly the names that fzf accepts. Case matters only for a
    /// single character, alone or after `alt-`.
    pub fn parse(name: &str) -> Option<Key> {
        let single = |s: &str| {
            let mut chars = s.chars();
            chars.next().filter(|_| chars.next().is_none())
        };
        if let Some(c) = single(name) {
            return Some(Key::char(c));
        }
        let lower = name.to_ascii_lowercase();
        let known = match lower.as_str() {
            "enter" | "return" => Key::plain(Code::Enter),
            "space" => Key::char(' '),
            "tab" => Key::plain(Code::Tab),
            "shift-tab" | "btab" => Key::new(Mods::SHIFT, Code::Tab),
            "esc" => Key::plain(Code::Esc),
            "backspace" | "bspace" | "bs" => Key::plain(Code::Backspace),
            "alt-backspace" | "alt-bspace" | "alt-bs" => Key::new(Mods::ALT, Code::Backspace),
            "ctrl-backspace" | "ctrl-bspace" | "ctrl-bs" => Key::new(Mods::CTRL, Code::Backspace),
            "ctrl-alt-backspace" | "ctrl-alt-bspace" | "ctrl-alt-bs" => {
                Key::new(Mods::CTRL_ALT, Code::Backspace)
            }
            "ctrl-space" => Key::ctrl(' '),
            "ctrl-^" | "ctrl-6" => Key::ctrl('^'),
            "ctrl-/" | "ctrl-_" => Key::ctrl('/'),
            "ctrl-\\" => Key::ctrl('\\'),
            "ctrl-]" => Key::ctrl(']'),
            "alt-enter" | "alt-return" => Key::ctrl_alt('m'),
            "alt-space" => Key::alt(' '),
            "del" => Key::plain(Code::Delete),
            "pgup" => Key::plain(Code::PageUp),
            "pgdn" => Key::plain(Code::PageDown),
            "f10" => Key::plain(Code::F(10)),
            "f11" => Key::plain(Code::F(11)),
            "f12" => Key::plain(Code::F(12)),
            _ => {
                let (mods, base) = [
                    ("ctrl-alt-shift-", Mods(7)),
                    ("ctrl-alt-", Mods::CTRL_ALT),
                    ("alt-ctrl-", Mods::CTRL_ALT),
                    ("ctrl-shift-", Mods::CTRL | Mods::SHIFT),
                    ("shift-ctrl-", Mods::CTRL | Mods::SHIFT),
                    ("alt-shift-", Mods::ALT | Mods::SHIFT),
                    ("shift-alt-", Mods::ALT | Mods::SHIFT),
                    ("ctrl-", Mods::CTRL),
                    ("alt-", Mods::ALT),
                    ("shift-", Mods::SHIFT),
                ]
                .iter()
                .find_map(|(prefix, mods)| Some((*mods, lower.strip_prefix(prefix)?)))
                .unwrap_or((Mods::NONE, &lower));
                if let Some(&(code, _)) = EDITING.iter().find(|e| e.1 == base) {
                    let known = code != Code::Insert || mods.is_empty();
                    return known.then_some(Key::new(mods, code));
                }
                let letter = |s| single(s).filter(char::is_ascii_lowercase);
                return if mods.is_empty() {
                    let n = single(base.strip_prefix('f')?)?.to_digit(10)?;
                    (n > 0).then_some(Key::plain(Code::F(n as u8)))
                } else if mods == Mods::CTRL_ALT && lower.starts_with("ctrl-alt-") {
                    letter(base).map(Key::ctrl_alt)
                } else if mods == Mods::CTRL {
                    letter(base).map(Key::ctrl)
                } else if mods == Mods::ALT {
                    single(&name[4..]).map(Key::alt)
                } else {
                    None
                };
            }
        };
        Some(known)
    }
}

/// The name fzf puts in `$FZF_KEY`.
impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.mods.fmt(f)?;
        match self.code {
            // fzf prints alt-space as `alt- `, which it also accepts.
            Code::Char(' ') if self.mods != Mods::ALT => f.write_str("space"),
            Code::Char(c) => write!(f, "{c}"),
            Code::Enter => f.write_str("enter"),
            Code::Tab => f.write_str("tab"),
            Code::Esc => f.write_str("esc"),
            Code::Backspace => f.write_str("backspace"),
            Code::F(n) => write!(f, "f{n}"),
            code => f.write_str(EDITING.iter().find(|e| e.0 == code).map_or("", |e| e.1)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key a terminal can send.
    fn all_keys() -> Vec<Key> {
        let typed = (' '..='~').chain(['\u{e9}', '\u{d55c}']);
        let mut keys: Vec<Key> = typed.flat_map(|c| [Key::char(c), Key::alt(c)]).collect();
        keys.extend(('a'..='z').flat_map(|c| [Key::ctrl(c), Key::ctrl_alt(c)]));
        keys.extend([' ', '\\', ']', '^', '/'].map(Key::ctrl));
        keys.extend((1..=12).map(|n| Key::plain(Code::F(n))));
        keys.extend([Code::Enter, Code::Tab, Code::Esc, Code::Backspace, Code::Insert].map(Key::plain));
        keys.push(Key::new(Mods::SHIFT, Code::Tab));
        keys.push(Key::new(Mods::ALT, Code::Backspace));
        for (code, _) in &EDITING[..9] {
            keys.extend((0..8).map(|m| Key::new(Mods(m), *code)));
        }
        keys
    }

    #[test]
    fn names_round_trip() {
        for key in all_keys() {
            assert_eq!(Key::parse(&key.to_string()), Some(key), "{key}");
        }
    }

    #[test]
    fn synonyms() {
        for (a, b) in [
            ("return", "enter"), ("ctrl-m", "enter"), ("Ctrl-I", "tab"), ("btab", "shift-tab"), ("bs", "backspace"),
            ("BSpace", "backspace"), ("ctrl-h", "ctrl-backspace"), ("ctrl-bs", "ctrl-backspace"),
            ("alt-bspace", "alt-backspace"), ("ctrl-alt-h", "ctrl-alt-backspace"), ("alt-enter", "ctrl-alt-m"),
            ("ALT-return", "ctrl-alt-m"), ("alt-space", "alt- "), ("ctrl-6", "ctrl-^"), ("ctrl-_", "ctrl-/"),
            ("del", "delete"), ("PgUp", "page-up"), ("pgdn", "page-down"), ("shift-alt-up", "alt-shift-up"),
            ("shift-ctrl-home", "ctrl-shift-home"), ("alt-ctrl-end", "ctrl-alt-end"), ("CTRL-A", "ctrl-a"), ("F5", "f5"),
        ] {
            assert_eq!(Key::parse(a).expect(a).to_string(), b);
        }
        assert_ne!(Key::parse("alt-a"), Key::parse("alt-A"));
        assert_ne!(Key::parse("j"), Key::parse("J"));
    }

    #[test]
    fn rejects_what_fzf_rejects() {
        for bad in [
            "", "ab", "f0", "f13", "f01", "ctrl-", "ctrl-1", "shift-a", "alt-ctrl-a", "ctrl-alt-1", "ctrl-insert",
            "ctrl-alt-shift-a", "alt-del", "ctrl-pgup", "shift-ctrl-alt-up", "alt-ab", "change", "every(1)", "left-click",
        ] {
            assert_eq!(Key::parse(bad), None, "{bad:?}");
        }
    }
}
