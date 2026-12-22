//! Turns terminal input into events. Ported from fzf's light.go, including
//! what it does with sequences it does not know: they are dropped whole, so
//! that no part of them is typed into the query.
use crate::key::{Code, Key, Mods};
use std::time::{Duration, Instant};

const ESC: u8 = 0x1b;
const DOUBLE_CLICK: Duration = Duration::from_millis(500);
/// How long to wait for the rest of a sequence that is more than an ESC.
const SEQUENCE_DELAY: Duration = Duration::from_millis(100);
/// A paste whose end marker has not come this long after its last byte is over.
const PASTE_DELAY: Duration = Duration::from_secs(1);
/// Pasted text beyond this is dropped.
const MAX_PASTE: usize = 1 << 20;
const PASTE_END: &[u8] = b"\x1b[201~";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Key(Key),
    Mouse(Mouse),
    /// Text pasted in one go, as the terminal sent it: a line break is
    /// usually `\r`.
    Paste(String),
    /// The drawing area changed or its content was lost: draw again.
    Resize,
    /// [`crate::Waker::wake`] was called since the last `Wake`.
    Wake,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left,
    Middle,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseKind {
    Down(Button),
    /// The pointer moved while the button was held.
    Drag(Button),
    /// `double` is set on the second of two quick left clicks on one cell.
    Up { button: Button, double: bool },
    ScrollUp,
    ScrollDown,
}

/// Coordinates are cells relative to the drawing area. They are outside it,
/// possibly negative, when the pointer is above or below a --height area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mouse {
    pub x: i32,
    pub y: i32,
    pub kind: MouseKind,
    pub mods: Mods,
}

impl Mouse {
    /// The name fzf puts in `$FZF_KEY`: empty until a button is released.
    pub fn name(&self) -> String {
        match self.kind {
            MouseKind::Down(_) | MouseKind::Drag(_) => String::new(),
            MouseKind::Up { button, double } => {
                let double = if double { "double-" } else { "" };
                let right = if button == Button::Left { "" } else { "right-" };
                format!("{}{double}{right}click", self.mods)
            }
            MouseKind::ScrollUp | MouseKind::ScrollDown => format!("{}right-click", self.mods),
        }
    }
}

/// What the terminal sent: an event or the answer to a query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Item {
    Event(Event),
    /// Cursor position, counted from 0.
    Cursor { row: u16, column: u16 },
    /// Whether bracketed paste was on. None if the terminal does not know it.
    PasteMode(Option<bool>),
}

pub(crate) struct Decoder {
    pub mouse: bool,
    escape_delay: Duration,
    buf: Vec<u8>,
    last_read: Instant,
    /// Size of an unfinished sequence that is still in `buf` although the time
    /// for the rest of it has passed. It then waits for the next input.
    overdue: usize,
    paste: Option<Vec<u8>>,
    clicks: Vec<(i32, i32)>,
    last_down: Option<Instant>,
}

impl Decoder {
    pub fn new(mouse: bool, escape_delay: Duration) -> Self {
        Decoder {
            mouse,
            escape_delay,
            buf: Vec::new(),
            last_read: Instant::now(),
            overdue: 0,
            paste: None,
            clicks: Vec::new(),
            last_down: None,
        }
    }

    /// Decodes `bytes`, read at `now`. An unfinished end is kept.
    pub fn feed(&mut self, bytes: &[u8], now: Instant, out: &mut Vec<Item>) {
        self.buf.extend_from_slice(bytes);
        self.last_read = now;
        self.decode(false, now, out);
    }

    /// When to call `expire` unless more input arrives.
    pub fn deadline(&self) -> Option<Instant> {
        let delay = match self.buf.as_slice() {
            _ if self.paste.is_some() => PASTE_DELAY,
            [] => return None,
            [ESC] => self.escape_delay,
            _ if self.overdue == self.buf.len() => return None,
            _ => self.escape_delay.max(SEQUENCE_DELAY),
        };
        Some(self.last_read + delay)
    }

    /// Gives up waiting for the rest of what is in the buffer.
    pub fn expire(&mut self, now: Instant, out: &mut Vec<Item>) {
        if let Some(mut text) = self.paste.take() {
            text.append(&mut self.buf);
            push_paste(text, out);
        }
        self.decode(true, now, out);
    }

    fn decode(&mut self, expired: bool, now: Instant, out: &mut Vec<Item>) {
        let buf = std::mem::take(&mut self.buf);
        let mut at = 0;
        while at < buf.len() {
            let rest = &buf[at..];
            if let Some(text) = &mut self.paste {
                let end = find(rest, PASTE_END);
                // The end marker may be split between two reads.
                let partial = (1..PASTE_END.len()).rev().find(|&n| rest.ends_with(&PASTE_END[..n])).unwrap_or(0);
                let n = end.unwrap_or(rest.len() - partial);
                let room = MAX_PASTE.saturating_sub(text.len());
                text.extend_from_slice(&rest[..n.min(room)]);
                at += n;
                if end.is_none() {
                    break;
                }
                at += PASTE_END.len();
                push_paste(self.paste.take().unwrap_or_default(), out);
                continue;
            }
            if !expired && unfinished(rest) {
                break;
            }
            let (item, mut size) = self.item(rest, now);
            if item.is_none() && expired && self.overdue == 0 && still_arriving(rest) {
                self.overdue = rest.len();
                break;
            }
            // What followed an overdue sequence may be a new key, so it is
            // never dropped with it.
            if item.is_none() && self.overdue > 0 {
                size = size.min(self.overdue);
            }
            self.overdue = 0;
            at += size;
            match item {
                Some(Parsed::Item(item)) => out.push(item),
                Some(Parsed::PasteBegin) => self.paste = Some(Vec::new()),
                None => {}
            }
        }
        self.buf = buf;
        self.buf.drain(..at);
    }

    /// The item at the start of `b`, which is not empty, and its size.
    fn item(&mut self, b: &[u8], now: Instant) -> (Option<Parsed>, usize) {
        let key = match b[0] {
            ESC => return self.escape(b, now),
            0 => Key::ctrl(' '),
            8 => Key::ctrl('h'),
            c @ 1..=26 => Key::ctrl((c - 1 + b'a') as char),
            28 => Key::ctrl('\\'),
            29 => Key::ctrl(']'),
            30 => Key::ctrl('^'),
            31 => Key::ctrl('/'),
            127 => Key::plain(Code::Backspace),
            _ => {
                let (c, size) = decode_char(b);
                return (c.filter(|c| !c.is_control()).map(|c| Key::char(c).into()), size);
            }
        };
        (Some(key.into()), 1)
    }

    /// `parse` can stop after a few bytes of a CSI or SS3 sequence. Checks its
    /// result against the end of the sequence, so that the rest is not typed.
    fn escape(&mut self, b: &[u8], now: Instant) -> (Option<Parsed>, usize) {
        // ESC before a sequence that starts with another one means alt.
        let alt = b.len() > 2 && b[1] == ESC;
        let b = &b[alt as usize..];
        // What the terminal sends on its own cannot be a key held with alt:
        // the first ESC is the Esc key.
        if alt && (b.starts_with(b"\x1b[<") || parse_reply(b).is_some()) {
            return (Some(Key::plain(Code::Esc).into()), 1);
        }
        let (item, mut size) = self.parse(b, alt, now);
        let end = match b {
            [_, second, _, ..] if introduces_csi(*second) => csi_end(b),
            _ => Frame::Unfinished,
        };
        let mut item = item;
        if let Frame::Size(end) = end {
            if item.is_none() {
                size = size.min(end);
            }
            // Up to four bytes may also be alt-[ or alt-O and typed text.
            if end > 4 && end > size {
                (item, size) = (None, end);
            }
        }
        (item, size + alt as usize)
    }

    fn parse(&mut self, b: &[u8], alt: bool, now: Instant) -> (Option<Parsed>, usize) {
        if b.len() < 2 {
            return (Some(Key::plain(Code::Esc).into()), 1);
        }
        if let Some((reply, size)) = parse_reply(b) {
            return (reply.map(Parsed::Item), size);
        }
        let key = |code, size| (Some(Key::plain(code).into()), size);
        let modified = |mods, code, size| (Some(Key::new(mods, code).into()), size);
        match b[1] {
            c @ 1..=26 if !alt => {
                return (Some(Key::ctrl_alt((c - 1 + b'a') as char).into()), 2);
            }
            ESC => return key(Code::Esc, 2),
            127 => return modified(Mods::ALT, Code::Backspace, 2),
            b'[' | b'O' => {
                let Some(&third) = b.get(2) else { return (None, 2) };
                let arrow = |code| modified(if alt { Mods::ALT } else { Mods::NONE }, code, 3);
                match third {
                    b'A' => return arrow(Code::Up),
                    b'B' => return arrow(Code::Down),
                    b'C' => return arrow(Code::Right),
                    b'D' => return arrow(Code::Left),
                    b'H' => return key(Code::Home, 3),
                    b'F' => return key(Code::End, 3),
                    b'P'..=b'S' => return key(Code::F(third - b'P' + 1), 3),
                    b'Z' => return modified(Mods::SHIFT, Code::Tab, 3),
                    b'<' => return self.mouse(b, now),
                    b'1'..=b'8' if b.len() < 4 => return (None, 3),
                    // Anything that cannot continue the sequence, such as
                    // Enter after alt-[ and a digit, is a key of its own.
                    b'1'..=b'8' if csi_end(b) != Frame::Malformed => {
                        if let Some(result) = parse_numbered(b) {
                            return result;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        // Not a key fzf knows. A finished sequence is dropped; otherwise it is
        // alt with a character that also starts sequences.
        if introduces_csi(b[1]) {
            if let Frame::Size(end) = csi_end(b)
                && end > 4
            {
                return (None, end);
            }
        } else if matches!(b[1], b'P' | b']' | b'_')
            && let Some(end) = string_end(b)
            && is_string_reply(b)
        {
            return (None, end);
        }
        let (c, size) = decode_char(&b[1..]);
        (c.filter(|c| !c.is_control()).map(|c| Key::alt(c).into()), 1 + size)
    }

    /// `\e[<button;column;rowM`, ending in `m` for a release.
    fn mouse(&mut self, b: &[u8], now: Instant) -> (Option<Parsed>, usize) {
        let Frame::Size(end) = csi_end(b) else { return (None, 3) };
        let down = b[end - 1] == b'M';
        if !self.mouse || !down && b[end - 1] != b'm' {
            return (None, 3);
        }
        let mut numbers = b[3..end - 1].split(|&b| b == b';').map(number);
        let (Some(Some(t)), Some(Some(x @ 1..)), Some(Some(y)), None) =
            (numbers.next(), numbers.next(), numbers.next(), numbers.next())
        else {
            return (None, 3);
        };
        let (x, y) = (x as i32 - 1, y as i32 - 1);
        let mut mods = Mods::NONE;
        for (bit, m) in [(4, Mods::SHIFT), (8, Mods::ALT), (16, Mods::CTRL)] {
            if t & bit != 0 {
                mods = mods | m;
            }
        }
        let button = match t & 3 {
            0 => Button::Left,
            1 => Button::Middle,
            _ => Button::Right,
        };
        let kind = match t {
            64.. => match t & !(4 | 8 | 16) {
                64 => MouseKind::ScrollUp,
                65 => MouseKind::ScrollDown,
                // Horizontal wheel and extra buttons
                _ => return (None, end),
            },
            // Movement with no button held, which was not asked for
            _ if t & 0b100011 == 0b100011 => return (None, end),
            _ if t & 32 != 0 && down => MouseKind::Drag(button),
            _ if down => {
                let recent = self.last_down.is_some_and(|t| now.duration_since(t) < DOUBLE_CLICK);
                if button != Button::Left || !recent {
                    self.clicks.clear();
                }
                if button == Button::Left {
                    self.clicks.push((x, y));
                }
                self.last_down = Some(now);
                MouseKind::Down(button)
            }
            _ => {
                let recent = self.last_down.is_some_and(|t| now.duration_since(t) < DOUBLE_CLICK);
                let double = recent && matches!(self.clicks[..], [.., a, b] if a == b);
                if double {
                    self.clicks.clear();
                }
                MouseKind::Up { button, double }
            }
        };
        (Some(Parsed::Item(Item::Event(Event::Mouse(Mouse { x, y, kind, mods })))), end)
    }
}

enum Parsed {
    Item(Item),
    PasteBegin,
}
impl From<Key> for Parsed {
    fn from(key: Key) -> Self {
        Parsed::Item(Item::Event(Event::Key(key)))
    }
}

fn push_paste(text: Vec<u8>, out: &mut Vec<Item>) {
    if !text.is_empty() {
        out.push(Item::Event(Event::Paste(String::from_utf8_lossy(&text).into_owned())));
    }
}

/// `\e[` or `\eO`, a digit from 1 to 8 and at least one more byte. None if it
/// is not a key.
fn parse_numbered(b: &[u8]) -> Option<(Option<Parsed>, usize)> {
    let key = |code, size| Some((Some(Key::plain(code).into()), size));
    let is_tilde = |i: usize| b.get(i) == Some(&b'~');
    // rxvt marks modifiers with the final byte.
    let rxvt_end = matches!(b[3], b'~' | b'$' | b'^' | b'@');
    let editing = match b[2] {
        b'2' => {
            if is_tilde(3) {
                return key(Code::Insert, 4);
            }
            if is_tilde(4) {
                let f = match b[3] {
                    b'0' => 9,
                    b'1' => 10,
                    b'3' => 11,
                    b'4' => 12,
                    _ => return Some((None, 5)),
                };
                return key(Code::F(f), 5);
            }
            return Some(match b.get(3..6) {
                Some(b"00~") => (Some(Parsed::PasteBegin), 6),
                Some(b"01~") => (None, 6),
                _ => (None, 4),
            });
        }
        b'4' | b'8' => return if rxvt_end { key(Code::End, 4) } else { None },
        b'7' => return if rxvt_end { key(Code::Home, 4) } else { None },
        b'1' => {
            if is_tilde(3) {
                return key(Code::Home, 4);
            }
            if b[3] != b';' {
                let f = match b[3] {
                    c @ b'1'..=b'5' => c - b'0',
                    c @ b'7'..=b'9' => c - b'1',
                    _ => return None,
                };
                return if is_tilde(4) { key(Code::F(f), 5) } else { Some((None, 4)) };
            }
            let Some((mods, end)) = modifiers(&b[4..]) else { return Some((None, 4)) };
            let code = match b.get(4 + end) {
                Some(b'A') => Code::Up,
                Some(b'B') => Code::Down,
                Some(b'C') => Code::Right,
                Some(b'D') => Code::Left,
                Some(b'H') => Code::Home,
                Some(b'F') => Code::End,
                Some(_) => return None,
                None => return Some((None, 4)),
            };
            return Some((Some(Key::new(mods, code).into()), 5 + end));
        }
        b'3' => Code::Delete,
        b'5' => Code::PageUp,
        _ => Code::PageDown,
    };
    if is_tilde(3) {
        return key(editing, 4);
    }
    if b[3] == b';'
        && let Some((mods, end)) = modifiers(&b[4..])
        && is_tilde(4 + end)
    {
        return Some((Some(Key::new(mods, editing).into()), 5 + end));
    }
    Some((None, 4))
}

/// xterm's modifier parameter: 1 plus a bit each for shift, alt, ctrl and
/// meta, which is alt here. Also returns its size.
fn modifiers(b: &[u8]) -> Option<(Mods, usize)> {
    let digits = b.iter().take_while(|b| b.is_ascii_digit()).count();
    let bits = match &b[..digits] {
        [n @ b'1'..=b'9'] => n - b'1',
        [b'1', n @ b'0'..=b'6'] => n - b'0' + 9,
        _ => return None,
    };
    Some((Mods(bits & 7 | (bits >> 3) << 1), digits))
}

/// Answers to the queries that `Terminal` sends.
fn parse_reply(b: &[u8]) -> Option<(Option<Item>, usize)> {
    if let Some(rest) = b.strip_prefix(b"\x1b[?2004;")
        && let [state @ b'0'..=b'4', b'$', b'y', ..] = rest
    {
        let set = match state {
            b'0' => None,
            s => Some(matches!(s, b'1' | b'3')),
        };
        return Some((Some(Item::PasteMode(set)), 11));
    }
    let Frame::Size(end) = csi_end(b) else { return None };
    if b[1] != b'[' || b[end - 1] != b'R' {
        return None;
    }
    let mut numbers = b[2..end - 1].split(|&b| b == b';').map(number);
    let (Some(Some(row)), Some(Some(column)), None) = (numbers.next(), numbers.next(), numbers.next()) else {
        return None;
    };
    let from_zero = |n: u32| (n.max(1) - 1).min(u16::MAX as u32) as u16;
    Some((Some(Item::Cursor { row: from_zero(row), column: from_zero(column) }), end))
}

fn number(digits: &[u8]) -> Option<u32> {
    if digits.is_empty() || digits.len() > 9 || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(digits.iter().fold(0, |n, d| n * 10 + (d - b'0') as u32))
}

/// Whether `b` starts with something that more input could complete.
fn unfinished(b: &[u8]) -> bool {
    match b {
        [ESC] => true,
        [ESC, ESC, second, ..] if introduces_csi(*second) => csi_end(&b[1..]) == Frame::Unfinished,
        [ESC, second, ..] if introduces_csi(*second) => csi_end(b) == Frame::Unfinished,
        [ESC, ESC, rest @ ..] | [ESC, rest @ ..] | rest => unfinished_char(rest),
    }
}

/// Whether `b` is the beginning of a character that takes more bytes.
fn unfinished_char(b: &[u8]) -> bool {
    !b.is_empty()
        && matches!(std::str::from_utf8(&b[..b.len().min(4)]),
            Err(e) if e.valid_up_to() == 0 && e.error_len().is_none())
}

/// Whether `b` is an unfinished character, CSI or SS3 sequence and nothing
/// else. Slow connections split them, sometimes for longer than any delay
/// that is right for the Esc key.
fn still_arriving(b: &[u8]) -> bool {
    let b = if b.starts_with(&[ESC, ESC]) { &b[1..] } else { b };
    match b {
        [ESC, second, rest @ ..] if introduces_csi(*second) => {
            !rest.contains(&ESC) && csi_end(b) == Frame::Unfinished
        }
        [ESC, rest @ ..] | rest => unfinished_char(rest),
    }
}

/// Whether the byte after ESC starts a CSI or SS3 sequence. Parameters are
/// read the same way in both.
fn introduces_csi(b: u8) -> bool {
    b == b'[' || b == b'O'
}

#[derive(Debug, PartialEq, Eq)]
enum Frame {
    Size(usize),
    Unfinished,
    Malformed,
}

/// The extent of the CSI or SS3 sequence at the start of `b`.
fn csi_end(b: &[u8]) -> Frame {
    let mut digits = true;
    for (i, &c) in b.iter().enumerate().skip(2) {
        match c {
            0x40..=0x7e => return Frame::Size(i + 1),
            // rxvt ends keys with $ after digits. Elsewhere it is an
            // intermediate byte.
            b'$' if digits && i > 2 => return Frame::Size(i + 1),
            0x20..=0x3f => digits &= c.is_ascii_digit(),
            _ => return Frame::Malformed,
        }
    }
    Frame::Unfinished
}

/// The size of the DCS, OSC or APC sequence at the start of `b`, if it has
/// ended. An ESC that starts another sequence ends it but is not part of it.
fn string_end(b: &[u8]) -> Option<usize> {
    let bell_ends = b[1] == b']';
    for (i, &c) in b.iter().enumerate().skip(2) {
        match c {
            7 if bell_ends => return Some(i + 1),
            ESC => {
                return match b.get(i + 1)? {
                    b'\\' => Some(i + 2),
                    _ => Some(i),
                };
            }
            _ => {}
        }
    }
    None
}

/// Whether a string sequence starts the way terminals' replies do. If not, it
/// is alt-], alt-P or alt-_ and typed text.
fn is_string_reply(b: &[u8]) -> bool {
    let payload = &b[2..];
    match b[1] {
        b']' => {
            let digits = payload.iter().take_while(|b| b.is_ascii_digit()).count();
            digits > 0 && payload.get(digits) == Some(&b';')
        }
        b'P' => matches!(payload, [b'>' | b'!', b'|', ..] | [b'0' | b'1', b'$' | b'+', b'r', ..]),
        _ => matches!(payload, [b'G', key, b'=', ..] if key.is_ascii_alphabetic()),
    }
}

/// The character at the start of `b`, or None and the size of what is not one.
fn decode_char(b: &[u8]) -> (Option<char>, usize) {
    let head = &b[..b.len().min(4)];
    let valid = match std::str::from_utf8(head) {
        Ok(s) => s,
        Err(e) if e.valid_up_to() == 0 => return (None, e.error_len().unwrap_or(head.len()).max(1)),
        Err(e) => std::str::from_utf8(&head[..e.valid_up_to()]).unwrap_or(""),
    };
    match valid.chars().next() {
        Some(c) => (Some(c), c.len_utf8()),
        None => (None, 1),
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoder() -> Decoder {
        Decoder::new(true, Duration::from_millis(100))
    }

    /// Every item, with the names that fzf uses for keys.
    fn describe(items: &[Item]) -> Vec<String> {
        let mut out = Vec::new();
        for item in items {
            match item {
                Item::Event(Event::Key(key)) => out.push(key.to_string()),
                Item::Event(Event::Paste(text)) => out.push(format!("paste:{text}")),
                Item::Event(Event::Mouse(m)) => {
                    let (scroll, kind) = match m.kind {
                        MouseKind::Down(b) => (0, if b == Button::Left { "ld-" } else { "-d-" }),
                        MouseKind::Drag(b) => (0, if b == Button::Left { "ld-" } else { "-d-" }),
                        MouseKind::Up { double: true, .. } => (0, "l-2"),
                        MouseKind::Up { button, .. } => (0, if button == Button::Left { "l--" } else { "---" }),
                        MouseKind::ScrollUp => (1, "---"),
                        MouseKind::ScrollDown => (-1, "---"),
                    };
                    let flag = |m2, s| if m.mods.has(m2) { s } else { "-" };
                    let (ctrl, alt, shift) = (flag(Mods::CTRL, "c"), flag(Mods::ALT, "a"), flag(Mods::SHIFT, "s"));
                    out.push(format!("mouse:{}:{}:{scroll}:{kind}{ctrl}{alt}{shift}", m.x, m.y));
                }
                Item::Event(e) => panic!("{e:?}"),
                Item::Cursor { row, column } => out.push(format!("cursor:{row}:{column}")),
                Item::PasteMode(set) => out.push(format!("paste-mode:{set:?}")),
            }
        }
        out
    }

    fn decode(bytes: &[u8]) -> Vec<String> {
        let mut items = Vec::new();
        let mut d = decoder();
        d.feed(bytes, Instant::now(), &mut items);
        while d.deadline().is_some() {
            d.expire(Instant::now(), &mut items);
        }
        describe(&items)
    }

    /// Random input that arrives in one piece, and what fzf 0.76 makes of it.
    /// Left out are the two cases where fzf differs: it takes an Esc right
    /// before a mouse report or an answer for part of it, and `\e[655~` for
    /// `\e[6;5~`.
    #[test]
    fn agrees_with_fzf() {
        let path = std::env::var("FZR_KEYS").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/keys.tsv").into());
        let data = std::fs::read_to_string(path).unwrap();
        for line in data.lines() {
            let mut fields = line.split('\t');
            let hex = fields.next().unwrap();
            let bytes: Vec<u8> =
                (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
            // fzf has no event for pasted text as a whole.
            let mut want: Vec<String> = Vec::new();
            for name in fields.filter(|f| !f.is_empty()) {
                match (name, want.last_mut()) {
                    ("paste-begin", _) => want.push("paste:".into()),
                    ("paste-end", Some(last)) if last.starts_with("paste:") => want.push(String::new()),
                    ("paste-end", _) => {}
                    (name, Some(last)) if last.starts_with("paste:") => {
                        last.push_str(if name == "space" { " " } else { name });
                    }
                    _ => want.push(name.into()),
                }
            }
            want.retain(|w| !w.is_empty());
            let mut got = decode(&bytes);
            got.retain(|g| !g.starts_with("cursor:") && !g.starts_with("paste-mode:"));
            assert_eq!(got, want, "{:?}", String::from_utf8_lossy(&bytes));
        }
    }

    /// However the input is cut into reads, it means the same.
    #[test]
    fn split_reads() {
        let input = "a\x1b[1;5A한\x1b[<0;5;3M\x1bOH\x1b[3;2~\x1b한\x1b[200~x\ny한\x1b[31m\x1b[201~\x1b\x1b[A\x1b[12;1R😀".as_bytes();
        let whole = decode(input);
        assert_eq!(
            whole,
            [
                "a", "ctrl-up", "한", "mouse:4:2:0:ld----", "home", "shift-delete", "alt-한", "paste:x\ny한\x1b[31m",
                "alt-up", "cursor:11:0", "😀"
            ]
        );
        for size in 1..input.len() {
            let mut d = decoder();
            let mut items = Vec::new();
            for part in input.chunks(size) {
                d.feed(part, Instant::now(), &mut items);
            }
            // ESC ESC is complete: only a longer read shows that it is not.
            let mut want = whole.clone();
            if size == 1 {
                let i = want.iter().position(|w| w == "alt-up").unwrap();
                want.splice(i..=i, ["esc".to_owned(), "[".into(), "A".into()]);
            }
            if want != describe(&items) && size > 1 {
                let cut = input.windows(3).position(|w| w == b"\x1b\x1b[").unwrap() + 2;
                assert_eq!(cut % size, 0, "{size}");
                continue;
            }
            assert_eq!(describe(&items), want, "{size}");
            assert_eq!(d.deadline(), None);
        }
    }

    #[test]
    fn escape_key_or_sequence() {
        let start = Instant::now();
        let mut d = decoder();
        let mut items = Vec::new();
        d.feed(b"x\x1b", start, &mut items);
        assert_eq!(describe(&items), ["x"]);
        assert_eq!(d.deadline(), Some(start + Duration::from_millis(100)));
        d.expire(start, &mut items);
        assert_eq!(describe(&items), ["x", "esc"]);
        assert_eq!(d.deadline(), None);
        // Esc pressed just before the terminal answers a query
        assert_eq!(decode(b"\x1b\x1b[5;1R"), ["esc", "cursor:4:0"]);
        assert_eq!(decode(b"\x1b\x1b[<64;1;1M"), ["esc", "mouse:0:0:1:------"]);
    }

    /// An unfinished sequence waits for the next input, which can be a key.
    #[test]
    fn late_input_after_an_unfinished_sequence() {
        let now = Instant::now();
        for (first, second, want) in [
            (&b"\x1b[12"[..], &b"x"[..], &["x"][..]),
            (b"\x1b[1", b";5A", &["ctrl-up"]),
            (b"\x1b[", b"x", &["alt-[", "x"]),
            (b"\x1b[", b"\x1b[A", &["alt-[", "up"]),
            (b"\x1bO", b"P", &["f1"]),
            (b"\xed\x95", b"\x9c", &["한"]),
            (b"\x1b\xed", b"\x95\x9c", &["alt-한"]),
            (b"\xed\x95", b"x", &["x"]),
            (b"\xed\x95", b"\x1b[A", &["up"]),
        ] {
            let mut d = decoder();
            let mut items = Vec::new();
            d.feed(first, now, &mut items);
            assert!(d.deadline().is_some());
            d.expire(now, &mut items);
            assert_eq!((describe(&items), d.deadline()), (vec![], None), "{first:?}");
            d.feed(second, now, &mut items);
            assert_eq!(describe(&items), want, "{first:?} {second:?}");
        }
    }

    /// Whatever came before, a key pressed after a pause gets through.
    #[test]
    fn no_input_blocks_later_keys() {
        const PIECES: &[u8] = b"\x1b\x1b\x1b\x1b[[[[OP]_<?$;;;0123456789~~MmRyuA\\GZa \x07\x7f\x01\xed\x95\x9c\xff";
        let now = Instant::now();
        let mut n = 1u64;
        let mut below = |max: usize| {
            n = n.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (n >> 33) as usize % max
        };
        for _ in 0..20_000 {
            let mut d = decoder();
            let mut items = Vec::new();
            let mut sent = Vec::new();
            for _ in 0..below(4) {
                let start = sent.len();
                sent.extend((0..below(12)).map(|_| PIECES[below(PIECES.len())]));
                if below(8) == 0 {
                    sent.extend(b"\x1b[200~");
                }
                d.feed(&sent[start..], now, &mut items);
                if below(3) == 0 {
                    d.expire(now, &mut items);
                }
            }
            for _ in 0..2 {
                d.expire(now, &mut items);
            }
            assert_eq!(d.deadline(), None, "{:?}", String::from_utf8_lossy(&sent));
            d.feed(b"q", now, &mut items);
            assert_eq!(items.last(), Some(&Item::Event(Event::Key(Key::char('q')))), "{:?}", String::from_utf8_lossy(&sent));
        }
    }

    #[test]
    fn invalid_text_is_dropped() {
        assert_eq!(decode(b"a\xffb\xe2\x82c\xc3"), ["a", "b", "c"]);
        assert_eq!(decode("a\u{85}b".as_bytes()), ["a", "b"]);
    }

    #[test]
    fn clicks() {
        let start = Instant::now();
        let ms = |n| start + Duration::from_millis(n);
        let mut d = decoder();
        let mut feed = |bytes: &str, at| {
            let mut items = Vec::new();
            d.feed(bytes.as_bytes(), at, &mut items);
            match items[..] {
                [Item::Event(Event::Mouse(m))] => m.kind,
                _ => panic!("{items:?}"),
            }
        };
        let up = |double| MouseKind::Up { button: Button::Left, double };
        assert_eq!(feed("\x1b[<0;3;4M", ms(0)), MouseKind::Down(Button::Left));
        assert_eq!(feed("\x1b[<0;3;4m", ms(10)), up(false));
        feed("\x1b[<0;3;4M", ms(400));
        assert_eq!(feed("\x1b[<0;3;4m", ms(410)), up(true));
        // A third click starts over, and so do slow ones and ones elsewhere.
        feed("\x1b[<0;3;4M", ms(500));
        assert_eq!(feed("\x1b[<0;3;4m", ms(510)), up(false));
        feed("\x1b[<0;3;4M", ms(1100));
        assert_eq!(feed("\x1b[<0;3;4m", ms(1110)), up(false));
        feed("\x1b[<0;3;5M", ms(1200));
        assert_eq!(feed("\x1b[<0;3;5m", ms(1210)), up(false));
        assert_eq!(feed("\x1b[<32;9;5M", ms(1300)), MouseKind::Drag(Button::Left));
        assert_eq!(feed("\x1b[<1;9;5M", ms(1300)), MouseKind::Down(Button::Middle));
        assert_eq!(feed("\x1b[<2;9;5M", ms(1300)), MouseKind::Down(Button::Right));
        for ignored in ["\x1b[<66;1;1M", "\x1b[<67;1;1M", "\x1b[<35;1;1M", "\x1b[<128;1;1M"] {
            assert_eq!(decode(ignored.as_bytes()), [""; 0], "{ignored:?}");
        }
        let mut off = Decoder::new(false, Duration::ZERO);
        let mut items = Vec::new();
        off.feed(b"\x1b[<0;1;1Mx", start, &mut items);
        assert_eq!(describe(&items), ["x"]);
    }

    #[test]
    fn mouse_names() {
        let name = |kind, mods| Mouse { x: 0, y: 0, kind, mods }.name();
        assert_eq!(name(MouseKind::Up { button: Button::Left, double: true }, Mods::CTRL), "ctrl-double-click");
        assert_eq!(name(MouseKind::Up { button: Button::Right, double: false }, Mods(7)), "ctrl-alt-shift-right-click");
        assert_eq!(name(MouseKind::Down(Button::Left), Mods::NONE), "");
    }

    #[test]
    fn pastes_are_bounded() {
        let start = Instant::now();
        let mut d = decoder();
        let mut items = Vec::new();
        d.feed(b"\x1b[200~", start, &mut items);
        for _ in 0..300 {
            d.feed(&[b'x'; 5000], start, &mut items);
        }
        assert!(items.is_empty());
        // The end never comes.
        assert_eq!(d.deadline(), Some(start + PASTE_DELAY));
        d.expire(start + PASTE_DELAY, &mut items);
        let [Item::Event(Event::Paste(text))] = &items[..] else { panic!() };
        assert_eq!(text.len(), MAX_PASTE);
        d.feed(b"\x03", start, &mut items);
        assert_eq!(items.len(), 2);
    }
}
