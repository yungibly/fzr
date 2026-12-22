//! Keys, mouse gestures and events that `--bind` can name. Ported from fzf's
//! options.go and tui.go.
use crate::actions::{self, Actions, COLON, COMMA, PLUS};
use fzr_tui::Key;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Trigger {
    Key(Key),
    Mouse(Gesture),
    Event(Event),
    /// Fires at this interval, in milliseconds.
    Every(u32),
}

macro_rules! named {
    ($(#[$meta:meta])* $type:ident { $($name:ident = $text:literal,)* }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum $type { $($name,)* }
        impl $type {
            pub fn parse(name: &str) -> Option<$type> {
                Some(match name { $($text => $type::$name,)* _ => return None })
            }
        }
    };
}

named!(Gesture {
    LeftClick = "left-click",
    RightClick = "right-click",
    ShiftLeftClick = "shift-left-click",
    ShiftRightClick = "shift-right-click",
    DoubleClick = "double-click",
    ScrollUp = "scroll-up",
    ScrollDown = "scroll-down",
    ShiftScrollUp = "shift-scroll-up",
    ShiftScrollDown = "shift-scroll-down",
    PreviewScrollUp = "preview-scroll-up",
    PreviewScrollDown = "preview-scroll-down",
});

named!(Event {
    Start = "start",
    Load = "load",
    Change = "change",
    Focus = "focus",
    Result = "result",
    ResultFinal = "result-final",
    Resize = "resize",
    One = "one",
    Zero = "zero",
    Multi = "multi",
    BackwardEof = "backward-eof",
    Jump = "jump",
    JumpCancel = "jump-cancel",
    ClickHeader = "click-header",
    ClickFooter = "click-footer",
});

impl Trigger {
    /// The character this key would type.
    pub fn typed(self) -> Option<char> {
        match self {
            Trigger::Key(k) => k.typed(),
            _ => None,
        }
    }
}

/// Parses a comma-separated list of keys. A key named twice appears once.
pub fn parse_chords(list: &str, if_empty: &str) -> Result<Vec<(Trigger, String)>, String> {
    let mut keys: Vec<(Trigger, String)> = Vec::new();
    for (key, name) in parse_sequence(list, if_empty)? {
        match keys.iter_mut().find(|k| k.0 == key) {
            Some(k) => k.1 = name,
            None => keys.push((key, name)),
        }
    }
    Ok(keys)
}

/// As `parse_chords`, but keeps repeated keys, for `trigger(…)`.
pub fn parse_sequence(list: &str, if_empty: &str) -> Result<Vec<(Trigger, String)>, String> {
    if list.is_empty() {
        return Err(if_empty.to_owned());
    }
    // `alt-,` holds a comma that does not separate.
    let mut s = String::with_capacity(list.len());
    let mut rest = list;
    while let Some(i) = rest.to_ascii_lowercase().find("alt-,") {
        s.push_str(&rest[..i + 4]);
        s.push(COMMA as char);
        rest = &rest[i + 5..];
    }
    s.push_str(rest);

    let mut names: Vec<&str> = s.split(',').collect();
    if s == "," || s.starts_with(",,") || s.ends_with(",,") || s.contains(",,,") {
        names.push(",");
    }
    let key = |name: &str| {
        let name = name.replace(COMMA as char, ",").replace(COLON as char, ":").replace(PLUS as char, "+");
        Ok((parse_one(&name)?, name))
    };
    names.into_iter().filter(|n| !n.is_empty()).map(key).collect()
}

fn parse_one(name: &str) -> Result<Trigger, String> {
    if let Some(key) = Key::parse(name) {
        return Ok(Trigger::Key(key));
    }
    let lower = name.to_ascii_lowercase();
    if let Some(gesture) = Gesture::parse(&lower) {
        return Ok(Trigger::Mouse(gesture));
    }
    if let Some(event) = Event::parse(&lower) {
        return Ok(Trigger::Event(event));
    }
    match lower.strip_prefix("every(").and_then(|s| s.strip_suffix(')')) {
        Some(arg) => parse_every(arg),
        None => Err(format!("unsupported key: {name}")),
    }
}

fn parse_every(arg: &str) -> Result<Trigger, String> {
    let secs: f64 = arg.trim().parse().unwrap_or(f64::NAN);
    if !secs.is_finite() || secs <= 0.0 {
        return Err("every() requires a positive number of seconds".into());
    }
    let ms = (secs.max(0.01) * 1000.0).round();
    if ms > i32::MAX as f64 {
        return Err("every() interval is too large".into());
    }
    Ok(Trigger::Every(ms as u32))
}

#[derive(Clone, Debug, Default)]
pub struct Keymap(pub HashMap<Trigger, Actions>);

impl Keymap {
    pub fn get(&self, t: Trigger) -> Option<&Actions> {
        self.0.get(&t)
    }
    pub fn has(&self, e: Event) -> bool {
        self.0.contains_key(&Trigger::Event(e))
    }

    /// Applies one `--bind` value: `key[,key]:action[+action][,…]`.
    pub fn bind(&mut self, spec: &str) -> Result<(), String> {
        let masked = actions::mask(spec);
        let mut pos = 0;
        let mut keys: Vec<&[u8]> = Vec::new();
        for pair in masked.split(|&b| b == b',') {
            let original = &spec[pos..pos + pair.len()];
            pos += pair.len() + 1;
            let colon = pair.iter().position(|&b| b == b':');
            let name = &pair[..colon.unwrap_or(pair.len())];
            if name.is_empty() {
                return Err("key name required".into());
            }
            keys.push(name);
            let Some(colon) = colon else { continue };
            for name in keys.drain(..) {
                let key = match name {
                    [COMMA] => Trigger::Key(Key::char(',')),
                    // Masking replaces whole arguments, so this is UTF-8.
                    _ => parse_chords(&String::from_utf8_lossy(name), "key name required")?[0].0,
                };
                let previous = self.get(key).map(|a| a.to_vec()).unwrap_or_default();
                let list =
                    actions::parse_masked(&pair[colon + 1..], &original[colon + 1..], previous, key.typed().is_some())?;
                self.0.insert(key, list.into());
            }
        }
        if keys.is_empty() {
            return Ok(());
        }
        let names: Vec<_> = keys.iter().map(|k| String::from_utf8_lossy(k)).collect();
        Err(format!("bind action not specified: {}", names.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::Kind;

    fn keys(list: &str) -> Vec<Trigger> {
        parse_chords(list, "").unwrap().into_iter().map(|k| k.0).collect()
    }

    #[test]
    fn names_that_mean_the_same_key() {
        assert_eq!(keys("enter,Return,ctrl-m").len(), 1);
        assert_eq!(keys("Tab,Ctrl-I,PgUp,page-up,pgdn,Page-Down,Home,End,Alt-BS,Alt-BSpace,shift-left,shift-right,btab,shift-tab,return,Enter,bspace").len(), 11);
        assert_eq!(keys("left-click,Start,j,J").len(), 4);
        assert!(parse_chords("nokey", "").unwrap_err().contains("unsupported key: nokey"));
        assert_eq!(parse_chords("", "nothing").unwrap_err(), "nothing");
    }

    #[test]
    fn commas() {
        let k = |c| Trigger::Key(Key::char(c));
        assert_eq!(keys(","), [k(',')]);
        for (list, n) in [(",,a,b", 3), ("a,b,,", 3), ("a,,,b", 3), ("a,,,b,c", 4), (",,,", 1)] {
            let got = keys(list);
            assert_eq!(got.len(), n, "{list}");
            assert!(got.contains(&k(',')), "{list}");
        }
        assert_eq!(keys(",ALT-,,"), [Trigger::Key(Key::alt(','))]);
    }

    #[test]
    fn sequences_keep_repeated_keys() {
        assert_eq!(parse_sequence("a,up,a", "").unwrap().len(), 3);
        assert_eq!(parse_chords("a,up,a", "").unwrap().len(), 2);
    }

    #[test]
    fn every() {
        assert_eq!(
            keys("every(2),every(0.5),every(0.001)"),
            [Trigger::Every(2000), Trigger::Every(500), Trigger::Every(10)]
        );
        for bad in ["every(0)", "every(-1)", "every(abc)", "every()", "every(2147484)"] {
            assert!(parse_chords(bad, "").is_err(), "{bad}");
        }
    }

    #[test]
    fn bind_expressions() {
        let mut m = Keymap::default();
        m.bind(concat!(
            "ctrl-a:kill-line,ctrl-b:toggle-sort+up+down,c:page-up,alt-z:page-down,",
            "f1:execute(ls {+})+abort+execute(echo \n{+})+select-all,f2:execute/echo {}, {}, {}/,f3:execute[echo '({})'],f4:execute;less {};,",
            "alt-a:execute-Multi@echo (,),[,],/,:,;,%,{}@,alt-b:execute;echo (,),[,],/,:,@,%,{};,",
            "x:Execute(foo+bar),X:execute/bar+baz/",
            ",f1:+first,f1:+top",
            ",,:abort,::accept,+:execute:++\nfoobar,Y:execute(baz)+up"
        )).unwrap();
        let check = |key: &str, arg: &str, kinds: &[Kind]| {
            let a = m.get(keys(key)[0]).unwrap();
            assert_eq!(a.iter().map(|a| a.kind).collect::<Vec<_>>(), kinds, "{key}");
            assert_eq!(*a[0].arg.borrow(), arg, "{key}");
        };
        check("ctrl-a", "", &[Kind::KillLine]);
        check("ctrl-b", "", &[Kind::ToggleSort, Kind::Up, Kind::Down]);
        check("c", "", &[Kind::PageUp]);
        check(",", "", &[Kind::Abort]);
        check(":", "", &[Kind::Accept]);
        check("alt-z", "", &[Kind::PageDown]);
        check("f1", "ls {+}", &[Kind::Execute, Kind::Abort, Kind::Execute, Kind::SelectAll, Kind::First, Kind::First]);
        check("f2", "echo {}, {}, {}", &[Kind::Execute]);
        check("f3", "echo '({})'", &[Kind::Execute]);
        check("f4", "less {}", &[Kind::Execute]);
        check("x", "foo+bar", &[Kind::Execute]);
        check("X", "bar+baz", &[Kind::Execute]);
        check("alt-a", "echo (,),[,],/,:,;,%,{}", &[Kind::ExecuteMulti]);
        check("alt-b", "echo (,),[,],/,:,@,%,{}", &[Kind::Execute]);
        check("+", "++\nfoobar,Y:execute(baz)+up", &[Kind::Execute]);
    }

    #[test]
    fn several_keys_share_actions() {
        let mut m = Keymap::default();
        m.bind("a,ctrl-x,start:up+down").unwrap();
        assert_eq!(m.0.len(), 3);
        assert!(m.has(Event::Start));
        assert!(m.bind("a").unwrap_err().contains("bind action not specified: a"));
        assert!(m.bind(":up").is_err());
        assert!(m.bind("ctrl-x:put").is_err());
    }
}
