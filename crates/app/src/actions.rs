//! Action names and the `--bind` action syntax. Ported from fzf's options.go.
use crate::keymap::{self, Trigger};
use crate::options::{PreviewWindow, parse_preview_window};
use std::cell::RefCell;
use std::rc::Rc;

/// What the `change-`, `transform-` and `bg-transform-` families act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// `transform` itself: the output is a list of actions.
    Actions,
    Query,
    Search,
    Prompt,
    Pointer,
    Ghost,
    Header,
    HeaderLines,
    Footer,
    Nth,
    WithNth,
    InfoCommand,
    BorderLabel,
    ListLabel,
    PreviewLabel,
    InputLabel,
    HeaderLabel,
    FooterLabel,
}

const TARGETS: [(Target, &str); 17] = [
    (Target::Query, "query"),
    (Target::Prompt, "prompt"),
    (Target::BorderLabel, "border-label"),
    (Target::ListLabel, "list-label"),
    (Target::PreviewLabel, "preview-label"),
    (Target::InputLabel, "input-label"),
    (Target::HeaderLabel, "header-label"),
    (Target::FooterLabel, "footer-label"),
    (Target::HeaderLines, "header-lines"),
    (Target::Header, "header"),
    (Target::Footer, "footer"),
    (Target::Search, "search"),
    (Target::WithNth, "with-nth"),
    (Target::Nth, "nth"),
    (Target::Pointer, "pointer"),
    (Target::Ghost, "ghost"),
    (Target::InfoCommand, "info-command"),
];

macro_rules! kinds {
    (plain { $($p:ident = $pname:literal $(| $alias:literal)*,)* }
     arg { $($a:ident = $aname:literal,)* }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Kind {
            $($p,)*
            $($a,)*
            /// `change-…(value)`, and `search(value)`.
            Change(Target),
            /// `transform…(command)`: the command's output is the value.
            Transform(Target),
            /// As `Transform`, without waiting for the command.
            BgTransform(Target),
            /// A printable key with no binding.
            Insert(char),
            // Default bindings that have no name of their own in `--bind`.
            ToggleDown,
            ToggleUp,
            Click,
            SigStop,
        }

        fn plain(name: &str) -> Option<Kind> {
            Some(match name {
                $($pname $(| $alias)* => Kind::$p,)*
                _ => return None,
            })
        }

        const WITH_ARG: &[(Kind, &str)] = &[$((Kind::$a, $aname),)*];

        impl Kind {
            /// The value of `$FZF_ACTION`, which fzf derives from its own
            /// identifiers rather than from the names used in `--bind`.
            #[allow(unreachable_patterns)]
            pub fn name(self) -> String {
                let of = |t: Target| TARGETS.iter().find(|x| x.0 == t).map(|x| x.1);
                match self {
                    Kind::Position => "position".into(),
                    $(Kind::$p => $pname.replace('/', "-").replace("subword", "sub-word"),)*
                    $(Kind::$a => $aname.to_owned(),)*
                    Kind::Change(Target::Search) => "search".into(),
                    Kind::Change(t) => format!("change-{}", of(t).unwrap_or("")),
                    Kind::Transform(t) => of(t).map_or("transform".into(), |n| format!("transform-{n}")),
                    Kind::BgTransform(t) => of(t).map_or("bg-transform".into(), |n| format!("bg-transform-{n}")),
                    Kind::Insert(_) => "char".into(),
                    Kind::ToggleDown => "toggle-down".into(),
                    Kind::ToggleUp => "toggle-up".into(),
                    Kind::Click => "click".into(),
                    Kind::SigStop => "sig-stop".into(),
                }
            }
        }
    };
}

kinds! {
    plain {
        Ignore = "ignore",
        BeginningOfLine = "beginning-of-line",
        Abort = "abort",
        Accept = "accept",
        AcceptNonEmpty = "accept-non-empty",
        AcceptOrPrintQuery = "accept-or-print-query",
        PrintQuery = "print-query",
        RefreshPreview = "refresh-preview",
        ReplaceQuery = "replace-query",
        BackwardChar = "backward-char",
        BackwardDeleteChar = "backward-delete-char",
        BackwardDeleteCharEof = "backward-delete-char/eof",
        BackwardWord = "backward-word",
        BackwardSubword = "backward-subword",
        ClearScreen = "clear-screen",
        DeleteChar = "delete-char",
        DeleteCharEof = "delete-char/eof",
        Deselect = "deselect",
        EndOfLine = "end-of-line",
        Cancel = "cancel",
        ClearQuery = "clear-query",
        ClearSelection = "clear-selection" | "clear-multi",
        ForwardChar = "forward-char",
        ForwardWord = "forward-word",
        ForwardSubword = "forward-subword",
        Jump = "jump",
        JumpAccept = "jump-accept",
        KillLine = "kill-line",
        KillWord = "kill-word",
        KillSubword = "kill-subword",
        UnixLineDiscard = "unix-line-discard" | "line-discard",
        UnixWordRubout = "unix-word-rubout" | "word-rubout",
        Yank = "yank",
        BackwardKillWord = "backward-kill-word",
        BackwardKillSubword = "backward-kill-subword",
        ToggleIn = "toggle-in",
        ToggleOut = "toggle-out",
        ToggleAll = "toggle-all",
        ToggleSearch = "toggle-search",
        ToggleTrack = "toggle-track",
        ToggleTrackCurrent = "toggle-track-current",
        ToggleInput = "toggle-input",
        HideInput = "hide-input",
        ShowInput = "show-input",
        ToggleHeader = "toggle-header",
        ToggleWrap = "toggle-wrap",
        ToggleWrapWord = "toggle-wrap-word",
        ToggleZoom = "toggle-zoom",
        ToggleMultiLine = "toggle-multi-line",
        ToggleHscroll = "toggle-hscroll",
        ToggleRaw = "toggle-raw",
        EnableRaw = "enable-raw",
        DisableRaw = "disable-raw",
        ShowHeader = "show-header",
        HideHeader = "hide-header",
        TrackCurrent = "track-current" | "track",
        UntrackCurrent = "untrack-current",
        Select = "select",
        SelectAll = "select-all",
        DeselectAll = "deselect-all",
        Close = "close",
        Toggle = "toggle",
        Down = "down",
        DownMatch = "down-match",
        Up = "up",
        UpMatch = "up-match",
        First = "first" | "top",
        Last = "last",
        Best = "best",
        PageUp = "page-up",
        PageDown = "page-down",
        HalfPageUp = "half-page-up",
        HalfPageDown = "half-page-down",
        PrevHistory = "prev-history" | "previous-history",
        NextHistory = "next-history",
        PrevSelected = "prev-selected" | "up-selected",
        NextSelected = "next-selected" | "down-selected",
        ShowPreview = "show-preview",
        HidePreview = "hide-preview",
        TogglePreview = "toggle-preview",
        TogglePreviewWrap = "toggle-preview-wrap",
        TogglePreviewWrapWord = "toggle-preview-wrap-word",
        ToggleSort = "toggle-sort",
        OffsetUp = "offset-up",
        OffsetDown = "offset-down",
        OffsetMiddle = "offset-middle",
        PreviewTop = "preview-top",
        PreviewBottom = "preview-bottom",
        PreviewUp = "preview-up",
        PreviewDown = "preview-down",
        PreviewPageUp = "preview-page-up",
        PreviewPageDown = "preview-page-down",
        PreviewHalfPageUp = "preview-half-page-up",
        PreviewHalfPageDown = "preview-half-page-down",
        EnableSearch = "enable-search",
        DisableSearch = "disable-search",
        Wait = "wait",
        Bell = "bell",
        Exclude = "exclude",
        ExcludeMulti = "exclude-multi",
        BgCancel = "bg-cancel",
        ToggleGrep = "toggle-grep",
    }
    arg {
        Become = "become",
        ExecuteMulti = "execute-multi",
        ExecuteSilent = "execute-silent",
        Execute = "execute",
        ReloadSync = "reload-sync",
        Reload = "reload",
        Preview = "preview",
        ChangePreviewWindow = "change-preview-window",
        ChangePreview = "change-preview",
        ChangeMulti = "change-multi",
        Rebind = "rebind",
        Unbind = "unbind",
        ToggleBind = "toggle-bind",
        Position = "pos",
        Put = "put",
        Print = "print",
        Trigger = "trigger",
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Action {
    pub kind: Kind,
    /// Lists such as `change-nth(1|2)` rotate, so the argument can change.
    pub arg: RefCell<String>,
}

impl Action {
    pub fn new(kind: Kind) -> Rc<Action> {
        Action::with(kind, String::new())
    }
    pub fn with(kind: Kind, arg: String) -> Rc<Action> {
        Rc::new(Action { kind, arg: RefCell::new(arg) })
    }
    /// Takes the next of the `|`-separated choices and moves it to the back.
    pub fn next_choice(&self) -> String {
        let mut arg = self.arg.borrow_mut();
        let Some((first, rest)) = arg.split_once('|') else {
            return arg.clone();
        };
        let first = first.to_owned();
        *arg = format!("{rest}|{first}");
        first
    }
}

pub type Actions = Rc<[Rc<Action>]>;

pub fn list(kinds: &[Kind]) -> Actions {
    kinds.iter().map(|&k| Action::new(k)).collect()
}

/// Length of the action name at the start of `s` that may take an argument.
/// The order of the attempts is that of fzf's regular expression.
fn arg_action_len(s: &[u8]) -> Option<usize> {
    let starts = |s: &[u8], p: &str| s.len() >= p.len() && s[..p.len()].eq_ignore_ascii_case(p.as_bytes());
    let find = |names: &[&str]| names.iter().find(|n| starts(s, n)).map(|n| n.len());
    find(&["become", "execute-multi", "execute-silent", "execute", "reload-sync", "reload", "preview"])
        .or_else(|| {
            ["change-", "bg-transform-", "transform-"].iter().filter(|f| starts(s, f)).find_map(|f| {
                TARGETS.iter().find(|t| starts(&s[f.len()..], t.1)).map(|t| f.len() + t.1.len())
            })
        })
        .or_else(|| {
            find(&[
                "bg-transform",
                "transform",
                "change-preview-window",
                "change-preview",
                "change-multi",
                "rebind",
                "unbind",
                "toggle-bind",
                "pos",
                "put",
                "print",
                "search",
                "trigger",
            ])
        })
}

/// Bytes that stand for escaped separators in masked text.
pub const COLON: u8 = 0;
pub const COMMA: u8 = 1;
pub const PLUS: u8 = 2;

/// Blanks out action arguments so that the rest can be split at `,`, `:` and
/// `+`. The result has the same length as the input.
pub fn mask(action: &str) -> Vec<u8> {
    let mut rest = action.as_bytes();
    let mut out = Vec::with_capacity(rest.len());
    loop {
        let found = (0..rest.len())
            .filter(|&i| matches!(rest[i], b':' | b'+'))
            .find_map(|i| arg_action_len(&rest[i + 1..]).map(|n| i + 1 + n));
        let Some(end) = found else {
            out.extend_from_slice(rest);
            break;
        };
        out.extend_from_slice(&rest[..end]);
        rest = &rest[end..];
        let close = match rest.first() {
            None => break,
            Some(b':') => {
                out.resize(out.len() + rest.len(), b' ');
                break;
            }
            Some(b'(') => b')',
            Some(b'{') => b'}',
            Some(b'[') => b']',
            Some(b'<') => b'>',
            Some(&c) if b"~!@#$%^&*;/|".contains(&c) => c,
            Some(_) => continue,
        };
        let end = (1..rest.len())
            .find(|&i| rest[i] == close && matches!(rest.get(i + 1), None | Some(b'+' | b',')));
        let Some(end) = end else {
            out.extend_from_slice(rest);
            break;
        };
        out.resize(out.len() + end + 1, b' ');
        rest = &rest[end + 1..];
    }
    for (from, to) in [
        (&b",,,"[..], &[b',', COMMA, b','][..]),
        (b",:,", &[b',', COLON, b',']),
        (b"::", &[COLON, b':']),
        (b",:", &[COMMA, b':']),
        (b"+:", &[PLUS, b':']),
    ] {
        let mut i = 0;
        while i + from.len() <= out.len() {
            if &out[i..i + from.len()] == from {
                out[i..i + from.len()].copy_from_slice(to);
                i += from.len();
            } else {
                i += 1;
            }
        }
    }
    out
}

/// Parses `action+action(…)+…`.
pub fn parse(s: &str, printable_key: bool) -> Result<Vec<Rc<Action>>, String> {
    // The mask looks for names after a separator.
    let masked = mask(&format!(":{s}"));
    parse_masked(&masked[1..], s, Vec::new(), printable_key)
}

/// `previous` holds the actions already bound, for `key:+more`.
pub fn parse_masked(
    masked: &[u8],
    original: &str,
    previous: Vec<Rc<Action>>,
    printable_key: bool,
) -> Result<Vec<Rc<Action>>, String> {
    let mut actions: Vec<Rc<Action>> = Vec::new();
    let mut start = 0;
    let mut pos = 0;
    let count = masked.split(|&b| b == b'+').count();
    for (i, part) in masked.split(|&b| b == b'+').enumerate() {
        let spec = &original[start..pos + part.len()];
        pos += part.len() + 1;
        let lower = spec.to_ascii_lowercase();
        if let Some(kind) = plain(&lower) {
            actions.push(Action::new(kind));
        } else if lower == "toggle-down" {
            actions.extend([Action::new(Kind::Toggle), Action::new(Kind::Down)]);
        } else if lower == "toggle-up" {
            actions.extend([Action::new(Kind::Toggle), Action::new(Kind::Up)]);
        } else if lower == "put" {
            if !printable_key {
                return Err("unable to put non-printable character".into());
            }
            actions.push(Action::new(Kind::Put));
        } else if let Some((kind, name_len)) = with_argument(&lower) {
            let arg = if spec.as_bytes()[name_len] == b':' {
                if i + 1 < count {
                    // Everything after a colon belongs to the argument.
                    continue;
                }
                &spec[name_len + 1..]
            } else {
                &spec[name_len + 1..spec.len() - 1]
            };
            match kind {
                Kind::Unbind | Kind::Rebind | Kind::ToggleBind => {
                    keymap::parse_chords(arg, &format!("{} target required", &spec[..name_len]))?;
                }
                Kind::ChangePreviewWindow => {
                    let mut window = PreviewWindow::default();
                    for choice in arg.split('|') {
                        parse_preview_window(&mut window, choice)?;
                    }
                }
                _ => {}
            }
            // Unlike "put", which stands for the key, "put()" has nothing to add.
            let kind = if kind == Kind::Put && arg.is_empty() { Kind::Ignore } else { kind };
            actions.push(Action::with(kind, arg.to_owned()));
        } else if i == 0 && lower.is_empty() {
            actions = previous.clone();
        } else if lower == "change-multi" {
            actions.push(Action::new(Kind::ChangeMulti));
        } else {
            return Err(format!("unknown action: {spec}"));
        }
        start = pos;
    }
    Ok(actions)
}

fn with_argument(lower: &str) -> Option<(Kind, usize)> {
    if mask(&format!(":{lower}"))[1..] == *lower.as_bytes() {
        return None;
    }
    let len = lower.bytes().take_while(|b| b.is_ascii_lowercase() || *b == b'-').count();
    let name = &lower[..len];
    let target = |s: &str| TARGETS.iter().find(|t| t.1 == s).map(|t| t.0);
    let kind = if let Some(k) = WITH_ARG.iter().find(|k| k.1 == name) {
        k.0
    } else if name == "transform" {
        Kind::Transform(Target::Actions)
    } else if name == "bg-transform" {
        Kind::BgTransform(Target::Actions)
    } else if name == "search" {
        Kind::Change(Target::Search)
    } else if let Some(t) = name.strip_prefix("bg-transform-") {
        Kind::BgTransform(target(t)?)
    } else if let Some(t) = name.strip_prefix("transform-") {
        Kind::Transform(target(t)?)
    } else {
        Kind::Change(target(name.strip_prefix("change-")?).filter(|t| *t != Target::Search)?)
    };
    Some((kind, len))
}

/// Bindings that change the preview window come first, so that a preview
/// started by the same key already knows its size.
pub fn preview_window_first(actions: &[Rc<Action>]) -> Actions {
    let first = |a: &&Rc<Action>| {
        matches!(
            a.kind,
            Kind::TogglePreview | Kind::ShowPreview | Kind::HidePreview | Kind::ChangePreviewWindow
        )
    };
    actions.iter().filter(first).chain(actions.iter().filter(|a| !first(a))).cloned().collect()
}

pub fn default_bindings() -> Vec<(Trigger, Actions)> {
    let one = [
        ("ctrl-a", Kind::BeginningOfLine),
        ("ctrl-b", Kind::BackwardChar),
        ("ctrl-c", Kind::Abort),
        ("ctrl-g", Kind::Abort),
        ("ctrl-q", Kind::Abort),
        ("esc", Kind::Abort),
        ("ctrl-d", Kind::DeleteCharEof),
        ("ctrl-e", Kind::EndOfLine),
        ("ctrl-f", Kind::ForwardChar),
        ("backspace", Kind::BackwardDeleteChar),
        ("ctrl-backspace", Kind::BackwardDeleteChar),
        ("tab", Kind::ToggleDown),
        ("shift-tab", Kind::ToggleUp),
        ("ctrl-j", Kind::Down),
        ("ctrl-k", Kind::Up),
        ("ctrl-l", Kind::ClearScreen),
        ("enter", Kind::Accept),
        ("ctrl-n", Kind::DownMatch),
        ("ctrl-p", Kind::UpMatch),
        ("alt-down", Kind::DownMatch),
        ("alt-up", Kind::UpMatch),
        ("ctrl-u", Kind::UnixLineDiscard),
        ("ctrl-w", Kind::UnixWordRubout),
        ("ctrl-y", Kind::Yank),
        ("ctrl-z", Kind::SigStop),
        ("ctrl-/", Kind::ToggleWrapWord),
        ("alt-/", Kind::ToggleWrapWord),
        ("alt-z", Kind::ToggleZoom),
        ("alt-b", Kind::BackwardWord),
        ("shift-left", Kind::BackwardWord),
        ("alt-left", Kind::BackwardWord),
        ("alt-f", Kind::ForwardWord),
        ("shift-right", Kind::ForwardWord),
        ("alt-right", Kind::ForwardWord),
        ("alt-d", Kind::KillWord),
        ("alt-backspace", Kind::BackwardKillWord),
        ("up", Kind::Up),
        ("down", Kind::Down),
        ("left", Kind::BackwardChar),
        ("right", Kind::ForwardChar),
        ("home", Kind::BeginningOfLine),
        ("end", Kind::EndOfLine),
        ("delete", Kind::DeleteChar),
        ("page-up", Kind::PageUp),
        ("page-down", Kind::PageDown),
        ("shift-up", Kind::PreviewUp),
        ("shift-down", Kind::PreviewDown),
        ("left-click", Kind::Click),
        ("right-click", Kind::Toggle),
        ("shift-left-click", Kind::Toggle),
        ("shift-right-click", Kind::Toggle),
        ("scroll-up", Kind::Up),
        ("scroll-down", Kind::Down),
        ("preview-scroll-up", Kind::PreviewUp),
        ("preview-scroll-down", Kind::PreviewDown),
    ];
    let key = |name: &str| keymap::parse_chords(name, "").unwrap()[0].0;
    let mut all: Vec<_> = one.iter().map(|(name, kind)| (key(name), list(&[*kind]))).collect();
    all.push((key("shift-scroll-up"), list(&[Kind::Toggle, Kind::Up])));
    all.push((key("shift-scroll-down"), list(&[Kind::Toggle, Kind::Down])));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn show(actions: &[Rc<Action>]) -> Vec<(Kind, String)> {
        actions.iter().map(|a| (a.kind, a.arg.borrow().clone())).collect()
    }

    #[test]
    fn masks_arguments() {
        let masked = mask(":execute((f)(o)(o)(b)(a)(r))+change-query@qu@ry@+up,x:reload:hello:world");
        assert_eq!(
            std::str::from_utf8(&masked).unwrap(),
            ":execute                    +change-query       +up,x:reload            "
        );
    }

    #[test]
    fn parses_every_delimiter() {
        let a = parse("Execute@foo+bar,baz@+up+up+reload:down+down", false).unwrap();
        let want = [
            (Kind::Execute, "foo+bar,baz"),
            (Kind::Up, ""),
            (Kind::Up, ""),
            (Kind::Reload, "down+down"),
        ];
        assert_eq!(show(&a), want.map(|(k, s)| (k, s.to_owned())));
        for c in "~!@#$%^&*|;/".chars() {
            let a = parse(&format!("execute{c}foobar{c}"), false).unwrap();
            assert_eq!(show(&a), [(Kind::Execute, "foobar".to_owned())]);
        }
        assert!(parse("change-query(foobar)baz", false).is_err());
        assert!(parse("change-search(x)", false).is_err());
        assert!(parse("nope", false).unwrap_err().contains("unknown action: nope"));
        assert!(parse("change-preview-window(up|sideways)", false).is_err());
        assert!(parse("unbind()", false).unwrap_err().contains("unbind target required"));
    }

    #[test]
    fn families_and_names() {
        for (text, kind, name) in [
            ("search(x)", Kind::Change(Target::Search), "search"),
            ("change-header-lines(1)", Kind::Change(Target::HeaderLines), "change-header-lines"),
            ("change-header(1)", Kind::Change(Target::Header), "change-header"),
            ("change-with-nth(1)", Kind::Change(Target::WithNth), "change-with-nth"),
            ("change-preview-label(1)", Kind::Change(Target::PreviewLabel), "change-preview-label"),
            ("change-preview(1)", Kind::ChangePreview, "change-preview"),
            ("transform(1)", Kind::Transform(Target::Actions), "transform"),
            ("transform-search(1)", Kind::Transform(Target::Search), "transform-search"),
            ("bg-transform(1)", Kind::BgTransform(Target::Actions), "bg-transform"),
            ("bg-transform-footer(1)", Kind::BgTransform(Target::Footer), "bg-transform-footer"),
            ("change-multi", Kind::ChangeMulti, "change-multi"),
            ("clear-multi", Kind::ClearSelection, "clear-selection"),
            ("preview-top", Kind::PreviewTop, "preview-top"),
            ("delete-char/eof", Kind::DeleteCharEof, "delete-char-eof"),
        ] {
            let a = parse(text, false).unwrap();
            assert_eq!((a.len(), a[0].kind), (1, kind), "{text}");
            assert_eq!(a[0].kind.name(), name);
        }
    }

    #[test]
    fn put_needs_a_printable_key() {
        assert!(parse("put", false).is_err());
        assert_eq!(parse("put", true).unwrap()[0].kind, Kind::Put);
        assert_eq!(show(&parse("put(a)", false).unwrap()), [(Kind::Put, "a".to_owned())]);
    }

    #[test]
    fn choices_rotate() {
        let a = Action::with(Kind::ChangePreviewWindow, "a|b|c".into());
        let got: Vec<_> = (0..4).map(|_| a.next_choice()).collect();
        assert_eq!(got, ["a", "b", "c", "a"]);
        assert_eq!(Action::with(Kind::ChangePreviewWindow, "x".into()).next_choice(), "x");
    }

    #[test]
    fn preview_window_actions_move_to_the_front() {
        let a = parse("up+preview(x)+change-preview-window(up)+down+toggle-preview", false).unwrap();
        let kinds: Vec<_> = preview_window_first(&a).iter().map(|a| a.kind).collect();
        assert_eq!(
            kinds,
            [Kind::ChangePreviewWindow, Kind::TogglePreview, Kind::Up, Kind::Preview, Kind::Down]
        );
    }
}
