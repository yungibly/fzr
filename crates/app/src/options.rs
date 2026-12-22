//! Command-line options, compatible with fzf's names, syntax and defaults.
//! Ported from fzf's options.go.
use crate::actions::{self, Kind, Target};
use crate::border::Border;
use crate::history::{self, History};
use crate::keymap::{self, Event, Gesture, Keymap, Trigger};
use crate::shellwords;
use crate::text::{clusters, first_line, width};
use crate::theme::{self, Theme};
use fzr_matcher::fields::{Delimiter, Range, Template, parse_ranges};
use fzr_matcher::{Case, Criterion, Scheme};
use fzr_tui::{Code, Key};
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Size {
    pub value: f64,
    pub percent: bool,
}

impl Size {
    pub const fn percent(value: f64) -> Size {
        Size { value, percent: true }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Height {
    pub size: Size,
    pub adaptive: bool,
    /// Counted from the full height of the terminal.
    pub inverse: bool,
    index: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    Up,
    Down,
    Left,
    Right,
    /// Popup only.
    Center,
    /// Preview only: next to the input, on the list's side.
    Next,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Popup {
    pub width: Size,
    pub height: Size,
    pub position: Position,
    pub native_border: bool,
    /// Column and row for tmux, in place of the position.
    pub at: Option<[String; 2]>,
    index: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    #[default]
    Default,
    Reverse,
    ReverseList,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfoStyle {
    Default,
    Right,
    Inline,
    InlineRight,
    Hidden,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Label {
    pub text: String,
    /// 0 means centred; negative counts from the right.
    pub column: i32,
    pub bottom: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum PreviewCommand {
    #[default]
    None,
    /// The in-process previewer.
    Builtin,
    Shell(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreviewWindow {
    pub position: Position,
    pub size: Size,
    pub scroll: String,
    pub hidden: bool,
    pub wrap: bool,
    pub wrap_word: bool,
    pub cycle: bool,
    pub follow: bool,
    pub info: bool,
    pub border: Border,
    pub header_lines: usize,
    pub threshold: i32,
    pub alternative: Option<Box<PreviewWindow>>,
    /// What `default` resets the border to; `--style` changes it.
    pub default_border: Border,
}

impl Default for PreviewWindow {
    fn default() -> Self {
        PreviewWindow {
            position: Position::Right,
            size: Size::percent(50.0),
            scroll: String::new(),
            hidden: false,
            wrap: false,
            wrap_word: false,
            cycle: false,
            follow: false,
            info: true,
            border: Border::Rounded,
            header_lines: 0,
            threshold: 0,
            alternative: None,
            default_border: Border::Rounded,
        }
    }
}

impl PreviewWindow {
    pub fn visible(&self) -> bool {
        self.size.value > 0.0 || self.alternative.as_ref().is_some_and(|a| a.size.value > 0.0)
    }
    pub fn above_or_below(&self) -> bool {
        self.size.value > 0.0 && matches!(self.position, Position::Up | Position::Down | Position::Next)
    }
    /// The border with `line` resolved to the side facing the list.
    pub fn border(&self, layout: Layout) -> Border {
        if self.border != Border::Line {
            return self.border;
        }
        match self.position {
            Position::Up => Border::Bottom,
            Position::Down => Border::Top,
            Position::Left => Border::Right,
            Position::Next if layout == Layout::Reverse => Border::Bottom,
            Position::Next => Border::Top,
            _ => Border::Left,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Walker {
    pub files: bool,
    pub dirs: bool,
    pub hidden: bool,
    pub follow: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grep {
    pub regex: bool,
    pub word: bool,
    pub max_per_file: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    Help,
    Version,
    Bash,
    Zsh,
    Fish,
}

pub type Quad = [Size; 4];

#[derive(Clone, Debug)]
pub struct Options {
    /// Print something and exit.
    pub script: Option<Script>,
    pub popup: Option<Popup>,
    /// The finder in the popup reads nothing, even if there is an input. Vim
    /// cannot start us without one.
    pub force_tty_in: bool,
    /// The terminal in place of `/dev/tty`. Empty for the one on stderr.
    pub tty: Option<PathBuf>,

    pub exact: bool,
    pub extended: bool,
    pub case: Case,
    pub literal: bool,
    pub algo_v1: bool,
    pub scheme: Option<Scheme>,
    pub tiebreak: Option<Vec<Criterion>>,
    pub nth: Vec<Range>,
    /// Compiled, and as written for `$FZF_WITH_NTH`.
    pub with_nth: Option<(Template, String)>,
    pub accept_nth: Option<Template>,
    pub delimiter: Delimiter,
    pub sort: bool,
    pub tac: bool,
    pub tail: u32,
    pub track: bool,
    pub id_nth: Vec<Range>,
    pub raw: bool,
    pub disabled: bool,
    pub threads: usize,

    pub read0: bool,
    pub ansi: bool,
    pub sync: bool,
    pub walker: Walker,
    pub walker_root: Vec<PathBuf>,
    pub walker_skip: Vec<String>,
    pub ignore_files: bool,
    pub cache: bool,
    pub grep: Option<Grep>,

    pub multi: usize,
    pub mouse: bool,
    pub height: Height,
    /// Negative while it still has to grow with the rest of the layout.
    pub min_height: i32,
    pub clear: bool,
    pub layout: Layout,
    pub cycle: bool,
    pub wrap: bool,
    pub wrap_word: bool,
    pub wrap_sign: Option<String>,
    pub preview_wrap_sign: Option<String>,
    pub multi_line: bool,
    pub highlight_line: bool,
    pub keep_right: bool,
    pub hscroll: bool,
    pub hscroll_off: i32,
    pub scroll_off: i32,
    pub freeze_left: i32,
    pub freeze_right: i32,
    pub filepath_word: bool,
    pub no_input: bool,
    pub info: InfoStyle,
    pub info_prefix: String,
    pub info_command: String,
    pub ghost: String,
    pub separator: Option<String>,
    pub spinner: Option<String>,
    pub scrollbar: Option<String>,
    pub ellipsis: Option<String>,
    pub gap: i32,
    pub gap_line: Option<String>,
    pub jump_labels: String,
    pub prompt: String,
    pub gutter: Option<String>,
    pub gutter_raw: Option<String>,
    pub pointer: Option<String>,
    pub marker: Option<String>,
    pub marker_multi: Option<[String; 3]>,
    pub header: Vec<String>,
    pub header_lines: usize,
    pub header_first: bool,
    pub footer: Vec<String>,
    pub margin: Quad,
    pub padding: Quad,
    pub border: Border,
    /// Whether `border` was asked for.
    pub has_border: bool,
    pub list_border: Border,
    pub input_border: Border,
    pub header_border: Border,
    pub header_lines_border: Border,
    pub footer_border: Border,
    default_border: Border,
    pub border_label: Label,
    pub list_label: Label,
    pub input_label: Label,
    pub header_label: Label,
    pub footer_label: Label,
    pub preview_label: Label,
    pub unicode: bool,
    /// Characters of ambiguous width take two columns.
    pub ambidouble: bool,
    pub tabstop: usize,
    pub theme: Theme,
    pub base_theme: Option<Theme>,
    pub black: bool,
    pub bold: bool,

    pub preview: PreviewCommand,
    pub preview_window: PreviewWindow,

    pub query: String,
    pub select_1: bool,
    pub exit_0: bool,
    pub filter: Option<String>,
    pub print_query: bool,
    pub print0: bool,
    pub expect: Vec<(Trigger, String)>,
    pub keymap: Keymap,
    /// Some key is bound to `toggle-sort`, so the info line shows the state.
    pub toggle_sort: bool,
    pub history: Option<History>,
    history_size: Option<usize>,
    pub with_shell: String,
}

impl Default for Options {
    fn default() -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        Options {
            script: None,
            popup: None,
            force_tty_in: false,
            tty: None,
            exact: false,
            extended: true,
            case: Case::Smart,
            literal: false,
            algo_v1: false,
            scheme: None,
            tiebreak: None,
            nth: Vec::new(),
            with_nth: None,
            accept_nth: None,
            delimiter: Delimiter::default(),
            sort: true,
            tac: false,
            tail: 0,
            track: false,
            id_nth: Vec::new(),
            raw: false,
            disabled: false,
            threads: 0,
            read0: false,
            ansi: false,
            sync: false,
            walker: Walker { files: true, dirs: false, hidden: true, follow: true },
            walker_root: vec![PathBuf::from(".")],
            walker_skip: vec![".git".into(), "node_modules".into()],
            ignore_files: true,
            cache: true,
            grep: None,
            multi: 0,
            mouse: true,
            height: Height::default(),
            min_height: -10,
            clear: true,
            layout: Layout::Default,
            cycle: false,
            wrap: false,
            wrap_word: false,
            wrap_sign: None,
            preview_wrap_sign: None,
            multi_line: true,
            highlight_line: false,
            keep_right: false,
            hscroll: true,
            hscroll_off: 10,
            scroll_off: 3,
            freeze_left: 0,
            freeze_right: 0,
            filepath_word: false,
            no_input: false,
            info: InfoStyle::Default,
            info_prefix: String::new(),
            info_command: String::new(),
            ghost: String::new(),
            separator: None,
            spinner: None,
            scrollbar: None,
            ellipsis: None,
            gap: 0,
            gap_line: None,
            jump_labels: "asdfghjklqwertyuiopzxcvbnm1234567890ASDFGHJKLQWERTYUIOPZXCVBNM`~;:,<.>/?'\"!@#$%^&*()[{]}-_=+"
                .into(),
            prompt: "> ".into(),
            gutter: None,
            gutter_raw: None,
            pointer: None,
            marker: None,
            marker_multi: None,
            header: Vec::new(),
            header_lines: 0,
            header_first: false,
            footer: Vec::new(),
            margin: Quad::default(),
            padding: Quad::default(),
            border: Border::Undefined,
            has_border: false,
            list_border: Border::Undefined,
            input_border: Border::Undefined,
            header_border: Border::Undefined,
            header_lines_border: Border::Undefined,
            footer_border: Border::Undefined,
            default_border: Border::Rounded,
            border_label: Label::default(),
            list_label: Label::default(),
            input_label: Label::default(),
            header_label: Label::default(),
            footer_label: Label::default(),
            preview_label: Label::default(),
            unicode: true,
            ambidouble: std::env::var_os("RUNEWIDTH_EASTASIAN").is_some_and(|v| v == "1"),
            tabstop: 8,
            theme: if no_color { Theme::no_color() } else { Theme::empty() },
            base_theme: no_color.then(Theme::no_color),
            black: false,
            bold: true,
            preview: PreviewCommand::None,
            preview_window: PreviewWindow::default(),
            query: String::new(),
            select_1: false,
            exit_0: false,
            filter: None,
            print_query: false,
            print0: false,
            expect: Vec::new(),
            keymap: Keymap::default(),
            toggle_sort: false,
            history: None,
            history_size: None,
            with_shell: String::new(),
        }
    }
}

fn int(s: &str) -> Result<i64, String> {
    s.parse().map_err(|_| format!("not a valid integer: {s}"))
}

fn parse_size(s: &str, max_percent: f64, label: &str) -> Result<Size, String> {
    let (value, percent) = match s.strip_suffix('%') {
        Some(n) => (n.parse().map_err(|_| format!("not a valid number: {n}"))?, true),
        None if s.contains('.') => return Err(format!("{label} (without %) must be a non-negative integer")),
        None => (int(s)? as f64, false),
    };
    if value < 0.0 {
        return Err(format!("{label} must be non-negative"));
    }
    if percent && value > max_percent {
        return Err(format!("{label} too large (max: {max_percent}%)"));
    }
    Ok(Size { value, percent })
}

fn parse_height(s: &str, index: usize) -> Result<Height, String> {
    let (adaptive, s) = s.strip_prefix('~').map_or((false, s), |s| (true, s));
    let (inverse, s) = s.strip_prefix('-').map_or((false, s), |s| (true, s));
    Ok(Height { size: parse_size(s, 100.0, "height")?, adaptive, inverse, index })
}

/// One size for all sides, or `TB,RL`, or `T,RL,B`, or `T,R,B,L`.
fn parse_margin(label: &str, s: &str) -> Result<Quad, String> {
    let sizes: Vec<Size> = s.split(',').map(|s| parse_size(s, 49.0, label)).collect::<Result<_, _>>()?;
    Ok(match sizes[..] {
        [a] => [a, a, a, a],
        [tb, rl] => [tb, rl, tb, rl],
        [t, rl, b] => [t, rl, b, rl],
        [t, r, b, l] => [t, r, b, l],
        _ => return Err(format!("invalid {label}: {s}")),
    })
}

fn parse_info(s: &str) -> Result<(InfoStyle, String), String> {
    let one_line = |s: &str| s.replace('\n', " ");
    Ok(match s {
        "default" => (InfoStyle::Default, String::new()),
        "right" => (InfoStyle::Right, String::new()),
        "inline" => (InfoStyle::Inline, " < ".into()),
        "inline-right" => (InfoStyle::InlineRight, String::new()),
        "hidden" => (InfoStyle::Hidden, String::new()),
        _ => match (s.strip_prefix("inline:"), s.strip_prefix("inline-right:")) {
            (Some(prefix), _) => (InfoStyle::Inline, one_line(prefix)),
            (_, Some(prefix)) => (InfoStyle::InlineRight, one_line(prefix)),
            _ => {
                return Err("invalid info style (expected: default|right|hidden|inline[-right][:PREFIX])".into());
            }
        },
    })
}

fn parse_scheme(s: &str) -> Result<Scheme, String> {
    match s.to_lowercase().as_str() {
        "default" => Ok(Scheme::Default),
        "path" => Ok(Scheme::Path),
        "history" => Ok(Scheme::History),
        s => Err(format!("invalid scoring scheme: {s} (expected: default|path|history)")),
    }
}

pub fn default_tiebreak(scheme: Scheme) -> Vec<Criterion> {
    match scheme {
        Scheme::Default => vec![Criterion::Length],
        Scheme::Path => vec![Criterion::Pathname, Criterion::Length],
        Scheme::History => vec![],
    }
}

fn parse_tiebreak(s: &str) -> Result<Vec<Criterion>, String> {
    let mut list = Vec::new();
    let mut index = false;
    for name in s.to_lowercase().split(',') {
        let c = match name {
            "index" => None,
            "chunk" => Some(Criterion::Chunk),
            "pathname" => Some(Criterion::Pathname),
            "length" => Some(Criterion::Length),
            "begin" => Some(Criterion::Begin),
            "end" => Some(Criterion::End),
            _ => return Err(format!("invalid sort criterion: {name}")),
        };
        if c.map_or(index, |c| list.contains(&c)) {
            return Err(format!("duplicate sort criteria: {name}"));
        }
        if index {
            return Err("index should be the last criterion".into());
        }
        match c {
            Some(c) => list.push(c),
            None => index = true,
        }
    }
    if list.len() > 3 {
        return Err(format!("at most 3 tiebreaks are allowed: {s}"));
    }
    Ok(list)
}

fn parse_walker(s: &str) -> Result<Walker, String> {
    let mut w = Walker { files: false, dirs: false, hidden: false, follow: false };
    for name in s.to_lowercase().split(',') {
        match name {
            "file" => w.files = true,
            "dir" => w.dirs = true,
            "hidden" => w.hidden = true,
            "follow" => w.follow = true,
            "" => {}
            _ => return Err(format!("invalid walker option: {name}")),
        }
    }
    if !w.files && !w.dirs {
        return Err("at least one of 'file' or 'dir' should be specified".into());
    }
    Ok(w)
}

fn parse_grep(s: &str) -> Result<Grep, String> {
    let mut g = Grep::default();
    for name in s.split(',') {
        match name.split_once('=') {
            None if name == "regex" => g.regex = true,
            None if name == "word" => g.word = true,
            Some(("max", n)) => match n.parse() {
                Ok(n) if n > 0 => g.max_per_file = Some(n),
                _ => return Err("--grep: max must be a positive integer".into()),
            },
            _ => return Err(format!("invalid grep option: {name} (expected: [regex][,word][,max=N])")),
        }
    }
    Ok(g)
}

/// Splits at runs of `,` and `:`, as fzf's `[,:]+` does.
fn split_runs(s: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut start = 0;
    let mut in_run = false;
    for (i, b) in s.bytes().enumerate() {
        let sep = matches!(b, b',' | b':');
        if sep && !in_run {
            out.push(&s[start..i]);
        }
        if sep {
            start = i + 1;
        }
        in_run = sep;
    }
    out.push(&s[start..]);
    out
}

fn parse_label_position(label: &mut Label, s: &str) -> Result<(), String> {
    label.column = 0;
    label.bottom = false;
    for token in split_runs(&s.to_lowercase()) {
        match token {
            "center" => label.column = 0,
            "bottom" => label.bottom = true,
            "top" => label.bottom = false,
            n => label.column = int(n)? as i32,
        }
    }
    Ok(())
}

pub fn parse_popup(s: Option<&str>, index: usize) -> Result<Popup, String> {
    let half = Size::percent(50.0);
    let full = Size::percent(100.0);
    let mut popup =
        Popup { width: half, height: half, position: Position::Center, native_border: false, at: None, index };
    let Some(s) = s else { return Ok(popup) };
    let invalid = || {
        format!(
            "invalid popup option: {s} (expected: [center|top|bottom|left|right][,SIZE[%]][,SIZE[%]][,border-native])"
        )
    };
    let mut tokens = split_runs(s);
    if tokens.len() > 4 {
        return Err(invalid());
    }
    if let Some(i) = tokens.iter().position(|t| *t == "border-native") {
        tokens.remove(i);
        popup.native_border = true;
    }
    popup.position = match tokens.first().copied().unwrap_or_default() {
        "top" | "up" => Position::Up,
        "bottom" | "down" => Position::Down,
        "left" => Position::Left,
        "right" => Position::Right,
        "center" => Position::Center,
        _ => {
            tokens.insert(0, "center");
            Position::Center
        }
    };
    match popup.position {
        Position::Up | Position::Down => popup.width = full,
        Position::Left | Position::Right => popup.height = full,
        _ => {}
    }
    let size = |t| parse_size(t, 100.0, "size").map_err(|_| invalid());
    match tokens[1..] {
        [] => {}
        [a] => match (popup.position, size(a)?) {
            (Position::Up | Position::Down, a) => popup.height = a,
            (Position::Left | Position::Right, a) => popup.width = a,
            (_, a) => (popup.width, popup.height) = (a, a),
        },
        [w, h] => (popup.width, popup.height) = (size(w)?, size(h)?),
        // fzf forgets about the sizes then.
        [w, ..] => _ = size(w)?,
    }
    Ok(popup)
}

/// Matches `^(\+{(-?[0-9]+|n)})?([+-][0-9]+)*(-?/[1-9][0-9]*)?$`.
fn is_scroll_offset(s: &str) -> bool {
    let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    let mut s = s;
    if let Some(rest) = s.strip_prefix("+{") {
        let Some((field, rest)) = rest.split_once('}') else { return false };
        let number = field.strip_prefix('-').unwrap_or(field);
        if field != "n" && (number.is_empty() || digits(number) != number.len()) {
            return false;
        }
        s = rest;
    }
    while s.starts_with(['+', '-']) && digits(&s[1..]) > 0 {
        s = &s[1 + digits(&s[1..])..];
    }
    let s = match s.strip_prefix("-/").or(s.strip_prefix('/')) {
        Some(denominator) if !denominator.starts_with('0') && !denominator.is_empty() => {
            &denominator[digits(denominator)..]
        }
        Some(_) => return false,
        None => s,
    };
    s.is_empty()
}

/// Applies one `--preview-window` value on top of what `w` already holds.
pub fn parse_preview_window(w: &mut PreviewWindow, input: &str) -> Result<(), String> {
    let mut alternative = None;
    let mut rest = input.trim_start_matches([',', ':']);
    while !rest.is_empty() {
        // `<SIZE(LAYOUT)`: the layout to use below that size.
        let threshold = rest.strip_prefix('<').and_then(|s| {
            let n = s.bytes().take_while(u8::is_ascii_digit).count();
            let inner = s[n..].strip_prefix('(').filter(|_| n > 0 && !s.starts_with('0'))?;
            let end = inner.find([')', '<']).filter(|&e| e > 0 && inner.as_bytes()[e] == b')')?;
            Some((&s[..n], &inner[..end], &inner[end + 1..]))
        });
        if let Some((size, layout, after)) = threshold {
            w.threshold = int(size)? as i32;
            alternative = Some(layout);
            rest = after.trim_start_matches([',', ':']);
            continue;
        }
        let end = rest.find([',', ':']).unwrap_or(rest.len());
        let token = &rest[..end];
        rest = rest[end..].trim_start_matches([',', ':']);
        match token {
            "default" => {
                let border = w.default_border;
                *w = PreviewWindow { border, default_border: border, ..PreviewWindow::default() };
            }
            "hidden" => w.hidden = true,
            "nohidden" => w.hidden = false,
            "wrap" | "wrap-word" => (w.wrap, w.wrap_word) = (true, token == "wrap-word"),
            "nowrap" => (w.wrap, w.wrap_word) = (false, false),
            "cycle" => w.cycle = true,
            "nocycle" => w.cycle = false,
            "up" | "top" => w.position = Position::Up,
            "down" | "bottom" => w.position = Position::Down,
            "left" => w.position = Position::Left,
            "right" => w.position = Position::Right,
            "next" => w.position = Position::Next,
            "rounded" | "border" => w.border = Border::Rounded,
            "sharp" => w.border = Border::Sharp,
            "noborder" => w.border = Border::None,
            "border-up" => w.border = Border::Top,
            "border-down" => w.border = Border::Bottom,
            "follow" => w.follow = true,
            "nofollow" => w.follow = false,
            "info" => w.info = true,
            "noinfo" => w.info = false,
            _ => {
                let invalid = || format!("invalid preview window option: {token}");
                if let Some(style) = token.strip_prefix("border-").filter(|s| *s != "inline") {
                    w.border = Border::parse(style).map_err(|_| invalid())?;
                } else if let Some(n) = token.strip_prefix('~') {
                    let canonical = n == "0" || !n.starts_with('0');
                    let digits = !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
                    w.header_lines = n.parse().ok().filter(|_| canonical && digits).ok_or_else(invalid)?;
                } else if token.trim_end_matches('%').bytes().all(|b| b.is_ascii_digit())
                    && !token.ends_with("%%")
                    && token.starts_with(|c: char| c.is_ascii_digit())
                {
                    w.size = parse_size(token, 99.0, "window size")?;
                } else if is_scroll_offset(token) {
                    w.scroll = token.to_owned();
                } else {
                    return Err(invalid());
                }
            }
        }
    }
    if let Some(layout) = alternative {
        let mut alt = PreviewWindow { hidden: false, alternative: None, ..w.clone() };
        parse_preview_window(&mut alt, layout)?;
        w.alternative = Some(Box::new(alt));
    }
    Ok(())
}

fn parse_marker_multi(s: &str) -> Result<[String; 3], String> {
    let total = width(s);
    if s.is_empty() {
        return Ok(Default::default());
    }
    if total != 3 && total != 6 {
        return Err(format!("invalid total marker width: {total} (expected: 0, 3 or 6)"));
    }
    let mut out: [String; 3] = Default::default();
    let mut i = 0;
    for c in clusters(s) {
        out[i].push_str(c.text);
        if width(&out[i]) >= total / 3 {
            i += 1;
        }
        if i == 3 {
            break;
        }
    }
    Ok(out)
}

pub fn lines(s: &str) -> Vec<String> {
    s.strip_suffix('\n').unwrap_or(s).split('\n').map(str::to_owned).collect()
}

/// The arguments still to be read, and the `=VALUE` part of the current one.
struct Args<'a> {
    list: &'a [OsString],
    next: usize,
    value: Option<OsString>,
}

impl Args<'_> {
    fn peek(&self) -> Option<&OsStr> {
        self.list.get(self.next).map(|s| s.as_os_str())
    }
    fn required_os(&mut self, message: &str) -> Result<OsString, String> {
        if let Some(v) = self.value.take() {
            return Ok(v);
        }
        self.next += 1;
        self.list.get(self.next - 1).cloned().ok_or_else(|| message.to_owned())
    }
    fn required(&mut self, message: &str) -> Result<String, String> {
        self.required_os(message).map(|s| s.to_string_lossy().into_owned())
    }
    fn optional(&mut self) -> Option<String> {
        let option = |s: &OsStr| matches!(s.as_encoded_bytes().first(), Some(b'-' | b'+'));
        if self.value.is_none() && self.peek().is_none_or(option) {
            return None;
        }
        self.required("").ok()
    }
    fn number(&mut self, message: &str) -> Result<i64, String> {
        int(&self.required(message)?).map_err(|_| message.to_owned())
    }
    fn optional_number(&mut self, default: i64) -> Result<i64, String> {
        let digit = |s: &OsStr| s.as_encoded_bytes().first().is_some_and(u8::is_ascii_digit);
        if self.value.is_none() && !self.peek().is_some_and(digit) {
            return Ok(default);
        }
        int(&self.required("")?)
    }
}

pub const MAX_MULTI: usize = i32::MAX as usize;

impl Options {
    fn border_arg(&self, args: &mut Args) -> Result<Border, String> {
        args.optional().map_or(Ok(self.default_border), |s| Border::parse(&s))
    }

    /// Applies options in order; later ones win. `position` counts across
    /// calls, because `--height` and `--popup` override each other.
    pub fn apply(&mut self, list: &[OsString], position: &mut usize) -> Result<(), String> {
        let mut a = Args { list, next: 0, value: None };
        while let Some(arg) = a.peek() {
            let index = *position + a.next;
            let mut arg = arg.to_string_lossy().into_owned();
            a.next += 1;
            a.value = None;
            if arg.starts_with("--") {
                let raw = a.list[a.next - 1].as_encoded_bytes();
                if let Some(eq) = raw.iter().position(|&b| b == b'=') {
                    // SAFETY: both halves of an OsStr split at ASCII are valid.
                    let value = unsafe { OsStr::from_encoded_bytes_unchecked(&raw[eq + 1..]) };
                    a.value = Some(value.to_owned());
                    arg = String::from_utf8_lossy(&raw[..eq]).into_owned();
                }
            }
            self.apply_one(&arg, &mut a, index)?;
            if let Some(v) = a.value {
                return Err(format!("unexpected value for {arg}: {}", v.to_string_lossy()));
            }
        }
        *position += list.len();
        if self.jump_labels.is_empty() {
            return Err("empty jump labels".into());
        }
        Ok(())
    }

    fn apply_one(&mut self, arg: &str, a: &mut Args, index: usize) -> Result<(), String> {
        let label_pos = "label position required (positive or negative integer or 'center')";
        match arg {
            "-h" | "--help" => self.script = Some(Script::Help),
            "--version" => self.script = Some(Script::Version),
            "--bash" => self.script = Some(Script::Bash),
            "--zsh" => self.script = Some(Script::Zsh),
            "--fish" => self.script = Some(Script::Fish),
            "--tmux" | "--popup" => self.popup = Some(parse_popup(a.optional().as_deref(), index)?),
            "--no-tmux" | "--no-popup" => self.popup = None,

            "-x" | "--extended" => self.extended = true,
            "+x" | "--no-extended" => self.extended = false,
            "-e" | "--exact" => self.exact = true,
            "+e" | "--no-exact" => self.exact = false,
            "--extended-exact" => (self.exact, self.extended) = (true, true),
            "-q" | "--query" => self.query = a.required("query string required")?,
            "-f" | "--filter" => self.filter = Some(a.required("query string required")?),
            "--literal" => self.literal = true,
            "--no-literal" => self.literal = false,
            "--algo" => {
                self.algo_v1 = match a.required("algorithm required (v1|v2)")?.as_str() {
                    "v1" => true,
                    "v2" => false,
                    _ => return Err("invalid algorithm (expected: v1 or v2)".into()),
                }
            }
            "--scheme" => {
                let s = parse_scheme(&a.required("scoring scheme required (default|path|history)")?)?;
                self.scheme = Some(s);
                self.tiebreak = Some(default_tiebreak(s));
            }
            "--expect" => {
                for (key, name) in keymap::parse_chords(&a.required("key names required")?, "key names required")? {
                    self.expect.retain(|e| e.0 != key);
                    self.expect.push((key, name));
                }
            }
            "--no-expect" => self.expect.clear(),
            "--enabled" | "--no-phony" => self.disabled = false,
            "--disabled" | "--phony" => self.disabled = true,
            "--no-input" => self.no_input = true,
            "--tiebreak" => self.tiebreak = Some(parse_tiebreak(&a.required("sort criterion required")?)?),
            "--bind" => self.keymap.bind(&a.required("bind expression required")?)?,
            "--color" => match a.optional().filter(|s| !s.is_empty()) {
                None => self.theme = Theme::empty(),
                Some(spec) => {
                    if let Some(base) = theme::parse(&mut self.theme, &spec)? {
                        self.base_theme = Some(base);
                    }
                }
            },
            "+c" | "--no-color" => {
                self.theme = Theme::no_color();
                self.base_theme = Some(Theme::no_color());
            }
            "+2" | "--no-256" => self.theme = Theme::base16(),
            "--black" => self.black = true,
            "--no-black" => self.black = false,
            "--bold" => self.bold = true,
            "--no-bold" => self.bold = false,
            "--toggle-sort" => {
                let keys = keymap::parse_chords(&a.required("key name required")?, "key name required")?;
                let [(key, _)] = &keys[..] else { return Err("multiple keys specified".into()) };
                self.keymap.0.insert(*key, actions::list(&[Kind::ToggleSort]));
            }
            "-d" | "--delimiter" => self.delimiter = Delimiter::parse(&a.required("delimiter required")?),
            "-n" | "--nth" => self.nth = parse_ranges(&a.required("nth expression required")?)?,
            "--with-nth" => {
                let source = a.required("nth expression required")?;
                self.with_nth = Some((Template::parse(&source)?, source));
            }
            "--accept-nth" => self.accept_nth = Some(Template::parse(&a.required("nth expression required")?)?),
            "--freeze-left" => self.freeze_left = fields(a)?,
            "--freeze-right" => self.freeze_right = fields(a)?,
            "-s" | "--sort" => self.sort = a.optional_number(1)? > 0,
            "+s" | "--no-sort" => self.sort = false,
            "--raw" => self.raw = true,
            "--no-raw" => self.raw = false,
            "--track" => self.track = true,
            "--no-track" => self.track = false,
            "--id-nth" => self.id_nth = parse_ranges(&a.required("nth expression required")?)?,
            "--no-id-nth" => self.id_nth.clear(),
            "--tac" => self.tac = true,
            "--no-tac" => self.tac = false,
            "--tail" => {
                let n = a.number("number of items to keep required")?;
                let positive = u32::try_from(n.min(u32::MAX as i64)).ok().filter(|n| *n > 0);
                self.tail = positive.ok_or("number of items to keep must be a positive integer")?;
            }
            "--no-tail" => self.tail = 0,
            "--smart-case" => self.case = Case::Smart,
            "-i" | "--ignore-case" => self.case = Case::Ignore,
            "+i" | "--no-ignore-case" => self.case = Case::Respect,
            "-m" | "--multi" => self.multi = a.optional_number(MAX_MULTI as i64)?.max(0) as usize,
            "+m" | "--no-multi" => self.multi = 0,
            "--threads" => {
                let n = a.number("number of threads required")?;
                self.threads = usize::try_from(n).map_err(|_| "--threads must be a positive integer")?;
            }

            "--ansi" => self.ansi = true,
            "--no-ansi" => self.ansi = false,
            "--read0" => self.read0 = true,
            "--no-read0" => self.read0 = false,
            "--sync" => self.sync = true,
            "--no-sync" | "--async" => self.sync = false,
            "--walker" => {
                self.walker = parse_walker(&a.required("walker options required [file][,dir][,follow][,hidden]")?)?
            }
            "--walker-root" => {
                let mut roots: Vec<PathBuf> = a.value.take().map(PathBuf::from).into_iter().collect();
                while let Some(dir) = a.peek().map(PathBuf::from).filter(|p| p.is_dir()) {
                    roots.push(dir);
                    a.next += 1;
                }
                if roots.is_empty() {
                    return Err("no directory specified".into());
                }
                self.walker_root = roots;
            }
            "--walker-skip" => {
                let names = a.required("directory names to ignore required")?;
                self.walker_skip = names.split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect();
            }
            "--ignore" => self.ignore_files = true,
            "--no-ignore" => self.ignore_files = false,
            "--cache" => self.cache = true,
            "--no-cache" => self.cache = false,
            "--grep" => self.grep = Some(a.optional().map_or(Ok(Grep::default()), |s| parse_grep(&s))?),
            "--no-grep" => self.grep = None,

            "--mouse" => self.mouse = true,
            "--no-mouse" => self.mouse = false,
            "--layout" => {
                self.layout = match a.required("layout required (default / reverse / reverse-list)")?.as_str() {
                    "default" => Layout::Default,
                    "reverse" => Layout::Reverse,
                    "reverse-list" => Layout::ReverseList,
                    _ => return Err("invalid layout (expected: default / reverse / reverse-list)".into()),
                }
            }
            "--reverse" => self.layout = Layout::Reverse,
            "--no-reverse" => self.layout = Layout::Default,
            "--cycle" => self.cycle = true,
            "--no-cycle" => self.cycle = false,
            "--highlight-line" => self.highlight_line = true,
            "--no-highlight-line" => self.highlight_line = false,
            "--wrap" => match a.optional().as_deref() {
                None => self.wrap = true,
                Some("char") => (self.wrap, self.wrap_word) = (true, false),
                Some("word") => (self.wrap, self.wrap_word) = (true, true),
                Some(s) => return Err(format!("invalid wrap mode: {s} (expected: char or word)")),
            },
            "--no-wrap" => (self.wrap, self.wrap_word) = (false, false),
            "--wrap-word" => (self.wrap, self.wrap_word) = (true, true),
            "--no-wrap-word" => self.wrap_word = false,
            "--wrap-sign" => self.wrap_sign = Some(a.required("wrap sign required")?),
            "--multi-line" => self.multi_line = true,
            "--no-multi-line" => self.multi_line = false,
            "--keep-right" => self.keep_right = true,
            "--no-keep-right" => self.keep_right = false,
            "--hscroll" => self.hscroll = true,
            "--no-hscroll" => self.hscroll = false,
            "--hscroll-off" => {
                self.hscroll_off = non_negative(a.number("hscroll offset required")?, "hscroll offset")?
            }
            "--scroll-off" => self.scroll_off = non_negative(a.number("scroll offset required")?, "scroll offset")?,
            "--filepath-word" => self.filepath_word = true,
            "--no-filepath-word" => self.filepath_word = false,
            "--info" => (self.info, self.info_prefix) = parse_info(&a.required("info style required")?)?,
            "--no-info" => self.info = InfoStyle::Hidden,
            "--inline-info" => (self.info, self.info_prefix) = (InfoStyle::Inline, " < ".into()),
            "--no-inline-info" => self.info = InfoStyle::Default,
            "--info-command" => self.info_command = a.required("info command required")?,
            "--no-info-command" => self.info_command.clear(),
            "--spinner" => self.spinner = Some(first_line(&a.required("spinner characters required")?).into()),
            "--no-spinner" => self.spinner = Some(String::new()),
            "--separator" => self.separator = Some(a.required("separator character required")?),
            "--no-separator" => self.separator = Some(String::new()),
            "--ghost" => self.ghost = a.required("ghost text required")?,
            "--scrollbar" => self.scrollbar = a.optional(),
            "--no-scrollbar" => self.scrollbar = Some(String::new()),
            "--jump-labels" => {
                self.jump_labels = a.required("label characters required")?;
                if !self.jump_labels.bytes().all(|b| (32..=126).contains(&b)) {
                    return Err("non-ascii jump labels are not allowed".into());
                }
            }
            "--prompt" => self.prompt = a.required("prompt string required")?,
            "--gutter" => self.gutter = Some(first_line(&a.required("gutter character required")?).into()),
            "--gutter-raw" => {
                self.gutter_raw = Some(first_line(&a.required("gutter character for raw mode required")?).into())
            }
            "--pointer" => self.pointer = Some(first_line(&a.required("pointer sign required")?).into()),
            "--marker" => self.marker = Some(first_line(&a.required("marker sign required")?).into()),
            "--marker-multi-line" => {
                let s = a.required("marker sign for multi-line entries required")?;
                self.marker_multi = Some(parse_marker_multi(first_line(&s))?);
            }
            "--ellipsis" => self.ellipsis = Some(first_line(&a.required("ellipsis string required")?).into()),
            "--header" => self.header = lines(&a.required("header string required")?),
            "--no-header" => self.header.clear(),
            "--header-lines" => {
                let n = a.number("number of header lines required")?;
                self.header_lines =
                    usize::try_from(n).map_err(|_| "header lines must be a non-negative integer")?;
            }
            "--no-header-lines" => self.header_lines = 0,
            "--header-first" => self.header_first = true,
            "--no-header-first" => self.header_first = false,
            "--footer" => self.footer = lines(&a.required("footer string required")?),
            "--no-footer" => self.footer.clear(),
            "--gap" => self.gap = a.optional_number(1)? as i32,
            "--no-gap" => self.gap = 0,
            "--gap-line" => self.gap_line = a.optional(),
            "--no-gap-line" => self.gap_line = Some(String::new()),
            "--tabstop" => {
                let n = a.number("tab stop required")?;
                let positive = usize::try_from(n).ok().filter(|n| *n > 0);
                self.tabstop = positive.ok_or("tab stop must be a positive integer")?;
            }
            "--unicode" => self.unicode = true,
            "--no-unicode" => self.unicode = false,
            "--clear" => self.clear = true,
            "--no-clear" => self.clear = false,

            "--preview" => {
                self.preview = match a.optional() {
                    None => PreviewCommand::Builtin,
                    Some(s) if s == "builtin" => PreviewCommand::Builtin,
                    Some(s) if s.is_empty() => PreviewCommand::None,
                    Some(s) => PreviewCommand::Shell(s),
                }
            }
            "--no-preview" => self.preview = PreviewCommand::None,
            "--preview-window" => {
                let s = a.required("preview window layout required: [up|down|left|right|next][,SIZE[%]][,border-STYLE][,wrap][,cycle][,hidden][,+SCROLL[OFFSETS][/DENOM]][,~HEADER_LINES][,default]")?;
                parse_preview_window(&mut self.preview_window, &s)?;
            }
            "--preview-border" => self.preview_window.border = self.border_arg(a)?,
            "--no-preview-border" => self.preview_window.border = Border::None,
            "--preview-wrap-sign" => self.preview_wrap_sign = Some(a.required("preview wrap sign required")?),

            "--height" => self.height = parse_height(&a.required("height required: [~][-]HEIGHT[%]")?, index)?,
            "--no-height" => self.height = Height::default(),
            "--min-height" => {
                let s = a.required("minimum height required: HEIGHT[+]")?;
                let n = int(s.strip_suffix('+').unwrap_or(&s)).ok().filter(|n| *n >= 0);
                let n = n.ok_or("minimum height must be a non-negative integer")?.min(u16::MAX as i64) as i32;
                self.min_height = if s.ends_with('+') { -n } else { n };
            }
            "--margin" => {
                self.margin =
                    parse_margin("margin", &a.required("margin required (TRBL / TB,RL / T,RL,B / T,R,B,L)")?)?
            }
            "--no-margin" => self.margin = Quad::default(),
            "--padding" => {
                self.padding =
                    parse_margin("padding", &a.required("padding required (TRBL / TB,RL / T,RL,B / T,R,B,L)")?)?
            }
            "--no-padding" => self.padding = Quad::default(),
            "--border" => self.border = self.border_arg(a)?,
            "--no-border" => self.border = Border::None,
            "--list-border" => {
                self.list_border = match a.optional() {
                    Some(s) if s == "line" => return Err("list border cannot be 'line'".into()),
                    Some(s) => Border::parse(&s)?,
                    // `--style full:line` leaves the default unusable here.
                    None if self.default_border == Border::Line => Border::Rounded,
                    None => self.default_border,
                }
            }
            "--no-list-border" => self.list_border = Border::None,
            "--input-border" => self.input_border = self.border_arg(a)?,
            "--no-input-border" => self.input_border = Border::None,
            "--header-border" => self.header_border = self.border_arg(a)?,
            "--no-header-border" => self.header_border = Border::None,
            "--header-lines-border" => self.header_lines_border = self.border_arg(a)?,
            "--no-header-lines-border" => self.header_lines_border = Border::Undefined,
            "--footer-border" => self.footer_border = self.border_arg(a)?,
            "--no-footer-border" => self.footer_border = Border::None,
            "--border-label" => self.border_label.text = a.required("label required")?,
            "--no-border-label" => self.border_label.text.clear(),
            "--border-label-pos" => parse_label_position(&mut self.border_label, &a.required(label_pos)?)?,
            "--list-label" => self.list_label.text = a.required("label required")?,
            "--no-list-label" => self.list_label.text.clear(),
            "--list-label-pos" => parse_label_position(&mut self.list_label, &a.required(label_pos)?)?,
            "--input-label" => self.input_label.text = a.required("input label required")?,
            "--no-input-label" => self.input_label.text.clear(),
            "--input-label-pos" => parse_label_position(&mut self.input_label, &a.required(label_pos)?)?,
            "--header-label" => self.header_label.text = a.required("header label required")?,
            "--no-header-label" => self.header_label.text.clear(),
            "--header-label-pos" => parse_label_position(&mut self.header_label, &a.required(label_pos)?)?,
            "--footer-label" => self.footer_label.text = a.required("footer label required")?,
            "--no-footer-label" => self.footer_label.text.clear(),
            "--footer-label-pos" => parse_label_position(&mut self.footer_label, &a.required(label_pos)?)?,
            "--preview-label" => self.preview_label.text = a.required("preview label required")?,
            "--no-preview-label" => self.preview_label.text.clear(),
            "--preview-label-pos" => parse_label_position(&mut self.preview_label, &a.required(label_pos)?)?,
            "--style" => {
                self.style(&a.required("preset name required: [default|minimal|full[:BORDER_STYLE]]")?)?
            }

            "-1" | "--select-1" => self.select_1 = true,
            "+1" | "--no-select-1" => self.select_1 = false,
            "-0" | "--exit-0" => self.exit_0 = true,
            "+0" | "--no-exit-0" => self.exit_0 = false,
            "--print0" => self.print0 = true,
            "--no-print0" => self.print0 = false,
            "--print-query" => self.print_query = true,
            "--no-print-query" => self.print_query = false,
            "--history" => {
                let size = self.history_size.unwrap_or(history::DEFAULT_MAX);
                self.history = Some(History::open(&a.required("history file path required")?, size)?);
            }
            "--no-history" => self.history = None,
            "--history-size" => {
                let n = a.number("history max size required")?;
                let positive = usize::try_from(n).ok().filter(|n| *n > 0);
                let n = positive.ok_or("history max must be a positive integer")?;
                self.history_size = Some(n);
                if let Some(h) = &mut self.history {
                    h.max_size = n;
                }
            }
            "--with-shell" => self.with_shell = a.required("shell command and flags required")?,
            // Only means something on Windows, where fzf ignores it as well
            // unless a console emulator is involved.
            "--no-winpty" | "--" => {}

            "--ambidouble" => self.ambidouble = true,
            "--no-ambidouble" => self.ambidouble = false,
            "--tty-default" => self.tty = Some(a.required_os("tty device name required")?.into()),
            "--no-tty-default" => self.tty = Some(PathBuf::new()),
            "--force-tty-in" => self.force_tty_in = true,
            "--no-force-tty-in" => self.force_tty_in = false,
            "--listen" | "--listen-unsafe" | "--nushell" | "--man" | "--bench" | "--proxy-script" | "--profile-cpu"
            | "--profile-mem" | "--profile-block" | "--profile-mutex" => {
                a.value = None;
                return Err(format!("option not supported by fzr: {arg}"));
            }
            "--no-listen" | "--no-listen-unsafe" => {}

            _ => return self.apply_short(arg),
        }
        Ok(())
    }

    /// `-qVALUE` and the like.
    fn apply_short(&mut self, arg: &str) -> Result<(), String> {
        if let Some(v) = arg.strip_prefix("-q") {
            self.query = v.to_owned();
        } else if let Some(v) = arg.strip_prefix("-f") {
            self.filter = Some(v.to_owned());
        } else if let Some(v) = arg.strip_prefix("-d") {
            self.delimiter = Delimiter::parse(v);
        } else if let Some(v) = arg.strip_prefix("-n") {
            self.nth = parse_ranges(v)?;
        } else if arg.starts_with("-s") {
            self.sort = true;
        } else if let Some(v) = arg.strip_prefix("-m") {
            self.multi = int(v)?.max(0) as usize;
        } else {
            return Err(format!("unknown option: {arg}"));
        }
        Ok(())
    }

    fn style(&mut self, preset: &str) -> Result<(), String> {
        let lower = preset.to_lowercase();
        self.default_border = Border::Rounded;
        self.preview_window.default_border = Border::Rounded;
        self.theme[theme::Slot::Gutter] = theme::Tint::default();
        if lower == "default" || lower == "minimal" {
            for b in [&mut self.list_border, &mut self.input_border, &mut self.header_border, &mut self.footer_border] {
                *b = Border::Undefined;
            }
            self.info = InfoStyle::Default;
            self.highlight_line = false;
            let minimal = lower == "minimal";
            self.separator = minimal.then(String::new);
            self.scrollbar = minimal.then(String::new);
            self.preview_window.info = !minimal;
            self.preview_window.border = if minimal { Border::Line } else { Border::Rounded };
            if minimal {
                self.footer_border = Border::Line;
                self.gutter = Some(" ".into());
            }
            return Ok(());
        }
        let (name, border) = preset.split_once(':').unwrap_or((preset, ""));
        if name != "full" {
            return Err(format!("unsupported style preset: {preset}"));
        }
        let border = if border.is_empty() { Border::Rounded } else { Border::parse(border)? };
        self.default_border = border;
        self.preview_window.default_border = border;
        if border == Border::Line {
            self.border = border;
        } else {
            self.list_border = border;
        }
        self.input_border = border;
        self.header_border = border;
        self.footer_border = border;
        self.preview_window.border = border;
        self.preview_window.info = true;
        self.info = InfoStyle::InlineRight;
        self.separator = None;
        self.scrollbar = None;
        self.highlight_line = true;
        Ok(())
    }

    /// Whether the popup was asked for after any `--height`.
    pub fn popup_wins(&self) -> bool {
        self.popup.as_ref().is_some_and(|p| p.index >= self.height.index)
    }

    /// Whether there is a preview, or an action that could bring one.
    pub fn may_preview(&self) -> bool {
        let brings = |k| {
            matches!(
                k,
                Kind::Preview
                    | Kind::ChangePreview
                    | Kind::Transform(Target::Actions)
                    | Kind::BgTransform(Target::Actions)
            )
        };
        self.preview != PreviewCommand::None || self.keymap.0.values().flat_map(|l| l.iter()).any(|a| brings(a.kind))
    }

    pub fn starts_with_command(&self) -> bool {
        self.keymap.get(Trigger::Event(Event::Start)).is_some_and(|actions| {
            let sets_input =
                |k| matches!(k, Kind::Reload | Kind::ReloadSync | Kind::Transform(Target::Actions));
            actions.iter().any(|a| sets_input(a.kind))
        })
    }

    fn validate(&self) -> Result<(), String> {
        if let Some(c) = clusters(self.spinner.as_deref().unwrap_or("")).find(|c| c.width == 0) {
            return Err(format!("invalid spinner character: {:?}", c.text));
        }
        for (sign, name) in [(&self.pointer, "pointer"), (&self.marker, "marker")] {
            if sign.as_ref().is_some_and(|s| width(s) > 2) {
                return Err(format!("{name} display width should be up to 2"));
            }
        }
        if [&self.gutter, &self.gutter_raw].iter().any(|g| g.as_ref().is_some_and(|g| width(g) != 1)) {
            return Err("gutter display width should be 1".into());
        }
        if let Some(bar) = &self.scrollbar {
            if bar.chars().count() > 2 {
                return Err("--scrollbar should be given one or two characters".into());
            }
            if bar.chars().any(|c| width(c.encode_utf8(&mut [0; 4])) != 1) {
                return Err("scrollbar display width should be 1".into());
            }
        }
        if self.height.adaptive && !self.popup_wins() {
            for (quad, name) in [(&self.margin, "margin"), (&self.padding, "padding")] {
                if quad[0].percent || quad[2].percent {
                    return Err(format!("adaptive height is not compatible with top/bottom percent {name}"));
                }
            }
        }
        if self.theme[theme::Slot::Nth].color.is_some() {
            return Err("only ANSI attributes are allowed for 'nth' (regular, bold, underline, reverse, dim, italic, strikethrough)".into());
        }
        if [self.border, self.list_border, self.input_border, self.preview_window.border].contains(&Border::Inline) {
            return Err("inline border is only supported for --header-border, --header-lines-border, and --footer-border".into());
        }
        if self.header_border == Border::Inline
            && !matches!(self.header_lines_border, Border::Inline | Border::Undefined | Border::None)
        {
            return Err("--header-border=inline requires --header-lines-border to be inline or unset".into());
        }
        Ok(())
    }

    /// Fills in the defaults that depend on other options.
    fn finish(&mut self) {
        let or = |b: &mut Border, default| {
            if *b == Border::Undefined {
                *b = default;
            }
        };
        // Other items cannot have more than one line.
        self.multi_line &= self.read0;
        self.has_border = self.border != Border::Undefined;
        or(&mut self.border, Border::None);
        or(&mut self.list_border, Border::None);
        or(&mut self.input_border, Border::None);
        or(&mut self.header_border, Border::None);
        or(&mut self.footer_border, Border::Line);
        if self.header_lines_border == Border::None {
            self.header_lines_border = Border::Phantom;
        }

        let pick = |unicode: bool, a: &str, b: &str| Some(if unicode { a } else { b }.to_owned());
        self.pointer = self.pointer.take().or(pick(self.unicode, "▌", ">"));
        self.gap_line = self.gap_line.take().or(pick(self.unicode, "┈", "-"));
        let no_marker = self.marker_multi.as_ref().is_some_and(|m| m[0].is_empty());
        let marker = self.marker.take().unwrap_or(match (no_marker, self.unicode) {
            (true, _) => String::new(),
            (_, true) => "┃".into(),
            (_, false) => ">".into(),
        });
        let mut multi = self.marker_multi.take().unwrap_or_else(|| {
            let signs = match (marker.is_empty(), self.unicode) {
                (true, _) => ["", "", ""],
                (_, true) => ["╻", "┃", "╹"],
                (_, false) => [".", "|", "'"],
            };
            signs.map(str::to_owned)
        });
        let (one, three) = (width(&marker), width(&multi[0]));
        for m in &mut multi {
            m.push_str(&" ".repeat(one.saturating_sub(three)));
        }
        self.marker = Some(marker + &" ".repeat(three.saturating_sub(one)));
        self.marker_multi = Some(multi);

        let mut bindings = Keymap(actions::default_bindings().into_iter().collect());
        if self.history.is_some() {
            bindings.bind("ctrl-p:prev-history,ctrl-n:next-history").unwrap();
        }
        if self.grep.is_some() {
            bindings.bind("ctrl-g:toggle-grep").unwrap();
        }
        for (key, list) in self.keymap.0.drain() {
            self.toggle_sort |= list.iter().any(|a| a.kind == Kind::ToggleSort);
            bindings.0.insert(key, actions::preview_window_first(&list));
        }
        let double_click = Trigger::Mouse(Gesture::DoubleClick);
        if bindings.get(double_click).is_none() {
            let enter = bindings.get(Trigger::Key(Key::plain(Code::Enter))).cloned();
            bindings.0.insert(double_click, enter.unwrap_or_default());
        }
        self.keymap = bindings;

        if (!self.extended || self.nth.len() == 1) && self.nth.iter().any(Range::is_full) {
            self.nth.clear();
        }
        self.grow_min_height();
    }

    fn grow_min_height(&mut self) {
        if self.height.size.value <= 0.0 || !self.height.size.percent || self.min_height >= 0 {
            self.min_height = self.min_height.abs();
            return;
        }
        let mut n = -self.min_height + self.border.lines() + self.list_border.lines();
        if !self.no_input {
            n += 1 + self.input_border.lines() + !self.info_shares_a_line() as i32;
        }
        if !self.header.is_empty() {
            n += self.header_border.lines() + self.header.len() as i32;
        }
        if self.header_lines > 0 {
            let own = self.header_lines_border.visible();
            let border = if own { self.header_lines_border } else { self.header_border };
            n += border.lines() + self.header_lines as i32;
        }
        let shows_preview = self.preview != PreviewCommand::None && self.preview_window.visible();
        if shows_preview && self.preview_window.position == Position::Up {
            let border = self.preview_window.border;
            n += 10 + if border == Border::Line { 1 } else { border.lines() };
        }
        for s in [self.margin[0], self.margin[2], self.padding[0], self.padding[2]] {
            n += if s.percent { 0 } else { s.value as i32 };
        }
        self.min_height = n;
    }

    /// Whether the info line needs no row of its own.
    fn info_shares_a_line(&self) -> bool {
        let separator = self.separator.as_ref().is_none_or(|s| !s.is_empty())
            && !(self.separator.is_none() && input_border_faces_list(self.layout, self.input_border));
        self.no_input || info_on_prompt_line(self.info, separator)
    }
}

pub fn info_on_prompt_line(style: InfoStyle, separator: bool) -> bool {
    match style {
        InfoStyle::Inline => true,
        InfoStyle::Hidden | InfoStyle::InlineRight => !separator,
        _ => false,
    }
}

/// The input border already separates the input from the list.
pub fn input_border_faces_list(layout: Layout, border: Border) -> bool {
    match layout {
        _ if border == Border::Line => true,
        Layout::Reverse => border.has_bottom(),
        _ => border.has_top(),
    }
}

fn non_negative(n: i64, label: &str) -> Result<i32, String> {
    u32::try_from(n.min(MAX_MULTI as i64))
        .map(|n| n as i32)
        .map_err(|_| format!("{label} must be a non-negative integer"))
}

fn fields(a: &mut Args) -> Result<i32, String> {
    non_negative(a.number("number of fields required")?, "number of fields to freeze")
}

/// Reads `$FZR_NAME`, or `$FZF_NAME` when `own` is false.
fn variable(own: bool, name: &str) -> (String, Option<OsString>) {
    let name = format!("{}_{name}", if own { "FZR" } else { "FZF" });
    let value = std::env::var_os(&name);
    (name, value)
}

/// Default options from the environment, then `args`. fzf's variables count
/// only when fzr has none of its own, so that the two can be set up apart.
pub fn parse(args: &[OsString], stdin_is_tty: bool) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut position = 0;
    let own = ["DEFAULT_OPTS", "DEFAULT_OPTS_FILE"].iter().any(|n| variable(true, n).1.is_some());
    let (name, file) = variable(own, "DEFAULT_OPTS_FILE");
    if let Some(path) = file.filter(|p| !p.is_empty()) {
        let shown = path.to_string_lossy();
        let text = std::fs::read(&path).map_err(|e| format!("${name}: {shown}: {e}"))?;
        opts.apply_words(&String::from_utf8_lossy(&text), &mut position).map_err(|e| format!("{shown}: {e}"))?;
    }
    let (name, text) = variable(own, "DEFAULT_OPTS");
    if let Some(text) = text {
        opts.apply_words(&text.to_string_lossy(), &mut position).map_err(|e| format!("${name}: {e}"))?;
    }
    opts.apply(args, &mut position)?;

    if opts.scheme.is_none() {
        opts.scheme = Some(Scheme::Default);
        if opts.tiebreak.is_none() {
            let paths = stdin_is_tty && !opts.starts_with_command();
            let scheme = if paths { Scheme::Path } else { Scheme::Default };
            opts.scheme = Some(scheme);
            opts.tiebreak = Some(default_tiebreak(scheme));
        }
    }
    fzr_tui::text::set_ambiguous_wide(opts.ambidouble);
    opts.validate()?;
    opts.finish();
    Ok(opts)
}

impl Options {
    fn apply_words(&mut self, text: &str, position: &mut usize) -> Result<(), String> {
        let words: Vec<OsString> = shellwords::split(text, true)?.into_iter().map(OsString::from).collect();
        self.apply(&words, position)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn opts(args: &[&str]) -> Options {
        try_opts(args).unwrap()
    }

    fn try_opts(args: &[&str]) -> Result<Options, String> {
        let args: Vec<OsString> = args.iter().map(|s| (*s).into()).collect();
        let mut o = Options::default();
        o.apply(&args, &mut 0)?;
        o.validate()?;
        o.finish();
        Ok(o)
    }

    fn fails(args: &[&str], message: &str) {
        let e = try_opts(args).unwrap_err();
        assert!(e.contains(message), "{args:?}: {e}");
    }

    #[test]
    fn values_can_follow_or_be_attached() {
        for args in [&["--query", "a b"][..], &["--query=a b"], &["-q", "a b"], &["-qa b"]] {
            assert_eq!(opts(args).query, "a b");
        }
        assert_eq!(opts(&["-m"]).multi, MAX_MULTI);
        assert_eq!(opts(&["-m", "3"]).multi, 3);
        assert_eq!(opts(&["-m3"]).multi, 3);
        assert_eq!(opts(&["--multi=3", "+m"]).multi, 0);
        assert_eq!(opts(&["--border", "--reverse"]).border, Border::Rounded);
        assert_eq!(opts(&["--border", "sharp"]).border, Border::Sharp);
        assert_eq!(opts(&["--query="]).query, "");
        assert_eq!(opts(&["--bind", "a:reload(x=y)"]).query, "");
    }

    #[test]
    fn mistakes_name_the_option() {
        fails(&["--nope"], "unknown option: --nope");
        fails(&["file"], "unknown option: file");
        fails(&["--reverse=1"], "unexpected value for --reverse: 1");
        fails(&["--listen=80"], "--listen");
        fails(&["--query"], "query string required");
        fails(&["--border", "wavy"], "invalid border style");
        fails(&["--height=101%"], "height too large");
        fails(&["--margin=1,2,3,4,5"], "invalid margin");
        fails(&["--tiebreak=index,length"], "index should be the last");
        fails(&["--tiebreak=length,length"], "duplicate");
        fails(&["--tiebreak=begin,end,length,chunk"], "at most 3");
        fails(&["--pointer=>>>"], "pointer display width");
        fails(&["--height=~50%", "--margin=5%"], "adaptive height");
        fails(&["--list-border", "line"], "cannot be 'line'");
        fails(&["--border=inline"], "inline border is only supported");
        fails(&["--walker=hidden"], "at least one of");
        fails(&["--tail=0"], "positive");
        fails(&["--color=nth:3"], "only ANSI attributes");
        fails(&["--grep=fast"], "invalid grep option");
        fails(&["--with-nth=foo"], "placeholder");
        fails(&["--spinner=a\u{200b}"], "spinner");
    }

    #[test]
    fn preview_window_options_accumulate() {
        let w = |args: &[&str]| opts(args).preview_window;
        let d = w(&[]);
        assert_eq!((d.position, d.size, d.wrap), (Position::Right, Size::percent(50.0), false));
        let p = w(&["--preview-window=left:15,hidden,wrap:+{1}-/2"]);
        assert_eq!((p.position, p.size.value, p.hidden, p.wrap), (Position::Left, 15.0, true, true));
        assert_eq!(p.scroll, "+{1}-/2");
        let p = w(&["--preview-window=up,15,wrap,hidden,+{1}+3-1-2/2", "--preview-window=down", "--preview-window=cycle"]);
        assert_eq!((p.position, p.size.value, p.cycle), (Position::Down, 15.0, true));
        assert_eq!(p.scroll, "+{1}+3-1-2/2");
        let p = w(&["--preview-window=up", "--preview-window=default:70%"]);
        assert_eq!((p.position, p.size), (Position::Right, Size::percent(70.0)));
        let p = w(&["--preview-window=right,60%,~3,<80(up,40%,border-none),follow"]);
        assert_eq!((p.header_lines, p.threshold, p.follow), (3, 80, true));
        let alt = p.alternative.unwrap();
        assert_eq!((alt.position, alt.size, alt.border), (Position::Up, Size::percent(40.0), Border::None));
        assert!(alt.follow && alt.alternative.is_none());
        assert!(w(&["--preview-window=wrap-word"]).wrap_word);
        assert!(!w(&["--preview-window=wrap-word,wrap"]).wrap_word);
        for bad in ["sideways", "+", "+{x}", "~01", "100%", "+{1}/0", "border-wavy", "<80(up"] {
            fails(&["--preview-window", bad], "window");
        }
    }

    #[test]
    fn preview_command_is_optional() {
        assert_eq!(opts(&["--preview", "cat {}"]).preview, PreviewCommand::Shell("cat {}".into()));
        for args in [&["--preview"][..], &["--preview", "--reverse"], &["--preview=builtin"]] {
            assert_eq!(opts(args).preview, PreviewCommand::Builtin, "{args:?}");
        }
        assert_eq!(opts(&["--preview", "x", "--no-preview"]).preview, PreviewCommand::None);
    }

    #[test]
    fn markers_are_padded_to_one_width() {
        let o = opts(&["--marker=>>"]);
        assert_eq!(o.marker_multi.unwrap(), ["╻ ", "┃ ", "╹ "]);
        let o = opts(&["--marker-multi-line=aabbcc"]);
        assert_eq!((o.marker.unwrap().as_str(), o.marker_multi.unwrap()[1].as_str()), ("┃ ", "bb"));
        let o = opts(&["--marker="]);
        assert_eq!(o.marker_multi.unwrap(), ["", "", ""]);
        fails(&["--marker-multi-line=ab"], "marker width");
    }

    #[test]
    fn default_bindings_give_way() {
        let first = |o: &Options, key: &str| {
            o.keymap.get(keymap::parse_chords(key, "").unwrap()[0].0).unwrap()[0].kind
        };
        let o = opts(&[]);
        assert_eq!((first(&o, "ctrl-n"), first(&o, "ctrl-g")), (Kind::DownMatch, Kind::Abort));
        assert_eq!(first(&o, "double-click"), Kind::Accept);
        assert!(!o.toggle_sort);
        let o = opts(&["--bind=ctrl-n:accept,enter:up,ctrl-s:toggle-sort", "--grep"]);
        assert_eq!((first(&o, "ctrl-n"), first(&o, "ctrl-g")), (Kind::Accept, Kind::ToggleGrep));
        assert_eq!(first(&o, "double-click"), Kind::Up);
        assert!(o.toggle_sort);
        assert!(!opts(&["--bind=a:toggle-sort", "--bind=a:up"]).toggle_sort);
    }

    #[test]
    fn a_full_range_means_no_nth() {
        assert!(opts(&["--nth", "..", "-x"]).nth.is_empty());
        assert!(opts(&["--nth", "..,3", "+x"]).nth.is_empty());
        assert!(opts(&["--nth", "3,1..", "+x"]).nth.is_empty());
        assert_eq!(opts(&["--nth", "..,3"]).nth.len(), 2);
        fails(&["--nth", "0"], "invalid format");
        fails(&["--nth", "a"], "invalid format");
    }

    #[test]
    fn styles() {
        let o = opts(&["--style=full:double"]);
        assert_eq!((o.list_border, o.input_border, o.preview_window.border), (Border::Double, Border::Double, Border::Double));
        assert_eq!((o.info, o.highlight_line), (InfoStyle::InlineRight, true));
        let o = opts(&["--style=full", "--style=minimal"]);
        assert_eq!((o.list_border, o.separator.as_deref()), (Border::None, Some("")));
        assert_eq!(opts(&["--style=full:sharp", "--border"]).border, Border::Sharp);
        fails(&["--style=loud"], "unsupported style preset");
    }

    /// Numbers that only say "as much as there is".
    #[test]
    fn large_numbers() {
        let o = opts(&["--scroll-off=99999999999", "--hscroll-off=99999999999", "--min-height=99999999999"]);
        assert_eq!((o.scroll_off, o.hscroll_off, o.min_height), (i32::MAX, i32::MAX, 65535));
        assert_eq!(opts(&["--tail=99999999999", "--freeze-left=99999999999"]).tail, u32::MAX);
        fails(&["--scroll-off=-1"], "scroll offset must be a non-negative integer");
        fails(&["--min-height=-1"], "minimum height must be a non-negative integer");
        fails(&["--tail=0"], "number of items to keep must be a positive integer");
    }

    #[test]
    fn popup_sizes() {
        let p = |s: &str| {
            let p = opts(&["--popup", s]).popup.unwrap();
            (p.position, p.width, p.height)
        };
        let pc = Size::percent;
        let n = |value| Size { value, percent: false };
        assert_eq!(p("center"), (Position::Center, pc(50.0), pc(50.0)));
        assert_eq!(p("60%"), (Position::Center, pc(60.0), pc(60.0)));
        assert_eq!(p("bottom,20"), (Position::Down, pc(100.0), n(20.0)));
        assert_eq!(p("left,30%,50"), (Position::Left, pc(30.0), n(50.0)));
        let four = opts(&["--popup=center,60%,70%,80%"]).popup.unwrap();
        assert_eq!((four.width, four.height), (Size::percent(50.0), Size::percent(50.0)));
        fails(&["--popup=a,2,3,4"], "invalid popup option");
        fails(&["--popup=1,2,3,4,5"], "invalid popup option");
        assert!(opts(&["--height=5", "--popup"]).popup_wins());
        assert!(!opts(&["--popup", "--height=5"]).popup_wins());
    }

    #[test]
    fn only_items_with_newlines_have_several_lines() {
        assert!(!opts(&[]).multi_line);
        assert!(opts(&["--read0"]).multi_line);
        assert!(!opts(&["--read0", "--no-multi-line"]).multi_line);
    }

    #[test]
    fn min_height_grows_with_the_layout() {
        assert_eq!(opts(&["--height=50%"]).min_height, 10 + 2);
        assert_eq!(opts(&["--height=50%", "--border", "--header=a\nb"]).min_height, 10 + 2 + 2 + 2);
        assert_eq!(opts(&["--height=50%", "--min-height=5"]).min_height, 5);
        assert_eq!(opts(&["--height=50%", "--min-height=5+", "--info=inline"]).min_height, 6);
    }

    #[test]
    fn history_size_applies_in_either_order() {
        let dir = crate::exec::tests::scratch("history-size");
        let h = format!("--history={}", dir.join("h").display());
        assert_eq!(opts(&["--history-size=5", &h]).history.unwrap().max_size, 5);
        assert_eq!(opts(&[&h, "--history-size=7"]).history.unwrap().max_size, 7);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
