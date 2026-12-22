//! `--color`: parsing, base schemes, and the palette derived from them.
//! Ported from fzf's options.go and tui.go.
use core::ops::{Index, IndexMut};
use fzr_core::{Attr, Color, Style};

/// Attribute bits beyond those of [`Attr`].
pub const REGULAR: u16 = 1 << 11;
/// Bold set by the program, which `regular` does not remove.
const BOLD_FORCE: u16 = 1 << 12;
/// Ignore the colours of `--ansi` input here.
pub const STRIP: u16 = 1 << 13;

const BOLD: u16 = Attr::BOLD.0;
const DIM: u16 = Attr::DIM.0;
const UNDERLINE: u16 = Attr::UNDERLINE.0;
const REVERSE: u16 = Attr::REVERSE.0;

pub fn merge_attr(a: u16, b: u16) -> u16 {
    if b & REGULAR != 0 {
        return (b & !REGULAR) | (a & BOLD_FORCE);
    }
    // One kind of underline replaces another.
    let replaced = if b & UNDERLINE != 0 { Attr::UNDERLINE_STYLE.0 } else { 0 };
    (a & !REGULAR & !replaced) | b
}

/// One theme entry. `None` and 0 mean "not specified".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tint {
    pub color: Option<Color>,
    pub attr: u16,
}

impl Tint {
    const fn index(i: u8) -> Tint {
        Tint { color: Some(Color::Indexed(i)), attr: 0 }
    }
    const DEFAULT: Tint = Tint { color: Some(Color::Default), attr: 0 };

    fn is_undefined(self) -> bool {
        self.color.is_none() && self.attr & !BOLD_FORCE == 0
    }
    /// `self` with every part that `over` specifies replaced.
    fn or(self, over: Tint) -> Tint {
        Tint { color: over.color.or(self.color), attr: if over.attr != 0 { over.attr } else { self.attr } }
    }
    fn merge(self, over: Tint) -> Tint {
        Tint {
            color: over.color.or(self.color),
            attr: if over.attr != 0 { merge_attr(self.attr, over.attr) } else { self.attr },
        }
    }
}

macro_rules! slots {
    ($($slot:ident = $($name:literal)|+,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Slot { $($slot,)* }
        const SLOTS: usize = [$(Slot::$slot,)*].len();
        fn slot(name: &str) -> Option<Slot> {
            Some(match name { $($($name)|+ => Slot::$slot,)* _ => return None })
        }
    };
}

slots! {
    Input = "query" | "input" | "input-fg",
    Ghost = "ghost",
    Disabled = "disabled",
    Fg = "fg",
    Bg = "bg",
    ListFg = "list-fg",
    ListBg = "list-bg",
    PreviewFg = "preview-fg",
    PreviewBg = "preview-bg",
    Current = "current-fg" | "fg+",
    CurrentBg = "current-bg" | "bg+",
    AltBg = "alt-bg",
    SelectedFg = "selected-fg",
    SelectedBg = "selected-bg",
    Nth = "nth",
    Nomatch = "nomatch",
    Gutter = "gutter",
    AltGutter = "alt-gutter",
    Match = "hl",
    CurrentMatch = "current-hl" | "hl+",
    SelectedMatch = "selected-hl",
    Border = "border",
    PreviewBorder = "preview-border",
    Separator = "separator",
    Scrollbar = "scrollbar",
    PreviewScrollbar = "preview-scrollbar",
    BorderLabel = "label",
    ListLabel = "list-label",
    ListBorder = "list-border",
    PreviewLabel = "preview-label",
    Prompt = "prompt",
    InputBg = "input-bg",
    InputBorder = "input-border",
    InputLabel = "input-label",
    HeaderBorder = "header-border",
    HeaderLabel = "header-label",
    FooterBorder = "footer-border",
    FooterLabel = "footer-label",
    Spinner = "spinner",
    Info = "info",
    Pointer = "pointer",
    Marker = "marker",
    Header = "header" | "header-fg",
    HeaderBg = "header-bg",
    Footer = "footer" | "footer-fg",
    FooterBg = "footer-bg",
    GapLine = "gap-line",
}

#[derive(Clone, Debug, PartialEq)]
pub struct Theme {
    pub colored: bool,
    tints: [Tint; SLOTS],
}

impl Index<Slot> for Theme {
    type Output = Tint;
    fn index(&self, s: Slot) -> &Tint {
        &self.tints[s as usize]
    }
}
impl IndexMut<Slot> for Theme {
    fn index_mut(&mut self, s: Slot) -> &mut Tint {
        &mut self.tints[s as usize]
    }
}

impl Theme {
    pub fn empty() -> Theme {
        Theme { colored: true, tints: [Tint::default(); SLOTS] }
    }
    fn of(colored: bool, entries: &[(Slot, Tint)]) -> Theme {
        let mut t = Theme { colored, ..Theme::empty() };
        for s in [Slot::Input, Slot::Fg, Slot::Bg] {
            t[s] = Tint::DEFAULT;
        }
        for (slot, tint) in entries {
            t[*slot] = *tint;
        }
        t
    }
    pub fn no_color() -> Theme {
        use Slot::*;
        let slots = [CurrentBg, Prompt, Match, Spinner, Info, Pointer, Marker, Header, Footer, BorderLabel];
        Theme::of(false, &slots.map(|s| (s, Tint::DEFAULT)))
    }
    pub fn base16() -> Theme {
        use Slot::*;
        let c = [
            (CurrentBg, 8),
            (Prompt, 4),
            (Match, 2),
            (Current, 15),
            (CurrentMatch, 10),
            (Spinner, 2),
            (Info, 3),
            (Pointer, 1),
            (Marker, 5),
            (Header, 6),
            (Footer, 6),
        ];
        let mut t = Theme::of(true, &c.map(|(s, i)| (s, Tint::index(i))));
        t[BorderLabel] = Tint::DEFAULT;
        t
    }
    pub fn dark256() -> Theme {
        Theme::extended([236, 110, 108, 254, 151, 148, 144, 161, 168, 109, 109, 59, 145])
    }
    pub fn light256() -> Theme {
        Theme::extended([251, 25, 66, 237, 23, 65, 101, 161, 168, 31, 31, 145, 59])
    }
    fn extended(c: [u8; 13]) -> Theme {
        use Slot::*;
        let slots = [
            CurrentBg,
            Prompt,
            Match,
            Current,
            CurrentMatch,
            Spinner,
            Info,
            Pointer,
            Marker,
            Header,
            Footer,
            Border,
            BorderLabel,
        ];
        let mut t = Theme::of(true, &[]);
        for (s, i) in slots.into_iter().zip(c) {
            t[s] = Tint::index(i);
        }
        t
    }

    /// What fzf uses when `--color` names no base scheme.
    pub fn for_terminal() -> Theme {
        match fzr_tui::Colors::palette() {
            fzr_tui::Colors::Ansi16 => Theme::base16(),
            _ => Theme::dark256(),
        }
    }
}

/// Applies a `--color` value to `theme`. Returns the base scheme it names.
pub fn parse(theme: &mut Theme, spec: &str) -> Result<Option<Theme>, String> {
    let mut base = None;
    let lower = spec.to_lowercase();
    for part in lower.split(|c: char| c.is_whitespace() || c == ',').filter(|p| !p.is_empty()) {
        let scheme = match part {
            "dark" => Some(Theme::dark256()),
            "light" => Some(Theme::light256()),
            "base16" | "16" => Some(Theme::base16()),
            "bw" | "no" => Some(Theme::no_color()),
            _ => None,
        };
        if let Some(scheme) = scheme {
            *theme = scheme.clone();
            base = Some(scheme);
            continue;
        }
        let invalid = || format!("invalid color specification: {part}");
        let (name, values) = part.split_once(':').ok_or_else(invalid)?;
        let tint = &mut theme[slot(name).ok_or_else(invalid)?];
        for value in values.split(':') {
            apply(tint, value).ok_or_else(invalid)?;
        }
    }
    Ok(base)
}

fn apply(tint: &mut Tint, value: &str) -> Option<()> {
    let named = [
        "black", "red", "green", "yellow", "blue", "magenta", "cyan", "white", "bright-black", "bright-red",
        "bright-green", "bright-yellow", "bright-blue", "bright-magenta", "bright-cyan", "bright-white",
    ];
    let attr = match value {
        "" => 0,
        "regular" => {
            tint.attr = REGULAR;
            0
        }
        "bold" | "strong" => BOLD,
        "dim" => DIM,
        "italic" => Attr::ITALIC.0,
        "underline" => UNDERLINE,
        "blink" => Attr::BLINK.0,
        "reverse" => REVERSE,
        "strikethrough" => Attr::STRIKE.0,
        "strip" => STRIP,
        "underline-double" => UNDERLINE | Attr::UNDERLINE_DOUBLE.0,
        "underline-curly" => UNDERLINE | Attr::UNDERLINE_CURLY.0,
        "underline-dotted" => UNDERLINE | Attr::UNDERLINE_DOTTED.0,
        "underline-dashed" => UNDERLINE | Attr::UNDERLINE_DASHED.0,
        _ => {
            tint.color = Some(if let Some(i) = named.iter().position(|n| *n == value) {
                Color::Indexed(i as u8)
            } else if matches!(value, "gray" | "grey") {
                Color::Indexed(8)
            } else if let Some(hex) = value.strip_prefix('#').filter(|h| h.len() == 6) {
                let n = u32::from_str_radix(hex, 16).ok().filter(|_| !hex.starts_with('+'))?;
                Color::Rgb((n >> 16) as u8, (n >> 8) as u8, n as u8)
            } else {
                match value.parse::<i32>().ok()? {
                    -1 => Color::Default,
                    n => Color::Indexed(u8::try_from(n).ok()?),
                }
            });
            0
        }
    };
    tint.attr |= attr;
    Some(())
}

/// Foreground, background and attributes of one kind of text. Parts that are
/// `None` leave whatever they are merged onto alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pair {
    pub fg: Option<Color>,
    pub bg: Option<Color>,
    pub attr: u16,
}

impl Pair {
    fn new(fg: Tint, bg: Tint) -> Pair {
        let reversed = fg.color == Some(Color::Default) && fg.attr & REVERSE != 0;
        Pair { fg: fg.color, bg: if reversed { Some(Color::Default) } else { bg.color }, attr: fg.attr }
    }
    pub fn style(self) -> Style {
        let bold = if self.attr & BOLD_FORCE != 0 { BOLD } else { 0 };
        Style {
            fg: self.fg.unwrap_or_default(),
            bg: self.bg.unwrap_or_default(),
            attr: Attr((self.attr & (0x7f | Attr::UNDERLINE_STYLE.0)) | bold),
        }
    }
    pub fn with_attr(self, attr: u16) -> Pair {
        Pair { attr: merge_attr(self.attr, attr), ..self }
    }
    pub fn with_new_attr(self, attr: u16) -> Pair {
        Pair { attr, ..self }
    }
    pub fn with_bg(self, bg: Tint) -> Pair {
        self.merge(Pair { fg: None, bg: bg.color, attr: bg.attr })
    }
    pub fn with_fg(self, fg: Tint) -> Pair {
        self.merge(Pair { fg: fg.color, bg: None, attr: fg.attr })
    }
    pub fn merge(self, over: Pair) -> Pair {
        Pair { fg: over.fg.or(self.fg), bg: over.bg.or(self.bg), attr: merge_attr(self.attr, over.attr) }
    }
    pub fn merge_non_default(self, over: Pair) -> Pair {
        let pick = |a, b: Option<Color>| if b == Some(Color::Default) { a } else { b };
        Pair { fg: pick(self.fg, over.fg), bg: pick(self.bg, over.bg), attr: merge_attr(self.attr, over.attr) }
    }
    /// Colours from `--ansi` input or a preview, where "default" is explicit.
    pub fn of(style: Style) -> Pair {
        Pair { fg: Some(style.fg), bg: Some(style.bg), attr: style.attr.0 }
    }
    pub fn strips_input_colors(self) -> bool {
        self.attr & STRIP != 0
    }
    /// Whether spaces in this style are visible.
    pub fn has_bg(self) -> bool {
        let of = |c: Option<Color>| c.is_some_and(|c| c != Color::Default);
        if self.attr & REVERSE == 0 { of(self.bg) } else { of(self.fg) }
    }
}

#[derive(Clone, Debug)]
pub struct Palette {
    pub colored: bool,
    pub list_bg: Tint,
    pub alt_bg: Tint,
    pub selected_bg: Tint,
    pub nth: u16,
    pub nth_current: u16,
    pub nth_selected: u16,
    pub nomatch: Tint,
    pub prompt: Pair,
    pub normal: Pair,
    pub selected: Pair,
    pub input: Pair,
    pub ghost: Pair,
    pub disabled: Pair,
    pub matched: Pair,
    pub selected_match: Pair,
    pub pointer: Pair,
    pub pointer_empty: Pair,
    pub gutter: Pair,
    pub alt_pointer_empty: Pair,
    pub alt_gutter: Pair,
    pub marker: Pair,
    pub current: Pair,
    pub current_match: Pair,
    pub current_pointer: Pair,
    pub current_empty: Pair,
    pub current_marker: Pair,
    pub spinner: Pair,
    pub info: Pair,
    pub separator: Pair,
    pub scrollbar: Pair,
    pub gap_line: Pair,
    pub border: Pair,
    pub border_label: Pair,
    pub preview: Pair,
    pub preview_label: Pair,
    pub preview_border: Pair,
    pub preview_scrollbar: Pair,
    pub preview_spinner: Pair,
    pub list_label: Pair,
    pub list_border: Pair,
    pub input_border: Pair,
    pub input_label: Pair,
    pub header: Pair,
    pub header_border: Pair,
    pub header_label: Pair,
    pub footer: Pair,
    pub footer_border: Pair,
    pub footer_label: Pair,
}

/// Which sections have windows of their own; colours inherit accordingly.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sections {
    pub input: bool,
    pub header: bool,
    pub header_inline: bool,
    pub footer_inline: bool,
}

pub fn palette(user: &Theme, base: &Theme, bold: bool, black: bool, sections: Sections) -> Palette {
    use Slot::*;
    let mut t = user.clone();
    if black {
        t[Bg] = Tint::index(0);
    }
    if bold {
        for s in [Current, CurrentMatch, Prompt, Input, Pointer, Spinner] {
            if t[s].attr & REGULAR == 0 {
                t[s].attr |= BOLD_FORCE;
            }
        }
    }
    let bw = !base.colored;
    for s in [Input, Fg, Bg, CurrentBg, Prompt] {
        t[s] = base[s].or(t[s]);
    }
    if bw && t[Match].is_undefined() {
        t[Match].attr = UNDERLINE;
    }
    t[Match] = base[Match].or(t[Match]);
    t[ListFg] = t[Fg].or(t[ListFg]);
    t[ListBg] = t[Bg].or(t[ListBg]);
    if bw && t[Current].is_undefined() {
        t[Current].attr |= REVERSE;
    }
    let current = base[Current].or(t[Current]);
    let nth_current = current.attr;
    t[Current] = t[ListFg].merge(current);
    if bw && t[CurrentMatch].is_undefined() {
        t[CurrentMatch].attr |= REVERSE | UNDERLINE;
    }
    for s in [CurrentMatch, Spinner, Info, Pointer, Marker, Header, Footer] {
        t[s] = base[s].or(t[s]);
    }
    if base[Border].is_undefined() && t[Border].is_undefined() {
        t[Border].attr = DIM;
    }
    t[Border] = base[Border].or(t[Border]);
    t[BorderLabel] = base[BorderLabel].or(t[BorderLabel]);

    let scrollbar_defined = t[Scrollbar] != Tint::default();
    let preview_border_defined = t[PreviewBorder] != Tint::default();
    let nth_selected = t[SelectedFg].attr;
    t[SelectedFg] = t[ListFg].merge(t[SelectedFg]);
    t[SelectedBg] = t[ListBg].or(t[SelectedBg]);
    t[SelectedMatch] = t[Match].or(t[SelectedMatch]);

    if t[Ghost].is_undefined() {
        t[Ghost].attr = DIM;
    } else if t[Ghost].color.is_some() && t[Ghost].attr & !BOLD_FORCE == 0 {
        // Otherwise it would inherit bold from the input.
        t[Ghost].attr = REGULAR;
    }
    t[Ghost] = t[Input].or(t[Ghost]);
    t[Disabled] = t[Input].or(t[Disabled]);
    if bw && t[Gutter].is_undefined() {
        t[Gutter].attr = DIM;
    }
    let mut inherit = |s: Slot, from: Slot| t[s] = t[from].or(t[s]);
    inherit(Gutter, CurrentBg);
    inherit(AltGutter, Gutter);
    inherit(PreviewFg, Fg);
    inherit(PreviewBg, Bg);
    inherit(PreviewLabel, BorderLabel);
    inherit(PreviewBorder, Border);
    inherit(ListLabel, BorderLabel);
    inherit(ListBorder, Border);
    inherit(Separator, ListBorder);
    inherit(Scrollbar, ListBorder);
    inherit(GapLine, ListBorder);
    inherit(PreviewScrollbar, if scrollbar_defined && !preview_border_defined { Scrollbar } else { PreviewBorder });
    inherit(InputBorder, Border);
    inherit(InputLabel, BorderLabel);
    inherit(HeaderBorder, if sections.header_inline { ListBorder } else { Border });
    inherit(HeaderLabel, BorderLabel);
    inherit(FooterBg, Bg);
    inherit(FooterBorder, if sections.footer_inline { ListBorder } else { Border });
    inherit(FooterLabel, BorderLabel);
    // Without a window of its own, a section takes the list's background.
    t[InputBg] = t[Bg].or(t[if sections.input { InputBg } else { ListBg }]);
    t[HeaderBg] = t[Bg].or(t[if sections.header { HeaderBg } else { ListBg }]);
    if t[Nomatch].is_undefined() {
        t[Nomatch].attr = DIM;
    }

    let pair = |fg: Slot, bg: Slot| Pair::new(t[fg], t[bg]);
    let blank = Tint { attr: REGULAR, ..t[ListFg] };
    let marker_bg = if t[SelectedBg].color != t[ListBg].color { SelectedBg } else { ListBg };
    Palette {
        colored: base.colored,
        list_bg: t[ListBg],
        alt_bg: t[AltBg],
        selected_bg: t[SelectedBg],
        nth: t[Nth].attr,
        nth_current,
        nth_selected,
        nomatch: t[Nomatch],
        prompt: pair(Prompt, InputBg),
        normal: pair(ListFg, ListBg),
        selected: pair(SelectedFg, SelectedBg),
        input: pair(Input, InputBg),
        ghost: pair(Ghost, InputBg),
        disabled: pair(Disabled, InputBg),
        matched: pair(Match, ListBg),
        selected_match: pair(SelectedMatch, SelectedBg),
        pointer: pair(Pointer, Gutter),
        pointer_empty: Pair::new(blank, t[Gutter]),
        gutter: pair(Gutter, ListBg),
        alt_pointer_empty: Pair::new(blank, t[AltGutter]),
        alt_gutter: pair(AltGutter, ListBg),
        marker: pair(Marker, marker_bg),
        current: pair(Current, CurrentBg),
        current_match: pair(CurrentMatch, CurrentBg),
        current_pointer: pair(Pointer, CurrentBg),
        current_empty: Pair::new(blank, t[CurrentBg]),
        current_marker: pair(Marker, CurrentBg),
        spinner: pair(Spinner, InputBg),
        info: pair(Info, InputBg),
        separator: pair(Separator, InputBg),
        scrollbar: pair(Scrollbar, ListBg),
        gap_line: pair(GapLine, ListBg),
        border: pair(Border, Bg),
        border_label: pair(BorderLabel, Bg),
        preview: pair(PreviewFg, PreviewBg),
        preview_label: pair(PreviewLabel, PreviewBg),
        preview_border: pair(PreviewBorder, PreviewBg),
        preview_scrollbar: pair(PreviewScrollbar, PreviewBg),
        preview_spinner: pair(Spinner, PreviewBg),
        list_label: pair(ListLabel, ListBg),
        list_border: pair(ListBorder, ListBg),
        input_border: pair(InputBorder, InputBg),
        input_label: pair(InputLabel, InputBg),
        header: pair(Header, HeaderBg),
        header_border: pair(HeaderBorder, HeaderBg),
        header_label: pair(HeaderLabel, HeaderBg),
        footer: pair(Footer, FooterBg),
        footer_border: pair(FooterBorder, FooterBg),
        footer_label: pair(FooterLabel, FooterBg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(spec: &str) -> Palette {
        let mut t = Theme::empty();
        let base = parse(&mut t, spec).unwrap().unwrap_or(Theme::dark256());
        palette(&t, &base, true, false, Sections::default())
    }

    #[test]
    fn schemes_replace_and_entries_refine() {
        let mut t = Theme::empty();
        assert_eq!(parse(&mut t, "dark,light").unwrap(), Some(Theme::light256()));
        assert_eq!(t, Theme::light256());
        parse(&mut t, "fg:231,bg:232 hl+:bold:#ff0010").unwrap();
        assert_eq!(t[Slot::Fg], Tint::index(231));
        assert_eq!(t[Slot::CurrentMatch], Tint { color: Some(Color::Rgb(255, 0, 16)), attr: BOLD });
        for bad in ["fg", "nope:1", "fg:256", "fg:#12345", "fg:#+12345", "fg:-2", "fg:mauve", "hl:underline-wavy"] {
            assert!(parse(&mut t, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn kinds_of_underline() {
        let p = build("fg:underline-curly,fg+:underline-dashed,hl:underline-double");
        assert_eq!(p.normal.style().attr, Attr::UNDERLINE | Attr::UNDERLINE_CURLY);
        assert_eq!(p.current.style().attr, Attr::UNDERLINE | Attr::UNDERLINE_DASHED | Attr::BOLD);
        // Not the union of the two, which would be a third kind.
        assert_eq!(p.normal.merge(p.matched).style().attr, Attr::UNDERLINE | Attr::UNDERLINE_DOUBLE);
        assert_eq!(p.normal.with_attr(UNDERLINE).style().attr, Attr::UNDERLINE);
        assert_eq!(p.normal.with_attr(BOLD).style().attr, Attr::UNDERLINE | Attr::UNDERLINE_CURLY | Attr::BOLD);
        // From the input, where it used to mean `regular`.
        let curly = Pair::of(Style { attr: Attr::UNDERLINE | Attr::UNDERLINE_CURLY, ..Style::default() });
        assert_eq!(p.current.merge(curly).style().attr, Attr::UNDERLINE | Attr::UNDERLINE_CURLY | Attr::BOLD);
    }

    #[test]
    fn default_palette() {
        let p = build("");
        assert_eq!(p.normal, Pair { fg: Some(Color::Default), bg: Some(Color::Default), attr: 0 });
        assert_eq!(p.current.style(), Style { fg: Color::Indexed(254), bg: Color::Indexed(236), attr: Attr::BOLD });
        assert_eq!(p.matched.style(), Style { fg: Color::Indexed(108), ..Style::default() });
        assert_eq!(p.gutter.style().fg, Color::Indexed(236));
    }

    #[test]
    fn current_line_inherits_from_the_list() {
        let p = build("fg:dim,nth:regular");
        assert!(p.current.style().attr.has(Attr::DIM));
        assert_eq!(p.nth, REGULAR);
        let p = build("fg+:regular:1");
        assert_eq!(p.current.style(), Style { fg: Color::Indexed(1), bg: Color::Indexed(236), attr: Attr::NONE });
    }

    #[test]
    fn no_color_uses_attributes() {
        let p = build("bw");
        assert_eq!(p.current_match.style().attr, Attr::REVERSE | Attr::UNDERLINE | Attr::BOLD);
        assert_eq!(p.current.style(), Style { attr: Attr::REVERSE | Attr::BOLD, ..Style::default() });
    }
}
