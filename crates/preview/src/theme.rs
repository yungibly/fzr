//! What a piece of text is, and how each kind looks.
use fzr_core::{Attr, Color, Style};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Class {
    Text,
    Comment,
    String,
    /// Escapes and interpolations inside strings, entities in markup.
    Escape,
    Number,
    Constant,
    Keyword,
    Type,
    Function,
    /// Preprocessor directives, macros, attributes and decorators.
    Preproc,
    Variable,
    Tag,
    /// Attribute names in markup, options of shell commands, CSS properties.
    Attribute,
    /// Keys of JSON, YAML, TOML and INI files.
    Key,
    Heading,
    Strong,
    Emphasis,
    Code,
    Link,
    /// List bullets, quote marks and similar signs in prose.
    Marker,
    Insert,
    Delete,
    Hunk,
    /// Stand-ins for characters that must not reach the terminal.
    Special,
    Directory,
    Symlink,
    Executable,
    /// Remarks that are not part of the file, such as "empty file".
    Note,
    Error,
}

const CLASSES: usize = Class::Error as usize + 1;

/// A style for every [`Class`], and one laid over the focused line.
#[derive(Clone, Debug, PartialEq)]
pub struct Theme {
    styles: [Style; CLASSES],
    /// Colours that are not `Default`, and all attributes, are added to the
    /// text of the line given by `Request::line`. The default style adds
    /// nothing, for callers that mark the row themselves.
    pub focus: Style,
}

impl Default for Theme {
    fn default() -> Self {
        Theme::ansi()
    }
}

impl Theme {
    /// No colours or attributes at all.
    pub fn plain() -> Self {
        Theme { styles: [Style::default(); CLASSES], focus: Style::default() }
    }

    /// The terminal's own palette. Only the six darker hues are used: the
    /// bright ones, black and white each vanish on some common background.
    pub fn ansi() -> Self {
        const RED: u8 = 1;
        const GREEN: u8 = 2;
        const YELLOW: u8 = 3;
        const BLUE: u8 = 4;
        const MAGENTA: u8 = 5;
        const CYAN: u8 = 6;
        let mut t = Theme::plain();
        let mut set = |class, color: Option<u8>, attr| {
            let fg = color.map_or(Color::Default, Color::Indexed);
            t.styles[class as usize] = Style { fg, bg: Color::Default, attr };
        };
        set(Class::Comment, None, Attr::DIM | Attr::ITALIC);
        set(Class::String, Some(GREEN), Attr::NONE);
        set(Class::Escape, Some(CYAN), Attr::NONE);
        set(Class::Number, Some(YELLOW), Attr::NONE);
        set(Class::Constant, Some(YELLOW), Attr::NONE);
        set(Class::Keyword, Some(MAGENTA), Attr::NONE);
        set(Class::Type, Some(CYAN), Attr::NONE);
        set(Class::Function, Some(BLUE), Attr::NONE);
        set(Class::Preproc, Some(RED), Attr::NONE);
        set(Class::Variable, Some(CYAN), Attr::NONE);
        set(Class::Tag, Some(BLUE), Attr::NONE);
        set(Class::Attribute, Some(YELLOW), Attr::NONE);
        set(Class::Key, Some(BLUE), Attr::NONE);
        set(Class::Heading, Some(MAGENTA), Attr::BOLD);
        set(Class::Strong, None, Attr::BOLD);
        set(Class::Emphasis, None, Attr::ITALIC);
        set(Class::Code, Some(GREEN), Attr::NONE);
        set(Class::Link, Some(BLUE), Attr::UNDERLINE);
        set(Class::Marker, Some(MAGENTA), Attr::NONE);
        set(Class::Insert, Some(GREEN), Attr::NONE);
        set(Class::Delete, Some(RED), Attr::NONE);
        set(Class::Hunk, Some(CYAN), Attr::NONE);
        set(Class::Special, Some(RED), Attr::DIM);
        set(Class::Directory, Some(BLUE), Attr::BOLD);
        set(Class::Symlink, Some(CYAN), Attr::NONE);
        set(Class::Executable, Some(GREEN), Attr::BOLD);
        set(Class::Note, None, Attr::DIM);
        set(Class::Error, Some(RED), Attr::NONE);
        t.focus = Style { attr: Attr::UNDERLINE, ..Style::default() };
        t
    }

    pub fn style(&self, class: Class) -> Style {
        self.styles[class as usize]
    }

    pub fn set(&mut self, class: Class, style: Style) {
        self.styles[class as usize] = style;
    }
}

/// `over` on top of `under`: colours it leaves at their default show through.
pub(crate) fn overlay(under: Style, over: Style) -> Style {
    let pick = |over, under| if over == Color::Default { under } else { over };
    Style {
        fg: pick(over.fg, under.fg),
        bg: pick(over.bg, under.bg),
        attr: under.attr | over.attr,
    }
}
