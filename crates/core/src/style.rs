//! Terminal styling, independent of any terminal.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Color {
    /// The terminal's own default foreground or background.
    #[default]
    Default,
    /// Palette index: 0-15 are the ANSI colours, 16-255 the extended palette.
    Indexed(u8),
    Rgb(u8, u8, u8),
}

/// Bit set of text attributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Attr(pub u16);

impl Attr {
    pub const NONE: Attr = Attr(0);
    pub const BOLD: Attr = Attr(1);
    pub const DIM: Attr = Attr(2);
    pub const ITALIC: Attr = Attr(4);
    pub const UNDERLINE: Attr = Attr(8);
    pub const BLINK: Attr = Attr(16);
    pub const REVERSE: Attr = Attr(32);
    pub const STRIKE: Attr = Attr(64);
    /// Holds one of the four styles below, or none for a plain underline.
    pub const UNDERLINE_STYLE: Attr = Attr(0b111 << 7);
    pub const UNDERLINE_DOUBLE: Attr = Attr(1 << 7);
    pub const UNDERLINE_CURLY: Attr = Attr(2 << 7);
    pub const UNDERLINE_DOTTED: Attr = Attr(3 << 7);
    pub const UNDERLINE_DASHED: Attr = Attr(4 << 7);
    /// On a span without length: fill the line from there on with the span's
    /// background. Never on others.
    pub const FULL_BG: Attr = Attr(1 << 10);
    pub fn has(self, other: Attr) -> bool {
        self.0 & other.0 == other.0
    }
    pub fn without(self, other: Attr) -> Attr {
        Attr(self.0 & !other.0)
    }
}
impl std::ops::BitOr for Attr {
    type Output = Attr;
    fn bitor(self, o: Attr) -> Attr {
        Attr(self.0 | o.0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Style {
    pub fg: Color,
    pub bg: Color,
    pub attr: Attr,
}

/// `style` applies to bytes `start..end` of some text. Spans in a list are
/// sorted and do not overlap; gaps mean the default style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub end: u32,
    pub style: Style,
}
