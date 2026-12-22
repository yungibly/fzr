//! Border shapes and the characters that draw them. Ported from fzf's tui.go.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Border {
    #[default]
    Undefined,
    /// One line on the side that faces the list.
    Line,
    None,
    /// Takes no space but still makes a section of its own.
    Phantom,
    Rounded,
    Sharp,
    Bold,
    Block,
    ThinBlock,
    Double,
    Dashed,
    Horizontal,
    Vertical,
    Top,
    Bottom,
    Left,
    Right,
    /// Drawn as a separator inside the list border.
    Inline,
}

use Border::*;

const EXPECTED: &str = "invalid border style (expected: rounded|sharp|bold|block|thinblock|double|dashed|horizontal|vertical|top|bottom|left|right|line|inline|none)";

impl Border {
    pub fn parse(name: &str) -> Result<Border, String> {
        Ok(match name {
            "line" => Line,
            "inline" => Inline,
            "rounded" => Rounded,
            "sharp" => Sharp,
            "bold" => Bold,
            "block" => Block,
            "thinblock" => ThinBlock,
            "double" => Double,
            "dashed" => Dashed,
            "horizontal" => Horizontal,
            "vertical" => Vertical,
            "top" => Top,
            "bottom" => Bottom,
            "left" => Left,
            "right" => Right,
            "none" => None,
            _ => return Err(EXPECTED.into()),
        })
    }

    fn boxed(self) -> bool {
        matches!(self, Undefined | Rounded | Sharp | Bold | Block | ThinBlock | Double | Dashed)
    }
    pub fn has_left(self) -> bool {
        self.boxed() || matches!(self, Left | Vertical)
    }
    pub fn has_right(self) -> bool {
        self.boxed() || matches!(self, Right | Vertical)
    }
    pub fn has_top(self) -> bool {
        self.boxed() || matches!(self, Top | Horizontal)
    }
    pub fn has_bottom(self) -> bool {
        self.boxed() || matches!(self, Bottom | Horizontal)
    }
    pub fn visible(self) -> bool {
        self != None
    }
    /// Rows taken above and below the content.
    pub fn lines(self) -> i32 {
        self.has_top() as i32 + self.has_bottom() as i32
    }
    /// Columns taken on both sides: a line and a blank each.
    pub fn columns(self) -> i32 {
        2 * (self.has_left() as i32 + self.has_right() as i32)
    }

    pub fn chars(self, unicode: bool) -> Chars {
        let c = |s: &'static str| {
            let mut it = s.split(' ');
            let mut next = || it.next().unwrap();
            Chars {
                top: next(),
                bottom: next(),
                left: next(),
                right: next(),
                top_left: next(),
                top_right: next(),
                bottom_left: next(),
                bottom_right: next(),
                left_mid: next(),
                right_mid: next(),
            }
        };
        if !unicode {
            return c("- - | | + + + + + +");
        }
        match self {
            Sharp => c("─ ─ │ │ ┌ ┐ └ ┘ ├ ┤"),
            Bold => c("━ ━ ┃ ┃ ┏ ┓ ┗ ┛ ┣ ┫"),
            Block => c("▀ ▄ ▌ ▐ ▛ ▜ ▙ ▟ ▌ ▐"),
            ThinBlock => c("▔ ▁ ▏ ▕ 🭽 🭾 🭼 🭿 ▏ ▕"),
            Double => c("═ ═ ║ ║ ╔ ╗ ╚ ╝ ╠ ╣"),
            Dashed => c("╶ ╶ ┆ ┆ ╭ ╮ ╰ ╯ ├ ┤"),
            _ => c("─ ─ │ │ ╭ ╮ ╰ ╯ ├ ┤"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Chars {
    pub top: &'static str,
    pub bottom: &'static str,
    pub left: &'static str,
    pub right: &'static str,
    pub top_left: &'static str,
    pub top_right: &'static str,
    pub bottom_left: &'static str,
    pub bottom_right: &'static str,
    pub left_mid: &'static str,
    pub right_mid: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sides() {
        for (b, l, r, t, bo) in [
            (Rounded, true, true, true, true),
            (Horizontal, false, false, true, true),
            (Vertical, true, true, false, false),
            (Top, false, false, true, false),
            (Left, true, false, false, false),
            (Line, false, false, false, false),
            (Inline, false, false, false, false),
            (None, false, false, false, false),
        ] {
            assert_eq!((b.has_left(), b.has_right(), b.has_top(), b.has_bottom()), (l, r, t, bo), "{b:?}");
        }
        assert!(Border::parse("wavy").is_err());
        assert_eq!(Border::parse("bold").unwrap().chars(true).top_left, "┏");
        assert_eq!(Border::parse("bold").unwrap().chars(false).top_left, "+");
    }
}
