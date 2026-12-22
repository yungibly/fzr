//! What the renderer draws on: a terminal frame, or cells in memory in tests.
use crate::layout::Rect;
use fzr_core::Style;

pub trait Canvas {
    fn size(&self) -> (u16, u16);
    /// See [`fzr_tui::Frame::put`].
    fn put(&mut self, x: u16, y: u16, max_x: u16, text: &str, style: Style) -> u16;
    fn fill(&mut self, x: u16, y: u16, w: u16, h: u16, style: Style);
    fn cursor(&mut self, at: Option<(u16, u16)>);
}

impl Canvas for fzr_tui::Frame<'_> {
    fn size(&self) -> (u16, u16) {
        self.size()
    }
    fn put(&mut self, x: u16, y: u16, max_x: u16, text: &str, style: Style) -> u16 {
        self.put(x, y, max_x, text, style)
    }
    fn fill(&mut self, x: u16, y: u16, w: u16, h: u16, style: Style) {
        self.fill(x, y, w, h, style)
    }
    fn cursor(&mut self, at: Option<(u16, u16)>) {
        self.cursor(at)
    }
}

/// A rectangle of the canvas with coordinates of its own. Whatever lies
/// outside of it is cut off.
pub struct Win<'a> {
    pub canvas: &'a mut dyn Canvas,
    pub rect: Rect,
}

impl Win<'_> {
    /// Draws `text` and returns the column after it.
    pub fn put(&mut self, x: i32, y: i32, text: &str, style: Style) -> i32 {
        self.put_until(x, y, self.rect.w, text, style)
    }

    pub fn put_until(&mut self, x: i32, y: i32, max_x: i32, text: &str, style: Style) -> i32 {
        let r = self.rect;
        let max_x = max_x.min(r.w);
        if x < 0 || x >= max_x || y < 0 || y >= r.h || r.x < 0 || r.y < 0 {
            return x;
        }
        self.canvas.put((r.x + x) as u16, (r.y + y) as u16, (r.x + max_x) as u16, text, style) as i32 - r.x
    }

    pub fn fill(&mut self, x: i32, y: i32, w: i32, h: i32, style: Style) {
        let r = self.rect;
        let (left, top) = (x.max(0), y.max(0));
        let (right, bottom) = ((x + w).min(r.w), (y + h).min(r.h));
        if left < right && top < bottom && r.x >= 0 && r.y >= 0 {
            let (w, h) = ((right - left) as u16, (bottom - top) as u16);
            self.canvas.fill((r.x + left) as u16, (r.y + top) as u16, w, h, style);
        }
    }

    pub fn clear(&mut self, style: Style) {
        self.fill(0, 0, self.rect.w, self.rect.h, style);
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::text::clusters;

    /// Cells in memory.
    pub struct Page {
        pub w: u16,
        pub cells: Vec<(String, Style)>,
        pub cursor: Option<(u16, u16)>,
    }

    impl Page {
        pub fn new(w: u16, h: u16) -> Page {
            Page { w, cells: vec![(" ".into(), Style::default()); w as usize * h as usize], cursor: None }
        }
        /// The text of every row, without blanks at the end.
        pub fn rows(&self) -> Vec<String> {
            let text = |r: &[(String, Style)]| r.iter().map(|c| c.0.as_str()).collect::<String>().trim_end().to_owned();
            self.cells.chunks(self.w as usize).map(text).collect()
        }
        pub fn style(&self, x: usize, y: usize) -> Style {
            self.cells[y * self.w as usize + x].1
        }
    }

    impl Canvas for Page {
        fn size(&self) -> (u16, u16) {
            (self.w, (self.cells.len() / self.w as usize) as u16)
        }
        fn put(&mut self, x: u16, y: u16, max_x: u16, text: &str, style: Style) -> u16 {
            let mut x = x;
            for c in clusters(text) {
                let shown = c.text.replace('\n', "␊").replace('\r', "␍");
                if x + c.width as u16 > max_x {
                    break;
                }
                for i in 0..c.width as u16 {
                    let cell = &mut self.cells[y as usize * self.w as usize + (x + i) as usize];
                    *cell = (if i == 0 { shown.clone() } else { String::new() }, style);
                }
                x += c.width as u16;
            }
            x
        }
        fn fill(&mut self, x: u16, y: u16, w: u16, h: u16, style: Style) {
            for row in y..y + h {
                for col in x..x + w {
                    self.cells[row as usize * self.w as usize + col as usize] = (" ".into(), style);
                }
            }
        }
        fn cursor(&mut self, at: Option<(u16, u16)>) {
            self.cursor = at;
        }
    }

    #[test]
    fn windows_clip() {
        let mut p = Page::new(6, 3);
        let mut w = Win { canvas: &mut p, rect: Rect { x: 1, y: 1, w: 3, h: 1 } };
        assert_eq!(w.put(0, 0, "abcdef", Style::default()), 3);
        assert_eq!(w.put(3, 0, "x", Style::default()), 3);
        w.put(0, 1, "zz", Style::default());
        w.put(0, -1, "zz", Style::default());
        w.fill(-5, -5, 6, 20, Style::default());
        assert_eq!(p.rows(), ["", "  bc", ""]);
    }
}
