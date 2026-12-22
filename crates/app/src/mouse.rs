//! What clicking, dragging and scrolling do. Ported from fzf's terminal.go.
use crate::app::App;
use crate::keymap::{Event, Gesture, Trigger};
use crate::layout::{Rect, Role};
use crate::options::{Layout, Position, Size};
use crate::state::Clicked;
use fzr_tui::{self as tui, Button, Mods, MouseKind};
use std::time::{Duration, Instant};

/// What holding the button and moving the pointer does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Drag {
    #[default]
    Nothing,
    /// Scrolls the preview, from this row.
    Preview(i32),
    PreviewBar,
    /// Resizes the preview by its own border, or by the list's next to it.
    PreviewBorder { of_list: bool },
    ListBar,
}

#[derive(Default)]
pub struct Mouse {
    drag: Drag,
    down: bool,
    /// Where the button was pressed.
    at: (i32, i32),
    /// The item under the last press, and when that was.
    item: Option<(Instant, usize)>,
    /// Whether the last event has been left to what is bound to it.
    passed_on: bool,
}

impl App {
    fn gesture(&mut self, g: Gesture) {
        self.mouse.passed_on = true;
        if let Some(list) = self.keymap.get(Trigger::Mouse(g)).cloned() {
            self.run(&list);
        }
    }

    pub fn on_mouse(&mut self, m: tui::Mouse) {
        if self.s.waiting.since.is_some() || self.s.following.blocked {
            return;
        }
        self.mouse.passed_on = false;
        self.follow(m);
        // To press the button is an action of its own to what is bound to a
        // click.
        if !self.mouse.passed_on {
            self.s.action_name = "mouse".to_owned();
        }
    }

    fn follow(&mut self, m: tui::Mouse) {
        let (x, y) = (m.x, m.y);
        let shifted = m.mods != Mods::NONE;
        let preview = self.s.areas.preview;
        let list = self.s.areas.list.inner;
        let over_preview = preview.is_some_and(|p| p.inner.contains(x, y));

        let (down, button) = match m.kind {
            MouseKind::ScrollUp | MouseKind::ScrollDown => {
                let up = m.kind == MouseKind::ScrollUp;
                if list.contains(x, y) && self.s.len() > 0 {
                    self.gesture(match (up, shifted) {
                        (true, false) => Gesture::ScrollUp,
                        (true, true) => Gesture::ShiftScrollUp,
                        (false, false) => Gesture::ScrollDown,
                        (false, true) => Gesture::ShiftScrollDown,
                    });
                } else if over_preview {
                    self.gesture(if up { Gesture::PreviewScrollUp } else { Gesture::PreviewScrollDown });
                }
                return;
            }
            MouseKind::Down(b) | MouseKind::Drag(b) => (true, b),
            MouseKind::Up { button, .. } => (false, button),
        };
        let pressed = down && !self.mouse.down;
        let clicked = !down && self.mouse.down && self.mouse.at == (x, y);
        self.mouse.down = down;
        if pressed {
            let same = std::mem::replace(&mut self.mouse.at, (x, y)) == (x, y);
            self.mouse.item = self.mouse.item.filter(|i| same && i.0.elapsed() < Duration::from_millis(500));
            self.mouse.drag = self.drag_at(x, y);
        }
        if !down {
            self.mouse.drag = Drag::Nothing;
        }

        match self.mouse.drag {
            Drag::Preview(from) => {
                if y != from {
                    self.scroll_preview((from - y) as i64);
                    self.mouse.drag = Drag::Preview(y);
                }
                return;
            }
            Drag::PreviewBar => return self.drag_preview_bar(y),
            Drag::PreviewBorder { of_list } => return self.resize_preview(x, y, of_list),
            Drag::ListBar => return self.drag_list_bar(y),
            Drag::Nothing => {}
        }

        if let Some(input) = self.s.areas.input.map(|i| i.inner)
            && input.contains(x, y)
        {
            let row = if self.s.o.layout == Layout::Reverse { 0 } else { input.h - 1 };
            if y - input.y == row {
                self.click_query(x - input.x);
            }
            return;
        }
        if self.click_section(x, y, clicked) || !list.contains(x, y) {
            return;
        }

        let line = self.s.list_line(y);
        let first = self.s.input_rows_in_list() + self.s.header_rows_in_list();
        let mut item = self.s.item_at(line);
        // Selecting an item may scroll the list. The second click is meant for
        // the item that the first one was on.
        if let (Some(item), Some((_, first))) = (&mut item, self.mouse.item)
            && self.mouse.at == (x, y)
        {
            *item = first.min(self.s.len() - 1);
        }
        if line >= first && item.is_none() {
            return;
        }
        let double = matches!(m.kind, MouseKind::Up { double: true, .. });
        if let Some(position) = item
            && double
            && x - list.x < list.w - 1
        {
            self.s.cursor = position;
            return self.gesture(Gesture::DoubleClick);
        }
        if down {
            if let Some(position) = item {
                self.s.cursor = position;
                if pressed {
                    self.mouse.item = Some((Instant::now(), position));
                }
                self.gesture(match (button == Button::Left, shifted) {
                    (true, false) => Gesture::LeftClick,
                    (true, true) => Gesture::ShiftLeftClick,
                    (false, false) => Gesture::RightClick,
                    (false, true) => Gesture::ShiftRightClick,
                });
            } else if line == 0 && !self.s.o.no_input && self.s.areas.input.is_none() {
                self.click_query(x - list.x);
            }
            return;
        }
        if clicked && self.s.header_rows_in_list() > 0 {
            let rows = self.s.header_rows_in_list();
            let line = line - if self.s.o.header_first { 0 } else { self.s.input_rows_in_list() };
            let column = x - list.x - self.s.pointer_width() - self.s.marker_width();
            if (0..rows).contains(&line) && column >= 0 {
                let line = if self.s.o.layout == Layout::Reverse { line + 1 } else { rows - line };
                self.click_header(line, column);
            }
        }
    }

    fn drag_at(&self, x: i32, y: i32) -> Drag {
        if let Some(p) = &self.s.areas.preview {
            let (inner, outer) = (p.inner, p.outer);
            let headers = self.s.window().header_lines as i32;
            if inner.contains(x, y) {
                return Drag::Preview(y);
            }
            if x == inner.x + inner.w && y >= inner.y + headers && y < inner.y + inner.h {
                return Drag::PreviewBar;
            }
            let (list, border) = (self.s.areas.list.outer, self.s.areas.list.border);
            let within_x = x >= outer.x && x < outer.x + outer.w;
            let within_y = y >= outer.y && y < outer.y + outer.h;
            let (top, bottom) = (|r: Rect| r.y, |r: Rect| r.y + r.h - 1);
            let (left, right) = (|r: Rect| r.x, |r: Rect| r.x + r.w - 1);
            let (own, of_list) = match self.preview_side() {
                Position::Up => (within_x && y == bottom(outer), border.has_top() && within_x && y == top(list)),
                Position::Down => (within_x && y == top(outer), border.has_bottom() && within_x && y == bottom(list)),
                Position::Left => (within_y && x == right(outer), border.has_left() && within_y && x == left(list)),
                _ => (within_y && x == left(outer), border.has_right() && within_y && x == right(list)),
            };
            if own || of_list {
                return Drag::PreviewBorder { of_list: !own };
            }
        }
        let list = self.s.areas.list.inner;
        let first = self.s.input_rows_in_list() + self.s.header_rows_in_list();
        if list.contains(x, y) && x == list.x + list.w - 1 && self.s.list_line(y) >= first {
            return Drag::ListBar;
        }
        Drag::Nothing
    }

    /// Where the preview is, seen from the list.
    fn preview_side(&self) -> Position {
        match (self.s.window().position, self.s.o.layout) {
            (Position::Next, Layout::Reverse) => Position::Up,
            (Position::Next, _) => Position::Down,
            (side, _) => side,
        }
    }

    fn click_query(&mut self, column: i32) {
        let column = column - self.s.prompt_width();
        if !self.s.o.no_input {
            self.s.line.click(column.max(0) as usize);
        }
    }

    fn click_header(&mut self, line: i32, column: i32) {
        self.s.header_click = Clicked { line: line as usize, column: column as usize + 1 };
        self.run_bound(Event::ClickHeader);
    }

    fn run_bound(&mut self, e: Event) {
        self.mouse.passed_on = true;
        if let Some(list) = self.keymap.get(Trigger::Event(e)).cloned() {
            self.run(&list);
        }
    }

    /// Clicks in a header or footer with an area of its own.
    fn click_section(&mut self, x: i32, y: i32, clicked: bool) -> bool {
        let a = &self.s.areas;
        let own = [(Role::Header, a.header), (Role::HeaderLines, a.header_lines), (Role::Footer, a.footer)];
        let own = own.into_iter().filter_map(|(role, s)| Some((role, s?.inner, s?.border)));
        let inline = a.inline.iter().map(|i| (i.role, i.rect, crate::border::Border::Inline));
        let Some((role, rect, border)) = own.chain(inline).find(|s| s.1.contains(x, y)) else { return false };
        let indent = self.s.spec().indent(self.s.pointer_width() + self.s.marker_width(), border);
        let (column, row) = (x - rect.x - indent, y - rect.y + 1);
        if !clicked || column < 0 {
            return true;
        }
        let reverse = self.s.o.layout == Layout::Reverse;
        let lines_apart = self.s.spec().header_lines_section().is_some();
        match role {
            Role::Footer => {
                self.s.footer_click = Clicked { line: row as usize, column: column as usize + 1 };
                self.run_bound(Event::ClickFooter);
            }
            Role::Header => {
                let before = if !reverse && lines_apart { self.s.o.header_lines as i32 } else { 0 };
                self.click_header(row + before, column);
            }
            Role::HeaderLines => {
                let before = if reverse { self.s.o.header.len() as i32 } else { 0 };
                self.click_header(row + before, column);
            }
        }
        true
    }

    fn drag_list_bar(&mut self, y: i32) {
        let s = &mut self.s;
        let (length, start) = s.scrollbar();
        if length == 0 {
            return;
        }
        let first = s.input_rows_in_list() + s.header_rows_in_list();
        let rect = s.areas.list.inner;
        let line = s.list_line(y.clamp(rect.y, rect.y + rect.h - 1));
        let rows = s.rows();
        let to = (line - first - length as i32 / 2).clamp(0, (rows - length) as i32);
        if to != start as i32 {
            // The reverse of how the bar's place follows from the offset.
            let per_item = s.average_height() as f64;
            let hidden = s.len() as f64 * per_item - rows as f64;
            let offset = (to as f64 * hidden / (rows as f64 * per_item - length as f64)).ceil().max(0.0) as usize;
            s.cursor = (offset + s.cursor).saturating_sub(s.offset);
            s.offset = offset;
        }
    }

    fn drag_preview_bar(&mut self, y: i32) {
        let Some(area) = self.s.areas.preview.map(|p| p.inner) else { return };
        let window = self.s.window().clone();
        let headers = window.header_lines as i32;
        let height = area.h - headers;
        let (length, _) = self.s.preview.scrollbar(&window, area.h);
        let length = length as i32;
        if length == 0 || length >= height {
            return;
        }
        let y = (y - area.y - headers - length / 2).clamp(0, height - length);
        let total = self.s.preview.total() as i32 - headers;
        let offset = headers + (y as f64 * (total - height) as f64 / (height - length) as f64).ceil() as i32;
        let sign = self.s.preview_sign().to_owned();
        self.s.preview.scroll_to(offset as i64, &window, area, &sign);
    }

    fn resize_preview(&mut self, x: i32, y: i32, of_list: bool) {
        let Some(p) = self.s.areas.preview else { return };
        let (inner, outer) = (p.inner, p.outer);
        let list = self.s.areas.list.outer;
        // Sections between the two must not make the first click jump.
        let gap = |n: i32| if of_list && self.s.window().position == Position::Next { n } else { 0 };
        let (old, new) = match self.preview_side() {
            Position::Up => {
                (inner.h, y - outer.y - (outer.h - inner.h) + 1 - gap(list.y - outer.y - outer.h))
            }
            Position::Down => (inner.h, inner.h - (y - outer.y) - gap(outer.y - list.y - list.h)),
            Position::Left => (inner.w, x - outer.x - (outer.w - inner.w) + 1),
            _ => (inner.w, inner.w - (x - outer.x)),
        };
        let new = (new - of_list as i32).max(1);
        if new != old {
            self.s.window_mut().size = Size { value: new as f64, percent: false };
            self.show_window(true);
        }
    }
}
