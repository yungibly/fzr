//! Where everything goes. Ported from fzf's terminal.go (`resizeWindows`).
use crate::border::Border;
use crate::options::{self, InfoStyle, Layout, Position, PreviewWindow, Quad, Size};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    fn new(x: i32, y: i32, w: i32, h: i32) -> Rect {
        Rect { x, y, w: w.max(0), h: h.max(0) }
    }
    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x && x < self.x + self.w && y >= self.y && y < self.y + self.h
    }
    /// What is left of a box inside its border.
    fn inside(self, border: Border) -> Rect {
        let left = if border.has_left() { 2 } else { 0 };
        Rect::new(
            self.x + left,
            self.y + border.has_top() as i32,
            self.w - border.columns(),
            self.h - border.lines(),
        )
    }
}

/// A section with a border of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Section {
    pub outer: Rect,
    pub inner: Rect,
    pub border: Border,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Header,
    HeaderLines,
    Footer,
}

/// A section drawn inside the list border, next to one of its edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inline {
    pub role: Role,
    pub rect: Rect,
    /// Row of the line between this section and the list's side.
    pub separator: i32,
    /// Above the list rather than below it.
    pub top: bool,
    /// Touches the border, whose corners then take this section's colour.
    pub outermost: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Areas {
    /// The size inside margin, border and padding.
    pub width: i32,
    pub height: i32,
    pub border: Option<Section>,
    pub list: Section,
    /// `None` when the input is drawn at the edge of the list area.
    pub input: Option<Section>,
    /// `None` when the header is drawn in the list area, or not at all.
    pub header: Option<Section>,
    pub header_lines: Option<Section>,
    pub footer: Option<Section>,
    pub inline: Vec<Inline>,
    pub preview: Option<Section>,
    /// The preview uses the layout for small sizes.
    pub alternative: bool,
}

/// Everything the geometry depends on.
#[derive(Clone, Debug)]
pub struct Spec<'a> {
    pub width: i32,
    pub height: i32,
    pub margin: &'a Quad,
    pub padding: &'a Quad,
    pub layout: Layout,
    pub border: Border,
    pub list_border: Border,
    pub input_border: Border,
    pub header_border: Border,
    /// `Undefined` lets the header's border decide.
    pub header_lines_border: Border,
    pub footer_border: Border,
    pub no_input: bool,
    pub info: InfoStyle,
    /// The separator is not empty, and is the default one.
    pub separator: bool,
    pub separator_default: bool,
    pub header_visible: bool,
    pub header: i32,
    pub header_lines: i32,
    pub header_first: bool,
    pub footer: i32,
    pub scrollbar: bool,
    pub preview: &'a PreviewWindow,
    /// There is something to preview with.
    pub preview_active: bool,
    /// Or an action could bring that.
    pub previewer: bool,
    /// Show the preview even if it is hidden, for `preview(…)`.
    pub preview_forced: bool,
}

const MIN_WIDTH: i32 = 4;
const MIN_HEIGHT: i32 = 3;

/// Sides that `line` and `inline` borders end up with.
pub fn resolve_borders(o: &options::Options, fullscreen: bool) -> [Border; 6] {
    let reverse = o.layout == Layout::Reverse;
    let line = |b: Border, side: Border| if b == Border::Line { side } else { b };
    let toward_bottom = |bottom: bool| if bottom { Border::Bottom } else { Border::Top };
    // Only a border with both horizontal lines can hold inline sections.
    let holds_inline = o.list_border.has_top() && o.list_border.has_bottom();
    let inline = |b: Border| if b == Border::Inline && !holds_inline { Border::Line } else { b };
    [
        line(o.border, if fullscreen { Border::None } else { Border::Top }),
        o.list_border,
        line(o.input_border, toward_bottom(reverse)),
        line(inline(o.header_border), toward_bottom(reverse)),
        line(inline(o.header_lines_border), toward_bottom(o.layout != Layout::Default)),
        line(inline(o.footer_border), toward_bottom(!reverse)),
    ]
}

fn fit(base: i32, size: Size, occupied: i32, min: i32) -> i32 {
    let max = (base - occupied).max(min);
    let wanted = if size.percent { (base as f64 * 0.01 * size.value) as i32 } else { size.value as i32 + min - 1 };
    wanted.clamp(min, max)
}

impl Spec<'_> {
    fn has_preview(&self) -> bool {
        self.preview_active && self.preview.visible()
    }

    fn visible_header(&self) -> i32 {
        if self.header_visible { self.header + self.header_lines } else { 0 }
    }

    /// The border of a separate section for `--header-lines`, if there is one.
    pub fn header_lines_section(&self) -> Option<Border> {
        if !self.header_visible || self.header_lines == 0 {
            return None;
        }
        if self.header_lines_border != Border::Undefined {
            return Some(self.header_lines_border);
        }
        let border = match self.header_border {
            Border::None => Border::Phantom,
            _ if self.header > 0 => Border::Phantom,
            b => b,
        };
        let separate = match (self.layout, self.header) {
            (Layout::ReverseList, _) => true,
            (_, 0) => self.header_first && border == Border::Phantom,
            _ => self.header_first,
        };
        separate.then_some(border)
    }

    fn header_section(&self) -> bool {
        if !self.header_visible {
            false
        } else if self.header_lines_section().is_some() {
            self.header > 0
        } else if self.header_border.visible() || self.header_first {
            self.visible_header() > 0
        } else {
            self.input_border.visible()
        }
    }

    fn faces_input(&self, border: Border) -> bool {
        match self.layout {
            _ if border == Border::Inline => true,
            Layout::Reverse => border.has_top(),
            _ => border.has_bottom(),
        }
    }

    /// Some border already draws a line between the input and the list.
    fn separated_by_border(&self) -> bool {
        if options::input_border_faces_list(self.layout, self.input_border) {
            return true;
        }
        let next = |w: &PreviewWindow| w.position == Position::Next;
        let windows = || std::iter::once(self.preview).chain(self.preview.alternative.as_deref());
        if windows().any(next) && self.previewer {
            // Without a command, `preview(…)` opens the window at any time.
            return self.preview_active && windows().all(|w| {
                next(w) && !w.hidden && w.size.value > 0.0 && self.faces_input(w.border(self.layout))
            });
        }
        let lines = self.header_lines_section();
        let header = self.header_section();
        if !(next(self.preview) || self.input_border.visible() || header || lines.is_some()) {
            return false;
        }
        if header && self.visible_header() > 0 && !self.header_first && self.header_border != Border::Inline {
            return self.faces_input(self.header_border);
        }
        match lines {
            Some(b) if self.layout != Layout::ReverseList && (header || !self.header_first) => self.faces_input(b),
            _ => self.faces_input(self.list_border),
        }
    }

    /// Whether the separator is drawn.
    pub fn separator_shown(&self) -> bool {
        self.separator && !(self.separator_default && self.separated_by_border())
    }

    /// Rows of the input section without its border: the prompt, and the info
    /// line if it is on its own.
    pub fn input_rows(&self) -> i32 {
        if self.no_input {
            0
        } else if options::info_on_prompt_line(self.info, self.separator_shown()) {
            1
        } else {
            2
        }
    }

    fn min_preview(&self, w: &PreviewWindow) -> (i32, i32) {
        let border = w.border(self.layout);
        let beside = matches!(w.position, Position::Left | Position::Right);
        let bar = beside && self.scrollbar && !border.has_right();
        (1 + border.columns() + bar as i32, 1 + border.lines())
    }

    /// Margin and padding as top, right, bottom, left, shrunk if necessary.
    fn spacing(&self) -> ([i32; 4], [i32; 4]) {
        let cells = |i: usize, s: Size| {
            let base = if i.is_multiple_of(2) { self.height } else { self.width };
            if s.percent { (base as f64 * s.value * 0.01) as i32 } else { s.value as i32 }
        };
        let b = self.border;
        let extra = [
            b.has_top() as i32,
            2 * b.has_right() as i32,
            b.has_bottom() as i32,
            2 * b.has_left() as i32,
        ];
        let mut padding = std::array::from_fn(|i| cells(i, self.padding[i]));
        let mut margin: [i32; 4] = std::array::from_fn(|i| cells(i, self.margin[i]) + extra[i]);

        let mut min_width = MIN_WIDTH;
        let mut min_height = MIN_HEIGHT - self.no_input as i32 - (self.input_rows() < 2) as i32;
        if self.has_preview() {
            let (w, h) = self.min_preview(self.preview);
            if matches!(self.preview.position, Position::Left | Position::Right) {
                min_width += w;
                min_height = min_height.max(h);
            } else {
                min_height += h;
                min_width = min_width.max(w);
            }
        }
        let mut shrink = |a: usize, b: usize, max: i32, min: i32| {
            let min = min.min(max);
            let sum = margin[a] + margin[b] + padding[a] + padding[b];
            if max - sum < min {
                let desired = max - min;
                for i in [a, b] {
                    padding[i] = desired * padding[i] / sum;
                    margin[i] = extra[i].max(desired * margin[i] / sum);
                }
            }
        };
        shrink(1, 3, self.width, min_width);
        shrink(0, 2, self.height, min_height);
        (margin, padding)
    }

    /// Rows taken by the border, margin and padding.
    pub fn frame(&self) -> i32 {
        let (margin, padding) = self.spacing();
        margin[0] + margin[2] + padding[0] + padding[2]
    }

    /// Rows within the frame taken by everything but the list and the preview,
    /// for `--height=~…`.
    pub fn overhead(&self) -> i32 {
        let section = |b: Border| if b == Border::Inline { 1 } else { b.lines() };
        let mut n = self.list_border.lines();
        if !self.no_input {
            n += self.input_rows() + self.input_border.lines();
        }
        if self.header_visible {
            n += self.header + self.header_lines;
            n += if self.header_section() { section(self.header_border) } else { 0 };
            n += self.header_lines_section().map_or(0, section);
        }
        if self.footer > 0 {
            n += section(self.footer_border) + self.footer;
        }
        n
    }

    /// The preview's size along its axis, before the list's needs are known.
    fn preview_size(&self, w: &PreviewWindow, width: i32, height: i32) -> i32 {
        let (min_w, min_h) = self.min_preview(w);
        if matches!(w.position, Position::Left | Position::Right) {
            let border = self.list_border;
            let min_list = MIN_WIDTH + 2 * border.has_left() as i32 + border.has_right() as i32;
            fit(width, w.size, min_list, min_w)
        } else {
            let min_list = MIN_HEIGHT - self.no_input as i32 - (self.input_rows() < 2) as i32;
            fit(height, w.size, min_list, min_h)
        }
    }

    pub fn areas(&self) -> Areas {
        let (margin, padding) = self.spacing();
        let mut out = Areas::default();
        let b = self.border;
        let frame = Rect::new(
            margin[3],
            margin[0],
            self.width - margin[1] - margin[3],
            self.height - margin[0] - margin[2],
        );
        if b.visible() {
            let outer = Rect::new(
                frame.x - 2 * b.has_left() as i32,
                frame.y - b.has_top() as i32,
                frame.w + b.columns(),
                frame.h + b.lines(),
            );
            out.border = Some(Section { outer, inner: frame, border: b });
        }
        let area = Rect::new(
            frame.x + padding[3],
            frame.y + padding[0],
            frame.w - padding[1] - padding[3],
            frame.h - padding[0] - padding[2],
        );
        (out.width, out.height) = (area.w, area.h);

        let reverse = self.layout == Layout::Reverse;
        let input_rows = self.input_rows();
        let header_lines = self.header_lines_section();
        let has_header = self.header_section();

        // Which of the two preview layouts applies.
        let mut preview = None;
        if self.has_preview() || self.preview_forced {
            let w = self.preview;
            let too_small =
                || w.threshold > 0 && self.preview_size(w, area.w, area.h) < w.threshold && w.size.value > 0.0;
            let chosen = match &w.alternative {
                Some(alt) if too_small() => {
                    out.alternative = true;
                    alt
                }
                _ => w,
            };
            if (!chosen.hidden || self.preview_forced) && chosen.size.value > 0.0 {
                preview = Some(chosen);
            }
        }
        // As in fzf, a hidden preview next to the input still separates it.
        let position = if out.alternative {
            self.preview.alternative.as_ref().map_or(self.preview.position, |a| a.position)
        } else {
            self.preview.position
        };
        let has_input = !self.no_input
            && (self.input_border.visible() || has_header || header_lines.is_some() || position == Position::Next);

        // Rows left while sections above and below the list claim theirs.
        let mut left = area.h;
        let mut above = 0;
        let mut below = 0;
        let mut input_height = 0;
        if has_input {
            input_height = (self.input_border.lines() + input_rows).clamp(0, left.max(0));
            left -= input_height;
            *(if reverse { &mut above } else { &mut below }) += input_height;
        } else {
            left -= input_rows;
        }
        if self.has_preview() && !matches!(position, Position::Left | Position::Right) {
            let w = if out.alternative { self.preview.alternative.as_deref() } else { None };
            left -= self.min_preview(w.unwrap_or(self.preview)).1;
        }

        // Inline sections, from the border inwards.
        let mut inline: Vec<(Role, bool, i32)> = Vec::new();
        let list_lines = self.list_border.lines();
        let mut add_inline = |role: Role, top: bool, inner: bool, rows: i32, left: i32| {
            let used: i32 = inline.iter().filter(|s| s.2 > 0).map(|s| s.2 + 1).sum();
            let room = left - list_lines - used - 1;
            let rows = if room < 2 { 0 } else { rows.clamp(1, room - 1) };
            let at = if inner { inline.len() } else { 0 };
            inline.insert(at, (role, top, rows));
        };

        let mut header_height = 0;
        if has_header {
            let lines = if header_lines.is_some() { 0 } else { self.header_lines };
            let rows = self.header + lines;
            if self.header_border == Border::Inline {
                add_inline(Role::Header, reverse, false, rows, left);
            } else {
                header_height = (self.header_border.lines() + rows).clamp(0, left.max(0));
                left -= header_height;
                *(if reverse { &mut above } else { &mut below }) += header_height;
            }
        }
        let mut lines_height = 0;
        if let Some(border) = header_lines {
            let top = self.layout != Layout::Default;
            if border == Border::Inline {
                add_inline(Role::HeaderLines, top, true, self.header_lines, left);
            } else {
                lines_height = (border.lines() + self.header_lines).clamp(0, left.max(0));
                left -= lines_height;
                *(if top { &mut above } else { &mut below }) += lines_height;
            }
        }
        let mut footer_height = 0;
        if self.footer > 0 {
            if self.footer_border == Border::Inline {
                add_inline(Role::Footer, !reverse, self.layout != Layout::ReverseList, self.footer, left);
            } else {
                footer_height = (self.footer_border.lines() + self.footer).clamp(0, left.max(0));
                left -= footer_height;
                *(if reverse { &mut below } else { &mut above }) += footer_height;
            }
        }

        // The preview, and the box that is left for everything else.
        let mut stick_right = b.has_right()
            && ![self.list_border, self.input_border].iter().any(|b| b.has_right())
            && !(self.visible_header() > 0 && self.header_border.has_right());
        let mut main = area;
        let mut next_size = 0;
        let has_list_border = self.list_border.visible();
        let mut preview_box = None;
        let mut left_gap = 0;
        if let Some(w) = preview {
            let size = self.preview_size(w, area.w, area.h);
            let border = w.border(self.layout);
            match w.position {
                Position::Left | Position::Right => {
                    let right = w.position == Position::Right;
                    if right {
                        stick_right = b.has_right() && !border.has_right();
                        main.w += stick_right as i32;
                        preview_box = Some(Rect::new(main.x + main.w - size, area.y, size, area.h));
                    } else {
                        preview_box = Some(Rect::new(area.x, area.y, size, area.h));
                        main.x += size;
                        // Without a border the list needs a gap, and can put
                        // its scrollbar next to the outer border.
                        left_gap = !has_list_border as i32;
                        main.w += (b.has_right() && !has_list_border) as i32;
                    }
                    main.w -= size;
                }
                _ => {
                    stick_right &= !border.has_right();
                    main.w += stick_right as i32;
                    let min = self.min_preview(w).1;
                    let size = size.max(min).min(left.max(min));
                    main.h -= size;
                    let above_list = w.position == Position::Up || w.position == Position::Next && reverse;
                    main.y += if above_list { size } else { 0 };
                    if w.position == Position::Next {
                        next_size = size;
                    }
                    let y = if above_list { area.y } else { area.y + area.h - size };
                    preview_box = Some(Rect::new(area.x, y, main.w, size));
                }
            }
        } else {
            main.w += stick_right as i32;
        }

        let outer = Rect::new(main.x, main.y + above, main.w, main.h - above - below);
        let lb = self.list_border;
        let mut list = Rect::new(
            outer.x + 2 * lb.has_left() as i32 + left_gap,
            outer.y + lb.has_top() as i32,
            outer.w - 2 * lb.has_left() as i32 - lb.has_right() as i32 - left_gap,
            outer.h - lb.lines(),
        );

        // Inline sections shrink the list from both sides.
        for top in [true, false] {
            let mut row = if top { list.y } else { list.y + list.h - 1 };
            for (i, &(role, _, rows)) in inline.iter().filter(|s| s.1 == top).enumerate() {
                let y = if top { row } else { row - rows + 1 };
                let separator = if top { row + rows } else { y - 1 };
                let rect = Rect::new(list.x, y, list.w, rows);
                out.inline.push(Inline { role, rect, separator, top, outermost: i == 0 });
                if rows > 0 {
                    row += if top { rows + 1 } else { -rows - 1 };
                }
            }
            if top {
                list.h -= row - list.y;
                list.y = row;
            } else {
                list.h = row - list.y + 1;
            }
        }
        list.h = list.h.max(0);
        out.list = Section { outer: if has_list_border { outer } else { list }, inner: list, border: lb };

        // The other sections line up with the list's box.
        let w = out.list.outer;
        let (top, bottom) = if has_list_border {
            (w.y, w.y + w.h)
        } else {
            (outer.y, outer.y + outer.h)
        };
        let section = |y: i32, h: i32, border: Border, shift: i32| {
            let outer = Rect::new(w.x, y, w.w, h);
            let mut inner = outer.inside(border);
            inner.x += shift;
            inner.w = (inner.w - shift + border.has_right() as i32).min(list.w + self.indent(0, border)).max(0);
            Section { outer, inner, border }
        };
        let lines_separate = header_lines.is_some_and(|b| b != Border::Inline);
        let header_separate = has_header && self.header_border != Border::Inline;
        let first = self.header_first && (header_separate || lines_separate);
        let both = if has_header && header_lines.is_some() { lines_height } else { 0 };

        let input_y = match self.layout {
            Layout::Default if first => bottom + next_size + both,
            Layout::Default => bottom + header_height + lines_height + next_size,
            Layout::Reverse if first => top - input_height - next_size - both,
            Layout::Reverse => top - above - next_size,
            Layout::ReverseList if first => bottom + next_size,
            Layout::ReverseList => bottom + header_height + next_size,
        };
        if has_input {
            let shift = if !self.input_border.has_left() && lb.has_left() { 2 } else { 0 };
            out.input = Some(section(input_y, input_height, self.input_border, shift));
        }
        if header_separate {
            let y = match self.layout {
                Layout::Reverse if has_input && self.header_first => top - above - next_size,
                Layout::Reverse => top - header_height - lines_height,
                Layout::ReverseList if has_input && self.header_first => bottom + input_height + next_size,
                Layout::ReverseList => bottom,
                Layout::Default if has_input && self.header_first => bottom + input_height + lines_height + next_size,
                Layout::Default => bottom + lines_height,
            };
            out.header = Some(section(y, header_height, self.header_border, 0));
        }
        if let Some(border) = header_lines.filter(|_| lines_separate) {
            let first = self.header_first && self.header == 0;
            let y = match self.layout {
                Layout::Default if first => bottom + input_height + next_size,
                Layout::Default => bottom,
                Layout::Reverse if first => top - lines_height - input_height,
                _ => top - lines_height,
            };
            out.header_lines = Some(section(y, lines_height, border, 0));
        }
        if self.footer > 0 && self.footer_border != Border::Inline {
            let y = match self.layout {
                Layout::Reverse => bottom,
                Layout::ReverseList => top - footer_height - lines_height,
                Layout::Default => top - footer_height,
            };
            out.footer = Some(section(y, footer_height, self.footer_border, 0));
        }

        if let (Some(w), Some(mut outer)) = (preview, preview_box) {
            if w.position == Position::Next {
                outer.y = if reverse { input_y + input_height } else { input_y - outer.h };
            }
            let border = w.border(self.layout);
            let mut inner = outer.inside(border);
            // The scrollbar needs a column where there is no border.
            inner.w = (inner.w - (self.scrollbar && !border.has_right()) as i32).max(0);
            out.preview = Some(Section { outer, inner, border });
        }
        out
    }

    /// Columns to skip so that `base` columns of a section with this border
    /// line up with the list.
    pub fn indent(&self, base: i32, border: Border) -> i32 {
        let left = self.list_border.has_left();
        let mut n = base + if left { 2 } else { 0 };
        if border.has_left() || border == Border::Inline && left {
            n = (n - 2).max(0);
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::PreviewCommand;
    use crate::options::tests::opts;

    /// Draws the areas as letters, one per section, `#` for borders.
    fn draw(width: i32, height: i32, args: &[&str]) -> Vec<String> {
        let o = opts(args);
        let [border, list_border, input_border, header_border, header_lines_border, footer_border] =
            resolve_borders(&o, true);
        let spec = Spec {
            width,
            height,
            margin: &o.margin,
            padding: &o.padding,
            layout: o.layout,
            border,
            list_border,
            input_border,
            header_border,
            header_lines_border,
            footer_border,
            no_input: o.no_input,
            info: o.info,
            separator: o.separator.as_deref() != Some(""),
            separator_default: o.separator.is_none(),
            header_visible: true,
            header: o.header.len() as i32,
            header_lines: o.header_lines as i32,
            header_first: o.header_first,
            footer: o.footer.len() as i32,
            scrollbar: true,
            preview: &o.preview_window,
            preview_active: o.preview != PreviewCommand::None,
            previewer: o.may_preview(),
            preview_forced: false,
        };
        let a = spec.areas();
        let mut rows = vec![vec!['.'; width as usize]; height as usize];
        let mut fill = |r: Rect, c: char| {
            for y in r.y..r.y + r.h {
                for x in r.x..r.x + r.w {
                    rows[y as usize][x as usize] = c;
                }
            }
        };
        let sections = [
            (a.border, 'b'),
            (Some(a.list), 'L'),
            (a.input, 'I'),
            (a.header, 'H'),
            (a.header_lines, 'N'),
            (a.footer, 'F'),
            (a.preview, 'P'),
        ];
        for (s, c) in sections {
            if let Some(s) = s {
                fill(s.outer, '#');
                fill(s.inner, if c == 'b' { '.' } else { c });
            }
        }
        for s in &a.inline {
            fill(Rect::new(s.rect.x, s.separator, s.rect.w, (s.rect.h > 0) as i32), '-');
            fill(s.rect, 'i');
        }
        rows.into_iter().map(|r| r.into_iter().collect()).collect()
    }

    fn check(width: i32, height: i32, args: &[&str], want: &str) {
        let got = draw(width, height, args).join("\n");
        let want: Vec<&str> = want.split_whitespace().collect();
        assert_eq!(got, want.join("\n"), "{args:?}\n{got}");
    }

    #[test]
    fn plain() {
        check(6, 4, &[], "LLLLLL LLLLLL LLLLLL LLLLLL");
        check(8, 5, &["--margin=1,2"], "........ ..LLLL.. ..LLLL.. ..LLLL.. ........");
        // Too small for the margin.
        check(8, 3, &["--margin=1,2"], "..LLLL.. ..LLLL.. ..LLLL..");
        check(8, 5, &["--border"], "######## ##LLLLL# ##LLLLL# ##LLLLL# ########");
    }

    #[test]
    fn preview_positions() {
        check(12, 3, &["--preview=x"], "LLLLLL###### LLLLLL##PP## LLLLLL######");
        let p = |w: &str| draw(12, 8, &["--preview=x", &format!("--preview-window={w}")]).join("\n");
        assert_eq!(p("left,border-none"), ["PPPPP#.LLLLL"; 8].join("\n"));
        assert!(p("up,3,border-none").starts_with("PPPPPPPPPPP#"));
        assert!(p("hidden").chars().all(|c| c == 'L' || c == '\n'));
        assert!(p("right,<100(up,2,border-none)").starts_with("PPPPPPPPPPP#"));
    }
}
