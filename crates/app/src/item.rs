//! One item on the screen: its rows, the styles of its characters, and which
//! part of a long line is visible. Ported from fzf's terminal.go, result.go
//! and chars.go.
use crate::canvas::Win;
use crate::text::{clusters, expand_tabs, width};
use crate::theme::{Pair, Palette, merge_attr};
use fzr_core::Span;
use std::collections::VecDeque;
use std::ops::Range;

/// How far text gets within `limit` columns: its width, and the offset of the
/// first cluster that does not fit. `prefix` is the column it starts at.
pub fn measure(s: &str, prefix: usize, tabstop: usize, limit: usize) -> (usize, Option<usize>) {
    let mut total = 0;
    for c in clusters(s) {
        total += if c.text == "\t" { tabstop - (prefix + total) % tabstop } else { c.width };
        if total > limit {
            return (total, Some(c.start));
        }
    }
    (total, None)
}

/// The start of `s` that fits, and whether that is less than all of it.
pub fn trim_right(s: &str, tabstop: usize, limit: usize) -> (&str, bool) {
    match measure(s, 0, tabstop, limit).1 {
        Some(end) => (&s[..end], true),
        None => (s, false),
    }
}

/// Offset from which the rest of `s` fits into `limit` columns.
pub fn trim_left(s: &str, tabstop: usize, limit: i32) -> usize {
    let mut from = 0;
    let mut total = 0;
    let mut kept: VecDeque<(usize, i32)> = VecDeque::new();
    let mut drop_excess = |kept: &mut VecDeque<(usize, i32)>, total: &mut i32| {
        while *total > limit
            && let Some((len, w)) = kept.pop_front()
        {
            *total -= w;
            from += len;
        }
    };
    // Removing text in front of a tab makes the tab wider, so the widths up to
    // it are settled together.
    let mut group: Vec<(usize, i32)> = Vec::new();
    let (mut column, mut group_width) = (0, 0);
    for c in clusters(s) {
        let tab = c.text == "\t";
        let w = if tab { tabstop - column % tabstop } else { c.width };
        column += w;
        total += w as i32;
        group_width += w;
        group.push((c.text.len(), w as i32));
        if tab || group_width >= tabstop {
            if tab {
                group.iter_mut().for_each(|g| g.1 = 0);
                group.last_mut().unwrap().1 = tabstop as i32;
            }
            group_width = 0;
            kept.extend(group.drain(..));
            drop_excess(&mut kept, &mut total);
        }
    }
    kept.extend(group);
    drop_excess(&mut kept, &mut total);
    from
}

/// How the text of an item is laid out.
#[derive(Clone, Debug)]
pub struct Flow {
    pub tabstop: usize,
    pub multi_line: bool,
    pub wrap: bool,
    pub wrap_word: bool,
    pub wrap_sign: String,
    pub hscroll: bool,
    pub hscroll_off: i32,
    pub keep_right: bool,
    pub freeze: [i32; 2],
    pub ellipsis: String,
}

/// Byte ranges of the rows that `text` takes. A row keeps its line break. The
/// second value tells whether there are more than `at_most`.
pub fn rows(text: &str, flow: &Flow, columns: usize, at_most: usize) -> (Vec<Range<usize>>, bool) {
    let mut lines = Vec::new();
    let mut overflow = false;
    if !flow.multi_line {
        lines.push(0..text.len());
    } else {
        let mut from = 0;
        for end in memchr::memchr_iter(b'\n', text.as_bytes()) {
            lines.push(from..end + 1);
            from = end + 1;
            if lines.len() >= at_most {
                overflow = true;
                break;
            }
        }
        if !overflow {
            lines.push(from..text.len());
        }
    }
    if !flow.wrap {
        return (lines, overflow);
    }
    let sign = width(&flow.wrap_sign);
    let mut out: Vec<Range<usize>> = Vec::new();
    for line in lines {
        let Range { mut start, mut end } = line;
        let newline = text[start..end].ends_with('\n');
        end -= newline as usize;
        let mut limit = columns;
        while let Some(mut cut) = measure(&text[start..end], 0, flow.tabstop, limit).1 {
            if cut == 0 {
                cut = text[start..].chars().next().map_or(1, char::len_utf8);
            }
            if flow.wrap_word
                && let Some(blank) = text[start..start + cut].rfind([' ', '\t'])
            {
                cut = blank + 1;
            }
            if out.len() >= at_most {
                return (out, true);
            }
            out.push(start..start + cut);
            start += cut;
            limit = columns.saturating_sub(sign);
        }
        if out.len() >= at_most {
            return (out, true);
        }
        out.push(start..end + newline as usize);
    }
    (out, overflow)
}

/// Number of rows, stopping at `at_most`.
pub fn count_rows(text: &str, flow: &Flow, columns: usize, at_most: usize) -> (usize, bool) {
    if !flow.wrap && !flow.multi_line {
        return (1, false);
    }
    if !flow.wrap {
        let n = 1 + memchr::memchr_iter(b'\n', text.as_bytes()).take(at_most).count();
        return (n.min(at_most), n > at_most);
    }
    let (rows, overflow) = rows(text, flow, columns, at_most);
    (rows.len(), overflow)
}

/// Part of the text with a style of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub range: Range<usize>,
    pub pair: Pair,
    pub matched: bool,
}

/// What decides the styles of an item's characters.
pub struct Paint<'a> {
    pub palette: &'a Palette,
    pub base: Pair,
    pub matched: Pair,
    /// Attributes that the fields of `--nth` get on top.
    pub nth_overlay: u16,
    /// Not a match, shown in raw mode.
    pub hidden: bool,
}

impl Paint<'_> {
    fn over(&self, style: fzr_core::Style, base: Pair) -> Pair {
        let input = Pair::of(style);
        if !self.palette.colored {
            return Pair { fg: base.fg, bg: base.bg, attr: input.attr }.with_attr(base.attr);
        }
        if base.strips_input_colors() {
            return base;
        }
        let or = |c, default| if c == Some(fzr_core::Color::Default) { default } else { c };
        Pair { fg: or(input.fg, self.base.fg), bg: or(input.bg, self.base.bg), attr: input.attr }.with_attr(base.attr)
    }

    /// Combines the input's colours, the matches and the fields of `--nth`.
    /// Characters outside of every run have the base style.
    pub fn runs(&self, colors: &[Span], matches: &[(u32, u32)], nth: &[(u32, u32)]) -> Vec<Run> {
        let mut out: Vec<Run> = Vec::new();
        if colors.is_empty() && nth.is_empty() {
            out.extend(matches.iter().map(|&(a, b)| Run {
                range: a as usize..b as usize,
                pair: self.matched,
                matched: true,
            }));
            return out;
        }
        let mut edges: Vec<u32> = Vec::with_capacity(2 * (colors.len() + matches.len() + nth.len()));
        colors.iter().for_each(|s| edges.extend([s.start, s.end]));
        matches.iter().chain(nth).for_each(|&(a, b)| edges.extend([a, b]));
        edges.sort_unstable();
        edges.dedup();

        let p = self.palette;
        let nth_attr = merge_attr(merge_attr(p.normal.attr, p.nth), self.nth_overlay);
        let nth_base = self.base.with_new_attr(nth_attr);
        let nomatch = |pair: Pair| if self.hidden { pair.with_fg(p.nomatch) } else { pair };
        let (mut c, mut m) = (0, 0);
        for edge in edges.windows(2) {
            let (from, to) = (edge[0], edge[1]);
            while colors.get(c).is_some_and(|s| s.end <= from) {
                c += 1;
            }
            while matches.get(m).is_some_and(|s| s.1 <= from) {
                m += 1;
            }
            let color = colors.get(c).filter(|s| s.start <= from).map(|s| s.style);
            let matched = matches.get(m).is_some_and(|s| s.0 <= from);
            // Fields can be given in any order and overlap.
            let in_nth = nth.iter().any(|s| s.0 <= from && from < s.1);
            let pair = if matched {
                let over = if in_nth { nth_base } else { self.base }.merge(self.matched);
                match color.map(|s| self.over(s, self.matched)) {
                    // The input's own background stays visible when matches
                    // do not have a colour.
                    Some(input) if over.fg == Some(fzr_core::Color::Default) && input.has_bg() => {
                        let attr = merge_attr(p.nth & !crate::theme::REGULAR, self.nth_overlay);
                        if in_nth { input.with_attr(attr) } else { input }
                    }
                    Some(input) => input.merge_non_default(over),
                    None => over,
                }
            } else if let Some(style) = color {
                self.over(style, nomatch(if in_nth { nth_base } else { self.base }))
            } else if in_nth {
                nomatch(nth_base)
            } else {
                continue;
            };
            match out.last_mut() {
                Some(r) if r.range.end == from as usize && r.pair == pair && r.matched == matched => {
                    r.range.end = to as usize
                }
                _ => out.push(Run { range: from as usize..to as usize, pair, matched }),
            }
        }
        out
    }
}

/// A piece of a row as it is drawn.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Text(Range<usize>),
    /// Stands for the text that starts at this offset and is cut off.
    Ellipsis { text: String, at: usize },
}

/// Chooses what is visible of `line` in `limit` columns. `split` holds the
/// offsets where the frozen parts of `--freeze-left` and `--freeze-right`
/// end and begin. Returns the pieces from left to right, and their width.
pub fn fit_row(
    text: &str,
    line: Range<usize>,
    runs: &[Run],
    split: [Option<usize>; 2],
    flow: &Flow,
    limit: usize,
    has_query_positions: bool,
) -> (Vec<Piece>, usize) {
    let left = split[0].filter(|s| line.start < *s && *s < line.end);
    let right = split[1].filter(|s| line.start <= *s && *s < line.end);
    let middle_start = left.unwrap_or(line.start);
    let middle_end = right.unwrap_or(line.end).max(middle_start);
    let matched_until = runs
        .iter()
        .filter(|r| r.matched && r.range.start >= line.start && r.range.start < line.end)
        .map(|r| r.range.end.min(line.end))
        .max()
        .unwrap_or(0);

    let mut parts: [Vec<Piece>; 3] = Default::default();
    let mut limit = limit;
    let mut total = 0;
    let mut left_width = 0;
    let order = [(0, line.start..middle_start), (2, middle_end..line.end), (1, middle_start..middle_end)];
    for (slot, range) in order {
        if range.is_empty() || limit == 0 {
            continue;
        }
        let part = &text[range.clone()];
        let (ellipsis, ellipsis_width) = {
            let (n, w) = crate::text::fit(&flow.ellipsis, limit);
            (&flow.ellipsis[..n], w)
        };
        // A frozen part leaves room for the middle one to show it is cut.
        let own_limit = if slot == 1 { limit } else { limit - ellipsis_width };
        let prefix = if slot == 1 { left_width } else { 0 };
        let (mut w, overflow) = measure(part, prefix, flow.tabstop, own_limit);
        let mark = |at: usize| Piece::Ellipsis { text: ellipsis.to_owned(), at };
        let out = &mut parts[slot];
        if !flow.wrap && overflow.is_some() {
            let room = limit - ellipsis_width;
            let clamp = |at: usize| at.clamp(range.start, range.end);
            // Keep some characters after the last match visible.
            let extra = (limit as i32 / 2 - ellipsis_width as i32).min(flow.hscroll_off);
            let wanted = shift_chars(text, clamp(matched_until), extra).clamp(range.start, range.end);
            let head_fits = measure(&text[range.start..wanted], 0, flow.tabstop, room).1.is_none();
            if flow.hscroll && (slot == 2 || slot == 1 && flow.keep_right && !has_query_positions) {
                let from = range.start + trim_left(part, flow.tabstop, room as i32);
                out.extend([mark(back_chars(text, from, ellipsis)), Piece::Text(from..range.end)]);
            } else if !flow.hscroll || slot == 0 || head_fits {
                let end = range.start + trim_right(part, flow.tabstop, room).0.len();
                out.extend([Piece::Text(range.start..end), mark(end)]);
            } else {
                let tail = measure(&text[wanted..range.end], 0, flow.tabstop, ellipsis_width).1.is_some();
                let end = if tail { wanted } else { range.end };
                let taken = if tail { ellipsis_width } else { 0 };
                let from = range.start + trim_left(&text[range.start..end], flow.tabstop, room as i32 - taken as i32);
                out.extend([mark(back_chars(text, from, ellipsis)), Piece::Text(from..end)]);
                if tail {
                    out.push(mark(end));
                }
            }
            w = 0;
            for piece in out.iter() {
                w += match piece {
                    Piece::Text(r) => measure(&text[r.clone()], w, flow.tabstop, usize::MAX).0,
                    Piece::Ellipsis { text, .. } => width(text),
                };
            }
            w = w.min(limit);
        } else {
            out.push(Piece::Text(range));
        }
        total += w;
        if slot == 0 {
            left_width = w;
        }
        limit -= w.min(limit);
    }
    let [a, b, c] = parts;
    (a.into_iter().chain(b).chain(c).collect(), total)
}

/// The offset `n` characters after `at`, or before it if negative.
fn shift_chars(text: &str, at: usize, n: i32) -> usize {
    if n >= 0 {
        text[at..].char_indices().nth(n as usize).map_or(text.len(), |(i, _)| at + i)
    } else {
        text[..at].char_indices().rev().nth(-n as usize - 1).map_or(0, |(i, _)| i)
    }
}

fn back_chars(text: &str, at: usize, ellipsis: &str) -> usize {
    shift_chars(text, at, -(ellipsis.chars().count() as i32))
}

/// Draws `range` of `text` from column `x` and returns the column after it.
/// `prefix` is the column that tab stops count from.
#[allow(clippy::too_many_arguments)]
pub fn draw_text(
    win: &mut Win,
    x: i32,
    y: i32,
    max_x: i32,
    prefix: usize,
    text: &str,
    range: Range<usize>,
    runs: &[Run],
    base: Pair,
    tabstop: usize,
) -> i32 {
    let mut at = range.start;
    let mut x = x;
    let origin = x - prefix as i32;
    let mut put = |x: i32, part: &str, pair: Pair| {
        win.put_until(x, y, max_x, &expand_tabs(part, (x - origin) as usize, tabstop), pair.style())
    };
    let first = runs.partition_point(|r| r.range.end <= range.start);
    for run in &runs[first..] {
        if run.range.start >= range.end || x >= max_x {
            break;
        }
        let (from, to) = (run.range.start.max(at), run.range.end.min(range.end));
        if from > at {
            x = put(x, &text[at..from], base);
        }
        if to > from {
            x = put(x, &text[from..to], run.pair);
        }
        at = at.max(to);
    }
    if at < range.end && x < max_x {
        x = put(x, &text[at..range.end], base);
    }
    x
}

/// Draws the pieces of a row and returns the column after them.
#[allow(clippy::too_many_arguments)]
pub fn draw_pieces(
    win: &mut Win,
    x: i32,
    y: i32,
    max_x: i32,
    text: &str,
    pieces: &[Piece],
    runs: &[Run],
    base: Pair,
    tabstop: usize,
) -> i32 {
    let start = x;
    let mut x = x;
    for piece in pieces {
        match piece {
            Piece::Text(r) => {
                let prefix = (x - start) as usize;
                x = draw_text(win, x, y, max_x, prefix, text, r.clone(), runs, base, tabstop);
            }
            Piece::Ellipsis { text: dots, at } => {
                // Every dot has the style of the character it stands for.
                let mut at = *at;
                for dot in clusters(dots) {
                    let run = runs.iter().find(|r| r.range.contains(&at));
                    x = win.put_until(x, y, max_x, dot.text, run.map_or(base, |r| r.pair).style());
                    at = shift_chars(text, at.min(text.len()), 1);
                }
            }
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::tests::Page;
    use crate::layout::Rect;
    use crate::theme::{Sections, Theme, palette};
    use fzr_core::{Attr, Color, Style};

    fn flow() -> Flow {
        Flow {
            tabstop: 8,
            multi_line: true,
            wrap: false,
            wrap_word: false,
            wrap_sign: "↳ ".into(),
            hscroll: true,
            hscroll_off: 10,
            keep_right: false,
            freeze: [0, 0],
            ellipsis: "··".into(),
        }
    }

    fn split<'a>(text: &'a str, flow: &Flow, columns: usize, at_most: usize) -> (Vec<&'a str>, bool) {
        let (r, o) = rows(text, flow, columns, at_most);
        (r.into_iter().map(|r| &text[r]).collect(), o)
    }

    #[test]
    fn rows_follow_line_breaks_and_width() {
        let mut f = flow();
        assert_eq!(split("a\nb\n", &f, 10, 9), (vec!["a\n", "b\n", ""], false));
        assert_eq!(split("a\nb\nc", &f, 10, 2), (vec!["a\n", "b\n"], true));
        f.wrap = true;
        assert_eq!(split("abcdefghi\nx", &f, 5, 9), (vec!["abcde", "fgh", "i\n", "x"], false));
        assert_eq!(split("abcdefghi\nx", &f, 5, 2), (vec!["abcde", "fgh"], true));
        assert_eq!(split("한글abc", &f, 3, 9), (vec!["한", "글", "a", "b", "c"], false));
        f.wrap_word = true;
        assert_eq!(split("ab cd ef", &f, 5, 9), (vec!["ab ", "cd ", "ef"], false));
        f.multi_line = false;
        assert_eq!(split("a\nb", &f, 10, 9), (vec!["a\nb"], false));
        for at_most in 1..6 {
            for text in ["", "a", "a\nb\nc\nd", "abcdefghijkl\nmnop"] {
                let f = Flow { wrap: at_most % 2 == 0, ..flow() };
                let (r, o) = rows(text, &f, 5, at_most);
                assert_eq!(count_rows(text, &f, 5, at_most), (r.len(), o), "{text:?} {at_most}");
            }
        }
    }

    fn show(text: &str, matches: &[(u32, u32)], split: [Option<usize>; 2], f: &Flow, limit: usize) -> (String, usize) {
        let runs: Vec<Run> = matches
            .iter()
            .map(|m| Run { range: m.0 as usize..m.1 as usize, pair: Pair::default(), matched: true })
            .collect();
        let (pieces, w) = fit_row(text, 0..text.len(), &runs, split, f, limit, !matches.is_empty());
        let mut s = String::new();
        for p in pieces {
            match p {
                Piece::Text(r) => s.push_str(&text[r]),
                Piece::Ellipsis { text, .. } => s.push_str(&text),
            }
        }
        (s, w)
    }

    #[test]
    fn long_lines_scroll_to_the_last_match() {
        let text = "abcdefghijklmnopqrstuvwxyz";
        let mut f = flow();
        assert_eq!(show(text, &[], [None; 2], &f, 30), (text.into(), 26));
        assert_eq!(show(text, &[], [None; 2], &f, 10), ("abcdefgh··".into(), 10));
        assert_eq!(show(text, &[(16, 17)], [None; 2], &f, 10), ("··opqrst··".into(), 10));
        assert_eq!(show(text, &[(25, 26)], [None; 2], &f, 10), ("··stuvwxyz".into(), 10));
        assert_eq!(show(text, &[(2, 3)], [None; 2], &f, 10), ("abcdefgh··".into(), 10));
        f.keep_right = true;
        assert_eq!(show(text, &[], [None; 2], &f, 10), ("··stuvwxyz".into(), 10));
        f.hscroll = false;
        assert_eq!(show(text, &[(20, 21)], [None; 2], &f, 10), ("abcdefgh··".into(), 10));
        assert_eq!(show(text, &[], [None; 2], &f, 1), ("·".into(), 1));
    }

    #[test]
    fn frozen_parts_stay() {
        let text = "0123456789abcdefghij";
        let f = flow();
        assert_eq!(show(text, &[(15, 16)], [Some(2), None], &f, 12), ("01··cdefghij".into(), 12));
        let (s, w) = show(text, &[(12, 13)], [Some(2), Some(18)], &f, 12);
        assert!(s.starts_with("01··") && s.ends_with("ij"), "{s}");
        assert_eq!(w, 12);
    }

    #[test]
    fn tabs_count_from_the_left_edge() {
        assert_eq!(measure("a\tb", 0, 4, 99), (5, None));
        assert_eq!(measure("\tb", 3, 4, 99), (2, None));
        assert_eq!(&"1234\t5678"[trim_left("1234\t5678", 8, 12)..], "1234\t5678");
        assert_eq!(&"1234\t5678"[trim_left("1234\t5678", 8, 11)..], "5678");
        assert_eq!(&"1234\t5678"[trim_left("1234\t5678", 8, 3)..], "678");
        assert_eq!(trim_left("", 8, 3), 0);
    }

    fn colors() -> Palette {
        let mut t = Theme::empty();
        crate::theme::parse(&mut t, "nth:bold").unwrap();
        palette(&t, &Theme::dark256(), true, false, Sections::default())
    }

    #[test]
    fn styles_combine() {
        let p = colors();
        let paint = Paint { palette: &p, base: p.normal, matched: p.matched, nth_overlay: 0, hidden: false };
        let red = Style { fg: Color::Indexed(1), ..Style::default() };
        let spans = [Span { start: 0, end: 4, style: red }];
        let runs = paint.runs(&spans, &[(2, 6)], &[(5, 8)]);
        let view: Vec<_> = runs.iter().map(|r| (r.range.clone(), r.pair.style(), r.matched)).collect();
        let green = Style { fg: Color::Indexed(108), ..Style::default() };
        let bold = |s: Style| Style { attr: Attr::BOLD, ..s };
        assert_eq!(
            view,
            [(0..2, red, false), (2..5, green, true), (5..6, bold(green), true), (6..8, bold(Style::default()), false)]
        );
        assert_eq!(paint.runs(&[], &[(1, 2)], &[]).len(), 1);
    }

    #[test]
    fn dots_have_the_style_of_what_they_hide() {
        let p = colors();
        let mut page = Page::new(10, 1);
        let mut win = Win { canvas: &mut page, rect: Rect { x: 0, y: 0, w: 10, h: 1 } };
        let text = "abcdefghijklmnopqrstuvwxyz";
        let runs = [Run { range: 10..16, pair: p.matched, matched: true }];
        let (pieces, _) = fit_row(text, 0..26, &runs, [None; 2], &flow(), 10, true);
        draw_pieces(&mut win, 0, 0, 10, text, &pieces, &runs, p.normal, 8);
        assert_eq!(page.rows(), ["··nopqrs··"]);
        assert_eq!(page.style(0, 0), p.matched.style());
        assert_eq!(page.style(6, 0), p.normal.style());
    }
}
