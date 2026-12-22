//! What the finder knows and shows: the list, the cursor, the selection and
//! everything options and actions can change. Knows nothing about terminals
//! or threads. Behaviour ported from fzf's terminal.go.
use crate::actions::Action;
use crate::border::Border;
use crate::item::{Flow, count_rows};
use crate::layout::{Areas, Spec, resolve_borders};
use crate::list::List;
use crate::options::{InfoStyle, Layout, Options, Position, PreviewCommand, PreviewWindow};
use crate::placeholder::{Command, Item};
use crate::preview::Preview;
use crate::search::Found;
use crate::source::Load;
use crate::text::{lossy, width};
use crate::theme::{self, Palette, Sections, Theme};
use fzr_matcher::Results;
use fzr_matcher::fields::{Range, join};
use fzr_tui::LineEditor;
use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long something has to take before the screen says that it does.
pub const PATIENCE: Duration = Duration::from_millis(200);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Track {
    #[default]
    Off,
    /// `--track`: the cursor stays on its item.
    All,
    /// Until the cursor moves.
    Current(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Jump {
    #[default]
    Off,
    On,
    /// The chosen item is accepted at once.
    Accept,
}

/// Selected items in the order they were selected.
#[derive(Clone, Debug, Default)]
pub struct Selection {
    order: Vec<u32>,
    bits: Vec<u64>,
}

impl Selection {
    pub fn len(&self) -> usize {
        self.order.len()
    }
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
    pub fn has(&self, index: u32) -> bool {
        self.bits.get(index as usize / 64).is_some_and(|w| w >> (index % 64) & 1 == 1)
    }
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.order.iter().copied()
    }
    pub fn add(&mut self, index: u32) {
        if !self.has(index) {
            let word = index as usize / 64;
            if self.bits.len() <= word {
                self.bits.resize(word + 1, 0);
            }
            self.bits[word] |= 1 << (index % 64);
            self.order.push(index);
        }
    }
    pub fn remove(&mut self, index: u32) {
        if self.has(index) {
            self.bits[index as usize / 64] &= !(1 << (index % 64));
            // The latest is the most likely one.
            let at = self.order.iter().rposition(|i| *i == index).expect("has a bit");
            self.order.remove(at);
        }
    }
    pub fn retain(&mut self, keep: impl Fn(u32) -> bool) {
        let bits = &mut self.bits;
        self.order.retain(|&i| {
            let kept = keep(i);
            if !kept {
                bits[i as usize / 64] &= !(1 << (i % 64));
            }
            kept
        });
    }
}

/// The header line or footer line last clicked, and the column; from 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clicked {
    pub line: usize,
    pub column: usize,
}

/// `wait`: actions held back until the search is done.
#[derive(Default)]
pub struct Waiting {
    pub since: Option<Instant>,
    pub pending: Vec<Rc<Action>>,
}

/// Following an item by the fields of `--id-nth` across a reload.
#[derive(Default)]
pub struct Following {
    pub key: Option<Vec<u8>>,
    /// The reload is a synchronous one.
    pub sync: bool,
    /// Actions are ignored until the item has turned up.
    pub blocked: bool,
    known: HashMap<u32, bool>,
    selections: Option<Vec<Vec<u8>>>,
}

pub struct State {
    pub o: Options,
    pub palette: Palette,
    /// Columns and rows to draw in.
    pub size: (i32, i32),
    pub fullscreen: bool,
    /// Outer, list, input, header, header lines, footer.
    pub borders: [Border; 6],
    pub areas: Areas,

    pub line: LineEditor,
    /// The part of the query in view, before and after the cursor.
    pub query_view: [String; 2],
    /// Set by `search(…)` until the query is edited.
    pub query_override: Option<String>,
    /// Edits do not start a search.
    pub paused: bool,

    pub found: Option<Found>,
    /// More items may come.
    pub reading: bool,
    reading_since: Instant,
    /// Reading is so quick, usually, that the spinner had better wait.
    pub calm: bool,
    pub count: usize,
    pub limited: bool,
    pub error: Option<String>,
    pub cursor: usize,
    pub offset: usize,
    pub selected: Selection,
    /// Changes with whatever a preview can depend on.
    pub version: u64,
    pub track: Track,
    pub following: Following,
    /// The cursor moves to this item with the next results.
    pub target: Option<u32>,
    /// Drop selected items that no longer match with the next results.
    pub filter_selection: bool,
    pub jump: Jump,
    pub waiting: Waiting,
    /// The results of something the user did are still to come, or not all
    /// input has been read.
    pub searching: bool,

    pub header_visible: bool,
    pub header_click: Clicked,
    pub footer_click: Clicked,
    /// The last action, as `$FZF_ACTION` calls it.
    pub action_name: String,
    pub last_key: String,
    pub last_active: Instant,
    /// The `--expect` key that ended the session.
    pub pressed: String,
    pub printed: Vec<String>,
    pub preview: Preview,
    pub info_output: Option<String>,
    /// Since when things on the screen can be animated.
    pub started: Instant,
}

/// What `apply` found out, for the events it causes.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Applied {
    /// The last item has been read.
    pub loaded: bool,
    /// Actions held back by `wait` can run now.
    pub released: bool,
}

impl State {
    pub fn new(o: Options, base: Theme, size: (i32, i32)) -> State {
        let fullscreen = o.height.size.value <= 0.0;
        let borders = resolve_borders(&o, fullscreen);
        let holds_inline = o.list_border.has_top() && o.list_border.has_bottom();
        let inline = |b: Border| holds_inline && b == Border::Inline;
        let sections = Sections {
            input: o.input_border.visible(),
            header: o.header_border.visible()
                || o.header_lines_border != Border::Undefined && o.header_lines_border.visible(),
            header_inline: inline(o.header_border) || inline(o.header_lines_border),
            footer_inline: inline(o.footer_border),
        };
        let palette = theme::palette(&o.theme, &base, o.bold, o.black, sections);
        let now = Instant::now();
        let mut s = State {
            palette,
            size,
            fullscreen,
            borders,
            areas: Areas::default(),
            line: LineEditor::new(&o.query, o.filepath_word),
            query_view: Default::default(),
            query_override: None,
            paused: o.disabled,
            found: None,
            reading: true,
            reading_since: now,
            calm: false,
            count: 0,
            limited: false,
            error: None,
            cursor: 0,
            offset: 0,
            selected: Selection::default(),
            version: 0,
            track: if o.track { Track::All } else { Track::Off },
            following: Following::default(),
            target: None,
            filter_selection: false,
            jump: Jump::Off,
            waiting: Waiting::default(),
            searching: true,
            header_visible: true,
            header_click: Clicked::default(),
            footer_click: Clicked::default(),
            action_name: "start".to_owned(),
            last_key: String::new(),
            last_active: now,
            pressed: String::new(),
            printed: Vec::new(),
            preview: Preview::new(&o),
            info_output: None,
            started: now,
            o,
        };
        s.relayout();
        s
    }

    // The list.

    pub fn matches(&self) -> Option<&Arc<Results>> {
        self.found.as_ref().map(|f| &f.matches)
    }
    // The list, which in raw mode is every item.

    pub fn len(&self) -> usize {
        self.found.as_ref().map_or(0, |f| if self.o.raw { f.all.len() } else { f.matches.len() })
    }
    pub fn matched(&self) -> usize {
        self.matches().map_or(0, |m| m.len())
    }
    /// Index of the item at a position of the list.
    pub fn at(&self, position: usize) -> Option<u32> {
        let found = self.found.as_ref()?;
        if self.o.raw { found.all.get(position) } else { found.matches.get(position) }
    }
    /// Position of an item in the list.
    pub fn rank_of(&self, index: u32) -> Option<usize> {
        let found = self.found.as_ref()?;
        if self.o.raw { found.all.rank_of(index) } else { found.matches.rank_of(index) }
    }
    pub fn current(&self) -> Option<u32> {
        self.at(self.cursor)
    }
    pub fn is_match(&self, index: u32) -> bool {
        self.matches().is_some_and(|m| m.contains(index))
    }
    /// The load the list is from and the item under the cursor.
    pub fn focus(&self) -> Option<(u64, u32)> {
        Some((self.found.as_ref()?.load, self.current()?))
    }
    pub fn output(&self, index: u32) -> Cow<'_, [u8]> {
        self.found.as_ref().expect("an index comes from results").items.output(index)
    }
    /// The fields of `--id-nth`, which tell items of different loads apart.
    pub fn key(&self, index: u32) -> Vec<u8> {
        let mut key = Vec::new();
        join(&self.output(index), &self.o.delimiter, &self.o.id_nth, &mut key);
        let len = self.o.delimiter.strip(&key).len();
        key.truncate(len);
        key
    }

    pub fn flow(&self) -> Flow {
        let o = &self.o;
        Flow {
            tabstop: o.tabstop,
            multi_line: o.multi_line,
            wrap: o.wrap,
            wrap_word: o.wrap_word,
            wrap_sign: self.wrap_sign().to_owned(),
            hscroll: o.hscroll,
            hscroll_off: o.hscroll_off,
            keep_right: o.keep_right,
            freeze: [o.freeze_left, o.freeze_right],
            ellipsis: o.ellipsis.clone().unwrap_or_else(|| if o.unicode { "··" } else { ".." }.into()),
        }
    }
    pub fn wrap_sign(&self) -> &str {
        self.o.wrap_sign.as_deref().unwrap_or(if self.o.unicode { "↳ " } else { "> " })
    }
    pub fn pointer(&self) -> &str {
        self.o.pointer.as_deref().unwrap_or("")
    }
    pub fn pointer_width(&self) -> i32 {
        width(self.pointer()) as i32
    }
    pub fn marker_width(&self) -> i32 {
        width(self.o.marker.as_deref().unwrap_or("")) as i32
    }
    /// The characters for the scrollbars of the list and the preview.
    pub fn scrollbars(&self) -> (&str, &str) {
        let Some(s) = self.o.scrollbar.as_deref() else {
            return if self.o.unicode { ("│", "│") } else { ("|", "|") };
        };
        let first = s.chars().next().map_or(0, char::len_utf8);
        let second = s[first..].chars().next().map_or(0, char::len_utf8);
        let list = &s[..first];
        (list, if second > 0 { &s[first..first + second] } else { list })
    }
    /// Columns kept free for the scrollbar.
    pub fn bar_width(&self) -> i32 {
        let on_right = self.areas.preview.is_some() && self.window().position == Position::Right;
        let none = self.scrollbars().0.is_empty()
            && !self.borders[1].has_right()
            && !self.borders[0].has_right()
            && !on_right;
        !none as i32
    }

    /// Items can take more than one row.
    pub fn tall(&self) -> bool {
        self.o.multi_line || self.o.wrap || self.o.gap > 0
    }
    /// Rows for items.
    pub fn rows(&self) -> usize {
        (self.areas.list.inner.h - self.header_rows_in_list() - self.input_rows_in_list()).max(0) as usize
    }
    pub fn input_rows_in_list(&self) -> i32 {
        if self.areas.input.is_some() { 0 } else { self.spec().input_rows() }
    }
    pub fn header_rows_in_list(&self) -> i32 {
        let spec = self.spec();
        let outside = self.areas.header.is_some()
            || self.areas.header_lines.is_some()
            || self.areas.inline.iter().any(|i| i.role != crate::layout::Role::Footer);
        if outside || !self.header_visible || spec.header_border == Border::Inline {
            return 0;
        }
        spec.header + spec.header_lines
    }

    /// Rows of the item at a position with its gap, counting up to a limit.
    fn height(&self, position: usize, at_most: usize, flow: &Flow) -> (usize, bool) {
        let gap = self.o.gap.max(0) as usize;
        let Some(index) = self.at(position).filter(|_| flow.wrap || flow.multi_line) else {
            return (1 + gap, 1 + gap > at_most);
        };
        let found = self.found.as_ref().expect("there are items");
        let columns = self.areas.list.inner.w - self.pointer_width() - self.marker_width() - self.bar_width();
        let text = lossy(found.items.text(index));
        let (rows, overflow) = count_rows(&text, flow, columns.max(1) as usize, at_most);
        (rows + gap, overflow || rows + gap > at_most)
    }

    fn with_list<R>(&self, f: impl FnOnce(&List) -> R) -> R {
        let flow = self.flow();
        let height = |i: usize, most: usize| self.height(i, most, &flow);
        f(&List {
            count: self.len(),
            rows: self.rows(),
            height: &height,
            tall: self.tall(),
            gap: self.o.gap.max(0) as usize,
            scroll_off: self.o.scroll_off.max(0) as usize,
        })
    }

    /// Keeps the cursor in the list and the list on the screen.
    pub fn constrain(&mut self) {
        let (mut cursor, mut offset) = (self.cursor, self.offset);
        self.with_list(|l| l.constrain(&mut cursor, &mut offset));
        (self.cursor, self.offset) = (cursor, offset);
    }

    /// Average rows of the items around the visible part.
    pub fn average_height(&self) -> usize {
        if !self.o.wrap && !self.o.multi_line {
            return 1;
        }
        let rows = self.rows();
        let first = self.offset.min(self.len().saturating_sub(rows + 1));
        let flow = self.flow();
        let last = (first + rows).min(self.len());
        let sum: usize = (first..last).map(|i| self.height(i, rows, &flow).0).sum();
        if last > first { sum / (last - first) } else { 1 }
    }
    /// Length and start of the list's scrollbar.
    pub fn scrollbar(&self) -> (usize, usize) {
        crate::list::scrollbar(self.average_height(), self.len(), self.rows(), self.offset)
    }

    /// Moves the cursor to a position, or as close as possible. Returns
    /// whether it got there.
    pub fn move_to(&mut self, position: i64) -> bool {
        let last = self.len() as i64 - 1;
        self.cursor = position.min(last).max(0) as usize;
        self.cursor as i64 == position
    }
    /// Moves the cursor up on the screen, or down if negative.
    pub fn move_by(&mut self, rows: i64, may_cycle: bool) -> bool {
        let step = if self.o.layout == Layout::Default { rows } else { -rows };
        let mut to = self.cursor as i64 + step;
        let last = self.len() as i64 - 1;
        if self.o.cycle && may_cycle {
            if to > last && self.cursor as i64 == last {
                to = 0;
            } else if to < 0 && self.cursor == 0 {
                to = last;
            }
        }
        self.move_to(to)
    }

    /// `page-up` and the like, `up` as seen on the screen.
    pub fn move_page(&mut self, up: bool, half: bool) {
        let rows = self.rows();
        let distance = if half { rows / 2 } else { rows.saturating_sub(1) }.max(1) as i64;
        let direction = if up == (self.o.layout == Layout::Default) { 1 } else { -1 };
        if !self.tall() {
            self.move_to(self.cursor as i64 + direction * distance);
            return;
        }
        // Tall items must not be skipped, so stop where the first or last
        // visible one reaches the opposite edge.
        let flow = self.flow();
        let count = self.len() as i64;
        let mut limit = self.offset as i64;
        let mut sum = 0;
        while (0..count).contains(&limit) {
            sum += self.height(limit as usize, rows, &flow).0;
            if sum >= rows {
                if direction < 0 && sum > rows {
                    limit += 1;
                }
                break;
            }
            limit += direction;
        }
        for i in 0..distance {
            let before = (self.cursor, self.offset);
            self.move_to(self.cursor as i64 + direction);
            self.constrain();
            if self.cursor == before.0 {
                break;
            }
            if i > 0 && (self.offset as i64 - limit) * direction > 0 {
                (self.cursor, self.offset) = before;
                break;
            }
        }
    }

    /// `offset-up` and `offset-down`: scrolls, moving the cursor only if it
    /// would leave the screen.
    pub fn scroll(&mut self, up: bool) {
        let step = if up == (self.o.layout == Layout::Default) { 1 } else { -1 };
        let wanted = self.offset as i64 + step;
        self.offset = wanted.max(0) as usize;
        self.constrain();
        if self.offset as i64 != wanted {
            self.offset = wanted.max(0) as usize;
            self.move_by(if up { 1 } else { -1 }, false);
        }
    }

    pub fn scroll_to_middle(&mut self) {
        let usual = std::mem::replace(&mut self.o.scroll_off, self.areas.list.inner.h);
        self.constrain();
        self.o.scroll_off = usual;
    }

    /// `up-match` and `down-match`: in raw mode, skips what does not match.
    pub fn move_to_match(&mut self, up: bool) {
        let step = if up { 1 } else { -1 };
        if !self.o.raw {
            self.move_by(step, true);
        } else if self.matched() > 0 {
            let before = self.cursor;
            let on_match = |s: &State| s.current().is_some_and(|i| s.is_match(i));
            for _ in 0..self.len() {
                if !self.move_by(step, true) || on_match(self) {
                    break;
                }
            }
            if !on_match(self) {
                self.cursor = before;
            }
        }
    }

    /// Moves to the next or previous selected item, around the end if needed.
    pub fn move_to_selected(&mut self, next: bool) {
        let count = self.len();
        if self.selected.is_empty() || count == 0 {
            return;
        }
        let back = next == (self.o.layout == Layout::Default);
        let step = |i: usize| if back { (self.cursor + count - i) % count } else { (self.cursor + i) % count };
        if let Some(to) = (1..count).map(step).find(|&p| self.at(p).is_some_and(|i| self.selected.has(i))) {
            self.cursor = to;
        }
    }

    pub fn set_raw(&mut self, raw: bool) {
        if raw == self.o.raw {
            return;
        }
        let row = self.cursor as i64 - self.offset as i64;
        let mut keep = self.current();
        if !raw && !keep.is_some_and(|i| self.is_match(i)) && self.matched() > 1 {
            // The closest match takes over.
            let near = (1..self.len()).flat_map(|d| [self.cursor.checked_add(d), self.cursor.checked_sub(d)]);
            keep = near.flatten().filter_map(|p| self.at(p)).find(|&i| self.is_match(i)).or(keep);
        }
        self.o.raw = raw;
        if !raw && self.o.multi > 0 && !self.selected.is_empty() {
            self.drop_unmatched();
        }
        if let Some(index) = keep {
            self.cursor = self.rank_of(index).unwrap_or(0);
            self.offset = (self.cursor as i64 - row).max(0) as usize;
        }
    }

    // The selection.

    fn drop_unmatched(&mut self) {
        if let Some(found) = &self.found {
            self.selected.retain(|i| found.matches.contains(i));
        }
    }

    pub fn select(&mut self, index: u32) -> bool {
        if self.selected.len() >= self.o.multi {
            return false;
        }
        if !self.selected.has(index) {
            self.selected.add(index);
            self.version += 1;
        }
        true
    }
    pub fn deselect(&mut self, index: u32) {
        self.selected.remove(index);
        self.version += 1;
    }
    /// Returns whether the item under the cursor has changed its state.
    pub fn toggle(&mut self) -> bool {
        match self.current() {
            Some(i) if self.selected.has(i) => {
                self.deselect(i);
                true
            }
            Some(i) => self.select(i),
            None => false,
        }
    }
    pub fn clear_selection(&mut self) {
        self.selected = Selection::default();
        self.version += 1;
    }
    /// Changes the state of the matches: all on, all off, or each one's.
    pub fn select_matches(&mut self, on: Option<bool>) {
        let Some(matches) = self.matches().cloned().filter(|_| self.o.multi > 0) else { return };
        let before = self.selected.clone();
        if on != Some(true) {
            self.selected.retain(|i| !matches.contains(i));
        }
        if on != Some(false) {
            let limit = self.o.multi;
            matches.write_sorted(&mut |i| {
                if self.selected.len() < limit && (on == Some(true) || !before.has(i)) {
                    self.selected.add(i);
                }
            });
        }
        self.version += 1;
    }

    // New results.

    /// Takes over the outcome of a search. Returns the old one, which takes a
    /// while to free, and what has happened.
    pub fn apply(&mut self, found: Found, wanted: u64, load: &Load) -> (Option<Found>, Applied) {
        let mut out = Applied::default();
        let is_final = found.complete && found.request == wanted;
        if found.load == load.id {
            out.loaded = self.reading && found.complete;
            self.reading = !found.complete;
            self.error = found.error.clone();
            self.limited = found.limited;
        }
        self.count = found.count;
        if is_final {
            self.searching = false;
            out.released = self.waiting.since.take().is_some();
        }
        let same_load = self.found.as_ref().is_some_and(|f| f.load == found.load);
        let old = self.found.as_ref().filter(|_| same_load);
        let withdrawn = old.is_some_and(|f| f.withdrawn != found.withdrawn);
        let same_request = old.is_some_and(|f| f.request == found.request);
        // The item to keep the cursor on.
        let mut keep = None;
        if same_load && self.track != Track::Off {
            keep = self.current().or_else(|| found.matches.get(0));
        } else if withdrawn && same_request {
            // Items that go away by themselves do not move others to the cursor.
            keep = self.current();
        }
        keep = self.target.take().or(keep);

        if !same_load && self.found.is_some() {
            if self.following.sync && !self.o.id_nth.is_empty() && self.o.multi > 0 && !self.selected.is_empty() {
                self.following.selections = Some(self.selected.iter().map(|i| self.key(i)).collect());
            }
            self.selected = Selection::default();
            self.version += 1;
        } else if !self.selected.is_empty() && self.o.tail > 0 {
            let first = found.items.shown.chunks.first().map_or(0, |c| c.base());
            let first = first.max(found.items.shown.total.saturating_sub(self.o.tail));
            self.selected.retain(|i| i >= first);
        }
        if withdrawn && !self.selected.is_empty() {
            let count = self.selected.len();
            self.selected.retain(|i| {
                let (chunk, n) = found.items.shown.locate(i);
                !chunk.is_dead(n)
            });
            self.version += (self.selected.len() < count) as u64;
        }
        let current_load = found.load == load.id;
        let old = self.found.replace(found);
        if std::mem::take(&mut self.filter_selection) {
            self.drop_unmatched();
        }

        if self.following.key.is_some() && current_load && (!self.following.sync || !self.reading) {
            self.find_followed();
        } else if let Some(index) = keep {
            let row = self.cursor as i64 - self.offset as i64;
            if let Some(rank) = self.rank_of(index) {
                self.cursor = rank;
                self.offset = (rank as i64 - row).max(0) as usize;
            } else if matches!(self.track, Track::Current(_)) {
                self.track = Track::Off;
                self.cursor = row.max(0) as usize;
                self.offset = 0;
            } else if self.cursor > self.len() {
                // Keep the row on the screen when the list shrinks.
                self.cursor = (self.len() - self.len().min(self.rows())) + row.max(0) as usize;
            }
        }
        if !self.reading
            && let Some(keys) = self.following.selections.take()
        {
            let order: HashMap<&[u8], usize> = keys.iter().enumerate().map(|(n, k)| (&k[..], n)).collect();
            let mut found: Vec<(usize, u32)> = Vec::new();
            for i in (0..self.len()).filter_map(|p| self.at(p)) {
                if let Some(&n) = order.get(&self.key(i)[..]) {
                    found.push((n, i));
                }
                if found.len() == keys.len() {
                    break;
                }
            }
            found.sort_unstable();
            found.into_iter().for_each(|(_, i)| self.selected.add(i));
        }
        (old, out)
    }

    fn find_followed(&mut self) {
        let key = self.following.key.clone().unwrap_or_default();
        let mut known = std::mem::take(&mut self.following.known);
        let position = (0..self.len()).find(|&p| {
            self.at(p).is_some_and(|i| *known.entry(i).or_insert_with(|| self.key(i) == key))
        });
        self.following.known = known;
        if let Some(position) = position {
            self.cursor = position;
            if let Track::Current(_) = self.track {
                self.track = self.track_current();
            }
        }
        if position.is_some() || !self.reading {
            self.unblock();
        }
    }

    /// Starts to follow the item under the cursor, if it is tracked and
    /// `--id-nth` says how to recognise it.
    pub fn follow_across_reload(&mut self, sync: bool) {
        if self.o.id_nth.is_empty() {
            return;
        }
        self.following.sync = sync;
        if self.track != Track::Off
            && let Some(index) = self.current()
        {
            self.following.key = Some(self.key(index));
            self.following.known.clear();
            self.following.blocked = true;
        }
    }
    /// Tracks the current item. Without one, every item that comes to be under
    /// the cursor, as in fzf.
    pub fn track_current(&self) -> Track {
        self.current().map_or(Track::All, Track::Current)
    }

    pub fn unblock(&mut self) {
        if self.following.blocked {
            self.following.blocked = false;
            self.following.key = None;
            self.following.known.clear();
        }
    }

    pub fn begin_reading(&mut self) {
        self.reading = true;
        self.reading_since = Instant::now();
        self.error = None;
    }
    /// Whether the spinner spins.
    pub fn spins(&self) -> bool {
        self.reading && !(self.calm && self.reading_since.elapsed() < PATIENCE)
    }
    pub fn shows_info(&self) -> bool {
        !self.o.no_input && self.o.info != InfoStyle::Hidden
    }

    /// Whether to show that actions are being held back.
    pub fn waits_visibly(&self) -> bool {
        self.waiting.since.is_some_and(|t| t.elapsed() > PATIENCE)
    }

    // The layout.

    pub fn separator(&self) -> &str {
        self.o.separator.as_deref().unwrap_or(if self.o.unicode { "─" } else { "-" })
    }

    pub fn spec(&self) -> Spec<'_> {
        let o = &self.o;
        let [border, list_border, input_border, header_border, header_lines_border, footer_border] = self.borders;
        Spec {
            width: self.size.0,
            height: self.size.1,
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
            separator: width(self.separator()) > 0,
            separator_default: o.separator.is_none(),
            header_visible: self.header_visible,
            header: o.header.len() as i32,
            header_lines: o.header_lines.min(i32::MAX as usize / 2) as i32,
            header_first: o.header_first,
            footer: o.footer.len() as i32,
            scrollbar: !self.scrollbars().1.is_empty(),
            preview: &self.preview.window,
            preview_active: self.preview.command != PreviewCommand::None,
            previewer: self.preview.possible,
            preview_forced: self.preview.forced,
        }
    }

    pub fn relayout(&mut self) {
        self.areas = self.spec().areas();
    }

    /// The preview window settings in force.
    pub fn window(&self) -> &PreviewWindow {
        match &self.preview.window.alternative {
            Some(w) if self.areas.alternative => w,
            _ => &self.preview.window,
        }
    }
    pub fn window_mut(&mut self) -> &mut PreviewWindow {
        let PreviewWindow { alternative, .. } = &self.preview.window;
        if !self.areas.alternative || alternative.is_none() {
            return &mut self.preview.window;
        }
        self.preview.window.alternative.as_mut().unwrap()
    }

    /// Whether a preview command should run: its window is visible, or is
    /// kept at size zero for the command's side effects.
    pub fn previews(&self) -> bool {
        self.areas.preview.is_some() || !self.window().visible() && !self.window().hidden
    }

    /// The fewest rows that make sense.
    pub fn min_height(&self) -> i32 {
        let spec = self.spec();
        let w = &self.preview.window;
        let preview = spec.previewer && w.above_or_below();
        let preview = if preview { 1 + w.border(self.o.layout).lines() } else { 0 };
        1 + spec.input_rows().max(1) + preview + self.borders[0].lines()
    }

    /// Rows that `count` items and everything around them take, for
    /// `--height=~…`.
    pub fn content_height(&self, count: usize) -> i32 {
        let spec = self.spec();
        let mut rows = count.min(i32::MAX as usize / 4) as i32 + spec.overhead();
        if spec.preview_active && self.preview.window.visible() {
            let w = self.window();
            let lines = w.border(self.o.layout).lines();
            if w.above_or_below() {
                rows = if w.size.percent {
                    (rows + 1 + lines).max((rows as f64 * 100.0 / (100.0 - w.size.value)) as i32)
                } else {
                    rows + w.size.value as i32 + lines
                };
            } else {
                rows = rows.max(1 + lines);
            }
        }
        rows + spec.frame()
    }

    // Commands.

    /// The items a command refers to: under the cursor, selected, matching.
    /// `None` if it needs one and there is none.
    pub fn arguments(&self, command: &Command, all_selected: bool) -> Option<[Vec<Item<'_>>; 3]> {
        let needs = command.needs();
        let item = |i: u32| Item { index: Some(i), text: self.output(i) };
        let current = self.current();
        let selected = (needs.selected || all_selected) && !self.selected.is_empty();
        if needs.slot && !needs.query && !needs.matched && !selected {
            let i = current?;
            return Some([vec![item(i)], vec![item(i)], Vec::new()]);
        }
        // A command that shows the query runs without an item too.
        let current = current.map_or_else(Item::default, item);
        let mut matched = Vec::new();
        if needs.matched {
            matched.reserve(self.len());
            match self.matches() {
                Some(m) if !self.o.raw => m.write_sorted(&mut |i| matched.push(item(i))),
                _ => matched.extend((0..self.len()).filter_map(|p| self.at(p)).map(item)),
            }
        }
        let selected = match self.selected.is_empty() {
            true => vec![current.clone()],
            false => self.selected.iter().map(item).collect(),
        };
        Some([vec![current], selected, matched])
    }

    /// The nth fields in force, or none if they cover everything.
    pub fn nth_fields(&self) -> &[Range] {
        if self.o.nth.iter().any(Range::is_full) { &[] } else { &self.o.nth }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::tests::opts;
    use crate::search::tests::Bench;

    /// The walker shows a saved list at once, and then takes out the files
    /// that are gone.
    #[test]
    fn the_cursor_stays_on_its_item_when_others_are_withdrawn() {
        let b = Bench::new();
        let r = b.request("seq 9");
        let found = b.ask(&r);
        let mut s = State::new(opts(&["-m"]), Theme::empty(), (80, 24));
        s.apply(found.clone(), found.request, &r.load);
        s.cursor = 5;
        [1, 5, 8].iter().for_each(|i| _ = s.select(*i));
        let mut withdraw = |i: usize| {
            r.load.store.snapshot().chunks[0].kill(i);
            // The query is still the same.
            let next = Found { request: found.request, ..b.ask(&r) };
            s.apply(next, found.request, &r.load);
            (s.len(), s.cursor, s.current(), s.selected.iter().collect::<Vec<_>>())
        };
        assert_eq!(withdraw(1), (8, 4, Some(5), vec![5, 8]), "before the cursor");
        assert_eq!(withdraw(7), (7, 4, Some(5), vec![5, 8]), "after it");
        assert_eq!(withdraw(5), (6, 4, Some(6), vec![8]), "under it");
    }

    /// A percentage of `--preview-window` is one of what is within the border.
    #[test]
    fn height_that_leaves_no_row_empty() {
        let height = |line: &str, items| {
            let o = opts(&line.split(' ').collect::<Vec<_>>());
            State::new(o, Theme::empty(), (80, 24)).content_height(items)
        };
        assert_eq!(height("--height=~100% --info=inline", 3), 4);
        assert_eq!(height("--height=~100% --info=inline --border --preview=x --preview-window=up,60%", 3), 12);
        let line = "--height=~100% --border=sharp --preview=x --preview-window=up,40%,border-bottom --padding=1 \
                    --header=hello --header-lines=2";
        assert_eq!(height(line, 1), 14);
    }

    #[test]
    fn separator_next_to_a_preview_that_may_come() {
        let shown = |line: &str| {
            let o = opts(&line.split(' ').collect::<Vec<_>>());
            State::new(o, Theme::empty(), (80, 24)).spec().separator_shown()
        };
        let line = "--list-border --preview-window=next,border-left,5";
        assert!(!shown(line), "the list's border does");
        assert!(shown(&format!("{line} --bind=a:preview(x)")));
        assert!(shown(&format!("{line} --bind=a:transform(x)")));
        assert!(shown(&format!("{line} --preview=x")));
        assert!(!shown("--list-border --preview-window=next --preview=x"), "the preview's border does");
    }
}
