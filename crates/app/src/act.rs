//! What each action does. Ported from fzf's terminal.go.
use crate::actions::{self, Action, Kind, Target};
use crate::app::{App, Exit, OK, matcher_options, output_of, view_of};
use crate::jobs::{Keep, Prepared};
use crate::keymap::{Trigger, parse_chords, parse_sequence};
use crate::options::{Layout, MAX_MULTI, PreviewCommand, PreviewWindow, lines, parse_preview_window};
use crate::state::{Clicked, Jump, Track};
use crate::text::width;
use fzr_matcher::Range;
use fzr_matcher::fields::{Template, parse_ranges};
use std::rc::Rc;
use std::sync::Arc;

/// The first valid value after the current one in a `|`-separated list, and
/// the list rotated so that it ends with that value.
fn next_value(list: &str, is_current: impl Fn(&str) -> bool, is_valid: impl Fn(&str) -> bool) -> (String, String) {
    let values: Vec<&str> = list.split('|').collect();
    // An invalid value is never current, even if it leads to the current one.
    let current = |v: &str| is_valid(v) && is_current(v);
    let start = match values.last() {
        // The value chosen by the previous call.
        Some(last) if current(last) => 0,
        _ => values.iter().position(|v| current(v)).map_or(0, |i| i + 1),
    };
    let order = (0..values.len()).map(|i| (start + i) % values.len());
    for n in order {
        if is_valid(values[n]) && !current(values[n]) {
            let rotated: Vec<&str> = values[n + 1..].iter().chain(&values[..=n]).copied().collect();
            return (values[n].to_owned(), rotated.join("|"));
        }
    }
    let any = values.iter().find(|v| is_valid(v)).unwrap_or(&values[0]);
    ((*any).to_owned(), list.to_owned())
}

/// All fields, which is how a search without `--nth` works.
fn is_all(nth: &[Range]) -> bool {
    nth.is_empty() || nth.len() == 1 && nth[0].is_full()
}

fn preview_command(s: &str) -> PreviewCommand {
    match s {
        "" => PreviewCommand::None,
        "builtin" => PreviewCommand::Builtin,
        s => PreviewCommand::Shell(s.to_owned()),
    }
}

/// fzf leaves the last action as it is after these.
fn is_recorded(kind: Kind) -> bool {
    !matches!(
        kind,
        Kind::Transform(_)
            | Kind::BgTransform(_)
            | Kind::Change(Target::InfoCommand)
            | Kind::Preview
            | Kind::ChangePreview
            | Kind::RefreshPreview
            | Kind::Execute
            | Kind::ExecuteSilent
            | Kind::ExecuteMulti
            | Kind::Reload
            | Kind::ReloadSync
            | Kind::Become
    )
}

impl App {
    /// Runs one action, unless actions are being held back.
    pub fn act(&mut self, a: &Rc<Action>) {
        let ends = matches!(a.kind, Kind::Abort | Kind::Cancel);
        if self.s.waiting.since.is_some() && !self.turn.from_job {
            if ends {
                self.s.waiting = Default::default();
            }
            return;
        }
        let about_tracking = matches!(a.kind, Kind::ToggleTrack | Kind::ToggleTrackCurrent | Kind::UntrackCurrent);
        if self.s.following.blocked && !self.turn.from_job && !about_tracking {
            if ends {
                self.s.unblock();
            }
            return;
        }
        let recorded = is_recorded(a.kind);
        self.guarded(|app| {
            app.perform(a);
            if recorded {
                app.s.action_name = a.kind.name();
            }
        });
    }

    /// Runs something that may edit the query. A hidden query stays as it is.
    pub fn guarded(&mut self, f: impl FnOnce(&mut App)) {
        let query = self.s.line.as_str().to_owned();
        f(self);
        if self.s.line.as_str() == query {
            return;
        }
        if self.s.o.no_input {
            self.s.line.set(&query);
            self.turn.at_eof = false;
        } else {
            self.s.query_override = None;
        }
    }

    fn perform(&mut self, a: &Rc<Action>) {
        let arg = || a.arg.borrow().clone();
        let s = &mut self.s;
        match a.kind {
            Kind::Ignore | Kind::Click | Kind::Wait => {}

            // Ending.
            Kind::Abort => self.quit(),
            Kind::Accept => self.accept(),
            Kind::AcceptNonEmpty => {
                if !s.selected.is_empty() || s.len() > 0 || !s.reading && s.count == 0 {
                    self.accept();
                }
            }
            Kind::AcceptOrPrintQuery => {
                if !s.selected.is_empty() || s.len() > 0 {
                    self.accept();
                } else {
                    self.print_query();
                }
            }
            Kind::PrintQuery => self.print_query(),
            Kind::Close => {
                if s.areas.preview.is_some() {
                    self.toggle_preview();
                } else {
                    self.quit();
                }
            }
            Kind::Become => {
                if let Some((line, files)) = self.render(&arg(), false) {
                    // The command needs them, and nobody is left to clean up.
                    std::mem::forget(files);
                    let env = self.environ(false);
                    self.exit = Some(Exit { become_: Some((line, env)), ..Exit::with(OK) });
                }
            }

            // Editing.
            Kind::BeginningOfLine => s.line.beginning_of_line(),
            Kind::EndOfLine => s.line.end_of_line(),
            Kind::BackwardChar => s.line.backward_char(),
            Kind::ForwardChar => s.line.forward_char(),
            Kind::BackwardWord => s.line.backward_word(),
            Kind::ForwardWord => s.line.forward_word(),
            Kind::BackwardSubword => s.line.backward_subword(),
            Kind::ForwardSubword => s.line.forward_subword(),
            Kind::DeleteChar => {
                s.line.delete_char();
            }
            Kind::DeleteCharEof => {
                if !s.line.delete_char() && s.line.cursor() == 0 {
                    self.quit();
                }
            }
            Kind::BackwardDeleteChar => {
                self.turn.at_eof = s.line.is_empty();
                s.line.backward_delete_char();
            }
            Kind::BackwardDeleteCharEof => {
                if s.line.is_empty() {
                    self.quit();
                } else {
                    s.line.backward_delete_char();
                }
            }
            Kind::Cancel => {
                if s.line.is_empty() {
                    self.quit();
                } else {
                    s.line.cancel();
                }
            }
            Kind::ClearQuery => {
                s.line.clear();
            }
            Kind::KillLine => {
                s.line.kill_line();
            }
            Kind::KillWord => {
                s.line.kill_word();
            }
            Kind::KillSubword => {
                s.line.kill_subword();
            }
            Kind::UnixLineDiscard | Kind::UnixWordRubout | Kind::BackwardKillWord | Kind::BackwardKillSubword => {
                self.turn.at_eof = s.line.is_empty();
                match a.kind {
                    Kind::UnixLineDiscard => s.line.unix_line_discard(),
                    Kind::UnixWordRubout => s.line.unix_word_rubout(),
                    Kind::BackwardKillWord => s.line.backward_kill_word(),
                    _ => s.line.backward_kill_subword(),
                };
            }
            Kind::Yank => {
                s.line.yank();
            }
            Kind::Insert(c) => {
                s.line.insert_char(c);
            }
            Kind::Put => {
                let text = arg();
                match self.turn.typed.filter(|_| text.is_empty()) {
                    Some(c) => s.line.insert_char(c),
                    None => s.line.insert(&text),
                };
            }
            Kind::ReplaceQuery => {
                if let Some(i) = s.current() {
                    let found = s.found.as_ref().expect("there is an item");
                    let text = crate::text::lossy(found.items.text(i)).into_owned();
                    s.line.set(&text);
                }
            }
            Kind::PrevHistory | Kind::NextHistory => {
                if let Some(h) = &mut s.o.history {
                    h.edit(s.line.as_str().to_owned());
                    s.line.set(if a.kind == Kind::PrevHistory { h.previous() } else { h.next() });
                }
            }

            // Moving.
            Kind::Up | Kind::Down => {
                s.move_by(if a.kind == Kind::Up { 1 } else { -1 }, true);
            }
            Kind::UpMatch | Kind::DownMatch => s.move_to_match(a.kind == Kind::UpMatch),
            Kind::First => {
                s.move_to(0);
                s.constrain();
            }
            Kind::Best => {
                let best = s.matches().and_then(|m| m.get(0)).filter(|_| s.o.raw);
                let rank = best.and_then(|i| s.rank_of(i));
                s.move_to(rank.unwrap_or(0) as i64);
                s.constrain();
            }
            Kind::Last => {
                s.move_to(s.len() as i64 - 1);
                s.constrain();
            }
            Kind::Position => {
                if let Ok(n) = arg().trim().parse::<i32>() {
                    let to = if n > 0 { n as i64 - 1 } else if n < 0 { n as i64 + s.len() as i64 } else { 0 };
                    s.move_to(to);
                    s.constrain();
                }
            }
            Kind::PageUp => s.move_page(true, false),
            Kind::PageDown => s.move_page(false, false),
            Kind::HalfPageUp => s.move_page(true, true),
            Kind::HalfPageDown => s.move_page(false, true),
            Kind::OffsetUp => s.scroll(true),
            Kind::OffsetDown => s.scroll(false),
            Kind::OffsetMiddle => s.scroll_to_middle(),
            Kind::NextSelected => s.move_to_selected(true),
            Kind::PrevSelected => s.move_to_selected(false),
            Kind::Jump | Kind::JumpAccept => {
                if s.len() > 0 {
                    s.jump = if a.kind == Kind::Jump { Jump::On } else { Jump::Accept };
                }
            }

            // Selecting.
            Kind::Select => {
                if let Some(i) = s.current().filter(|_| s.o.multi > 0) {
                    s.select(i);
                }
            }
            Kind::Deselect => {
                if let Some(i) = s.current().filter(|i| s.o.multi > 0 && s.selected.has(*i)) {
                    s.deselect(i);
                }
            }
            Kind::Toggle => {
                if s.o.multi > 0 {
                    s.toggle();
                }
            }
            Kind::ToggleUp | Kind::ToggleDown => self.toggle_and_move(a.kind == Kind::ToggleUp),
            Kind::ToggleIn | Kind::ToggleOut => {
                let up = (a.kind == Kind::ToggleIn) == (s.o.layout != Layout::Default);
                self.toggle_and_move(up);
            }
            Kind::SelectAll => s.select_matches(Some(true)),
            Kind::DeselectAll => s.select_matches(Some(false)),
            Kind::ToggleAll => s.select_matches(None),
            Kind::ClearSelection => {
                if s.o.multi > 0 {
                    s.clear_selection();
                }
            }
            Kind::ChangeMulti => {
                let text = arg();
                let multi = match text.trim().parse::<usize>() {
                    _ if text.is_empty() => MAX_MULTI,
                    Ok(n) => n.min(MAX_MULTI),
                    Err(_) => s.o.multi,
                };
                if s.o.multi > 0 && multi != s.o.multi {
                    s.clear_selection();
                }
                s.o.multi = multi;
            }
            Kind::Exclude => {
                if let Some(i) = s.current() {
                    if s.selected.has(i) {
                        s.deselect(i);
                    }
                    self.exclude(&[i]);
                }
            }
            Kind::ExcludeMulti => {
                if s.selected.is_empty() {
                    let current: Vec<u32> = s.current().into_iter().collect();
                    self.exclude(&current);
                } else {
                    let items: Vec<u32> = s.selected.iter().collect();
                    s.clear_selection();
                    self.exclude(&items);
                }
                self.turn.changed = true;
            }

            // Searching.
            Kind::ToggleSort => {
                s.o.sort = !s.o.sort;
                self.rebuild_options();
            }
            Kind::ToggleSearch => {
                s.paused = !s.paused;
                self.turn.changed |= !s.paused;
            }
            Kind::EnableSearch => {
                s.paused = false;
                self.turn.changed = true;
            }
            Kind::DisableSearch => s.paused = true,
            Kind::ToggleGrep => self.toggle_grep(),
            Kind::ToggleTrack => {
                s.track = match s.track {
                    Track::Off => Track::All,
                    Track::All => Track::Off,
                    current => current,
                };
                s.unblock();
            }
            Kind::ToggleTrackCurrent => {
                s.track = match s.track {
                    Track::Off => s.track_current(),
                    Track::Current(_) => Track::Off,
                    all => all,
                };
                s.unblock();
            }
            Kind::TrackCurrent => {
                if s.track != Track::All {
                    s.track = s.track_current();
                }
            }
            Kind::UntrackCurrent => {
                if s.track != Track::All {
                    s.track = Track::Off;
                }
                s.unblock();
            }
            Kind::ToggleRaw => s.set_raw(!s.o.raw),
            Kind::EnableRaw => s.set_raw(true),
            Kind::DisableRaw => s.set_raw(false),
            Kind::Reload | Kind::ReloadSync => {
                let sync = a.kind == Kind::ReloadSync;
                let template = arg();
                let needs = crate::placeholder::Command::parse(&template).needs();
                let job = match self.render(&template, false) {
                    None if needs.slot && !needs.query => return,
                    None => self.prepare(&template),
                    Some((line, files)) => Prepared { line, env: self.environ(false), files },
                };
                let job = crate::source::Job { line: job.line, env: job.env, files: job.files };
                self.turn.reload = Some((job, sync));
                self.s.follow_across_reload(sync);
            }

            // Looks.
            Kind::ToggleHeader => s.header_visible = !s.header_visible,
            Kind::ShowHeader => s.header_visible = true,
            Kind::HideHeader => s.header_visible = false,
            Kind::ToggleInput => s.o.no_input = !s.o.no_input,
            Kind::ShowInput => s.o.no_input = false,
            Kind::HideInput => s.o.no_input = true,
            Kind::ToggleWrap => {
                s.o.wrap = !s.o.wrap;
                s.o.wrap_word &= s.o.wrap;
            }
            Kind::ToggleWrapWord => {
                s.o.wrap_word = !s.o.wrap_word;
                s.o.wrap = s.o.wrap_word;
            }
            Kind::ToggleMultiLine => s.o.multi_line = !s.o.multi_line,
            Kind::ToggleHscroll => s.o.hscroll = !s.o.hscroll,
            Kind::ToggleZoom => self.toggle_zoom(),
            Kind::ClearScreen => {
                if let Some(t) = &mut self.term {
                    t.redraw();
                }
            }
            Kind::Bell => {
                if let Some(t) = &mut self.term {
                    let _ = t.bell();
                }
            }
            Kind::SigStop => self.stop(),

            // Previews.
            Kind::TogglePreview | Kind::ShowPreview | Kind::HidePreview => {
                let shown = s.areas.preview.is_some();
                let any = s.preview.command != PreviewCommand::None;
                let wanted = match a.kind {
                    Kind::ShowPreview => !shown && any,
                    Kind::HidePreview => shown,
                    _ => shown || any,
                };
                if wanted {
                    self.toggle_preview();
                }
            }
            Kind::TogglePreviewWrap | Kind::TogglePreviewWrapWord => {
                if s.areas.preview.is_some() {
                    let w = s.window_mut();
                    if a.kind == Kind::TogglePreviewWrapWord {
                        w.wrap_word = !w.wrap_word;
                        w.wrap = w.wrap_word;
                    } else {
                        w.wrap = !w.wrap;
                        w.wrap_word &= w.wrap;
                    }
                }
            }
            Kind::PreviewTop => self.scroll_preview_to(|_, _| 0),
            Kind::PreviewBottom => self.scroll_preview_to(|total, height| total - height),
            Kind::PreviewUp => self.scroll_preview(-1),
            Kind::PreviewDown => self.scroll_preview(1),
            Kind::PreviewPageUp => self.scroll_preview(-self.preview_height()),
            Kind::PreviewPageDown => self.scroll_preview(self.preview_height()),
            Kind::PreviewHalfPageUp => self.scroll_preview(-self.preview_height() / 2),
            Kind::PreviewHalfPageDown => self.scroll_preview(self.preview_height() / 2),
            Kind::Preview => {
                if s.areas.preview.is_none() {
                    // Even if hidden, or without a command.
                    self.show_window(true);
                }
                self.refresh_preview(&preview_command(&arg()));
            }
            Kind::RefreshPreview => {
                let command = s.preview.command.clone();
                self.refresh_preview(&command);
            }
            Kind::ChangePreview => {
                let command = preview_command(&arg());
                if s.preview.command != command {
                    s.preview.command = command.clone();
                    self.show_window(false);
                    self.refresh_preview(&command);
                }
            }
            Kind::ChangePreviewWindow => self.change_preview_window(a),

            // Commands.
            Kind::Execute | Kind::ExecuteMulti => {
                if let Some((line, _files)) = self.render(&arg(), a.kind == Kind::ExecuteMulti) {
                    self.execute(&line);
                }
            }
            Kind::ExecuteSilent => {
                if let Some((line, files)) = self.render(&arg(), false) {
                    let env = self.environ(false);
                    self.capture(Prepared { line, env, files }, Keep::Nothing);
                }
            }
            Kind::BgCancel => self.jobs.cancel(),
            Kind::Change(target) => self.assign(target, arg(), Some(a)),
            Kind::Transform(target) => {
                let job = self.prepare(&arg());
                let output = self.capture(job, output_of(target));
                if self.exit.is_none() {
                    self.assign(target, output, None);
                }
            }
            Kind::BgTransform(_) => {
                let job = self.prepare(&arg());
                self.jobs.add((a.kind, arg()), job, self.turn.typed);
            }

            // Bindings.
            Kind::Print => s.printed.push(arg()),
            Kind::Unbind | Kind::Rebind | Kind::ToggleBind => {
                for (key, _) in parse_chords(&arg(), "").unwrap_or_default() {
                    let bound = self.keymap.get(key).is_some();
                    if a.kind == Kind::Unbind || a.kind == Kind::ToggleBind && bound {
                        self.keymap.0.remove(&key);
                    } else if let Some(list) = self.original.get(key) {
                        self.keymap.0.insert(key, list.clone());
                    }
                }
            }
            Kind::Trigger => self.trigger(&arg()),
        }
    }

    fn toggle_and_move(&mut self, up: bool) {
        if self.s.o.multi > 0 && self.s.toggle() {
            self.s.move_by(if up { 1 } else { -1 }, true);
        }
    }

    fn trigger(&mut self, keys: &str) {
        let was_blocked = self.s.waiting.since.is_some();
        let keys: Vec<Trigger> = parse_sequence(keys, "").unwrap_or_default().into_iter().map(|k| k.0).collect();
        for (n, &key) in keys.iter().enumerate() {
            // Not from within itself.
            if self.turn.triggering.contains(&key) {
                continue;
            }
            if let Some(list) = self.keymap.get(key).cloned() {
                self.turn.triggering.push(key);
                self.run(&list);
                self.turn.triggering.pop();
            }
            if !was_blocked && self.s.waiting.since.is_some() {
                let rest = keys[n + 1..].iter().filter(|k| !self.turn.triggering.contains(k));
                let rest = rest.filter_map(|k| self.keymap.get(*k)).flat_map(|l| l.to_vec());
                self.s.waiting.pending.extend(rest);
                return;
            }
            if self.exit.is_some() {
                return;
            }
        }
    }

    fn rebuild_options(&mut self) {
        let mut options = matcher_options(&self.s.o);
        if is_all(&options.nth) {
            options.nth.clear();
        }
        self.options = Arc::new(options);
        self.turn.changed = true;
    }

    /// Gives something a new value. `cycle` is the action if its argument is
    /// a list of values to take turns.
    pub fn assign(&mut self, target: Target, value: String, cycle: Option<&Rc<Action>>) {
        let s = &mut self.s;
        match target {
            Target::Actions => {
                let list = actions::parse(value.trim_matches(['\r', '\n']), self.turn.typed.is_some());
                if let Ok(list) = list {
                    self.run(&list);
                }
            }
            Target::Query => {
                s.line.set(&value);
            }
            Target::Search => {
                s.query_override = Some(value);
                self.turn.changed = true;
            }
            Target::Prompt => s.o.prompt = value,
            Target::Ghost => s.o.ghost = value,
            Target::Pointer => {
                if width(&value) <= 2 {
                    s.o.pointer = Some(value);
                }
            }
            Target::Header => {
                s.o.header = if value.is_empty() { Vec::new() } else { lines(&value) };
                s.header_click = Clicked::default();
            }
            Target::Footer => {
                s.o.footer = if value.is_empty() { Vec::new() } else { lines(&value) };
                s.footer_click = Clicked::default();
            }
            Target::HeaderLines => {
                if let Ok(n) = value.parse::<usize>()
                    && n != s.o.header_lines
                {
                    s.o.header_lines = n;
                    s.selected.retain(|i| i as usize >= n);
                    s.target = s.current();
                    self.turn.changed = true;
                }
            }
            Target::InfoCommand => {
                if s.o.info_command != value {
                    s.o.info_command = value;
                    self.forget_info();
                }
            }
            Target::BorderLabel => s.o.border_label.text = value,
            Target::ListLabel => s.o.list_label.text = value,
            Target::PreviewLabel => s.o.preview_label.text = value,
            Target::InputLabel => s.o.input_label.text = value,
            Target::HeaderLabel => s.o.header_label.text = value,
            Target::FooterLabel => s.o.footer_label.text = value,
            Target::Nth => self.change_nth(value, cycle),
            Target::WithNth => self.change_with_nth(value, cycle),
        }
    }

    fn change_nth(&mut self, mut value: String, cycle: Option<&Rc<Action>>) {
        // Nothing stands for what --nth says.
        let default = self.default_nth.clone();
        let resolve = |v: &str| if v.is_empty() { Some(default.clone()) } else { parse_ranges(v).ok() };
        let now = &self.s.o.nth;
        let is_current = |nth: &[Range]| nth == &now[..] || is_all(nth) && is_all(now);
        if let Some(action) = cycle {
            let (next, rotated) =
                next_value(&value, |v| resolve(v).is_some_and(|n| is_current(&n)), |v| resolve(v).is_some());
            *action.arg.borrow_mut() = rotated;
            value = next;
        }
        if let Some(nth) = resolve(&value).filter(|n| !is_current(n)) {
            self.s.o.nth = nth;
            self.rebuild_options();
        }
    }

    fn change_with_nth(&mut self, mut value: String, cycle: Option<&Rc<Action>>) {
        let Some((_, now)) = &self.s.o.with_nth else { return };
        let resolve = |v: &str| if v.is_empty() { self.default_with_nth.clone() } else { v.to_owned() };
        if let Some(action) = cycle {
            let (next, rotated) =
                next_value(&value, |v| resolve(v) == *now, |v| Template::parse(&resolve(v)).is_ok());
            *action.arg.borrow_mut() = rotated;
            value = next;
        }
        let value = resolve(&value);
        if value != *now
            && let Ok(template) = Template::parse(&value)
        {
            self.s.o.with_nth = Some((template, value));
            self.s.filter_selection = true;
            self.view = view_of(&self.s.o);
            self.turn.changed = true;
        }
    }

    // The preview window.

    /// Lays everything out again after a change to the preview window.
    pub fn show_window(&mut self, forced: bool) {
        self.s.preview.forced = forced;
        self.s.relayout();
        self.s.constrain();
    }

    fn toggle_preview(&mut self) {
        let w = self.s.window_mut();
        w.hidden = !w.hidden;
        self.show_window(false);
        if self.s.previews() {
            self.refresh_preview(&self.s.preview.command.clone());
        } else {
            // Or it would show up when the window returns.
            self.s.preview.cancel();
            self.s.preview.clear();
        }
    }

    fn preview_height(&self) -> i64 {
        self.s.areas.preview.map_or(0, |p| p.inner.h as i64)
    }
    pub fn scroll_preview(&mut self, rows: i64) {
        let offset = self.s.preview.offset as i64;
        self.scroll_preview_to(|_, _| offset + rows);
    }
    fn scroll_preview_to(&mut self, to: impl Fn(i64, i64) -> i64) {
        let Some(area) = self.s.areas.preview.map(|p| p.inner) else { return };
        let window = self.s.window().clone();
        let to = to(self.s.preview.total() as i64, area.h as i64);
        let sign = self.s.preview_sign().to_owned();
        self.s.preview.scroll_to(to, &window, area, &sign);
    }

    fn change_preview_window(&mut self, a: &Action) {
        let old = self.s.preview.window.clone();
        let old_scroll = old.scroll.clone();
        let choice = a.next_choice();
        // What the user has toggled stays, unless the choice says otherwise.
        let initial = &self.s.preview.initial;
        let mut new = PreviewWindow { wrap: old.wrap, wrap_word: old.wrap_word, ..initial.clone() };
        if !choice.is_empty() && initial.hidden {
            new.hidden = false;
        }
        let _ = parse_preview_window(&mut new, &choice);
        let same = (old.size, old.position, old.border, old.hidden, old.threshold, &old.alternative)
            == (new.size, new.position, new.border, new.hidden, new.threshold, &new.alternative);
        let follow = new.follow;
        self.s.preview.window = new;
        // Do not drop a window that `preview(…)` has forced open.
        let keep = self.s.areas.preview.is_some() && !self.s.window().hidden;
        self.show_window(if same { self.s.preview.forced } else { keep });
        if !same {
            if old.hidden && self.s.areas.preview.is_some() {
                self.refresh_preview(&self.s.preview.command.clone());
            } else if self.s.window().hidden {
                self.s.preview.cancel();
            }
        }
        if self.s.areas.preview.is_some() && old_scroll != self.s.window().scroll {
            let offset = self.scroll_offset() as i64;
            self.scroll_preview_to(|_, _| offset);
        }
        self.s.preview.follow(follow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_take_turns() {
        let next = |list: &str, now: &str| next_value(list, |v| v == now, |v| v != "bad");
        let owned = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(next("1|2|3", "3"), owned("1", "2|3|1"));
        assert_eq!(next("2|3|1", "1"), owned("2", "3|1|2"));
        assert_eq!(next("1|2|3", "1"), owned("2", "3|1|2"));
        assert_eq!(next("1|2|3", "x"), owned("1", "2|3|1"));
        assert_eq!(next("bad|2", "x"), owned("2", "bad|2"));
        assert_eq!(next("1", "1"), owned("1", "1"));
    }
}
