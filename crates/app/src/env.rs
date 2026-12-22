//! The `FZF_…` variables for child commands. Ported from fzf's terminal.go.
use crate::options::Layout;
use crate::render::Styled;
use crate::state::State;
use crate::text::{first_line, lossy, width};
use fzr_matcher::fields::Delimiter;
use std::ffi::{OsStr, OsString};
use std::os::unix::ffi::{OsStrExt, OsStringExt};

pub type Env = Vec<(OsString, OsString)>;

/// Longer items stay out of the environment, whose size is limited.
const MAX_ITEM: usize = 64 << 10;

impl State {
    /// Our own environment and what commands may want to know. `top` is the
    /// row of the terminal where the drawing area begins.
    pub fn environ(&self, for_preview: bool, top: i32) -> Env {
        let o = &self.o;
        let mut env: Env = std::env::vars_os().collect();
        let mut raw = |name: &str, value: &[u8]| {
            // The system does not take these.
            if !value.contains(&0) {
                env.push((name.into(), OsStr::from_bytes(value).to_owned()));
            }
        };
        let mut set = |name: &str, value: &str| raw(name, value.as_bytes());
        let idle = self.last_active.elapsed().as_millis();
        set("FZF_QUERY", self.line.as_str());
        set("FZF_ACTION", &self.action_name);
        set("FZF_KEY", &self.last_key);
        set("FZF_IDLE_TIME", &(idle / 1000).to_string());
        set("FZF_IDLE_TIME_MS", &idle.to_string());
        set("FZF_PROMPT", &o.prompt);
        set("FZF_GHOST", &o.ghost);
        set("FZF_POINTER", self.pointer());
        for (name, label) in [
            ("FZF_PREVIEW_LABEL", &o.preview_label),
            ("FZF_BORDER_LABEL", &o.border_label),
            ("FZF_LIST_LABEL", &o.list_label),
            ("FZF_INPUT_LABEL", &o.input_label),
            ("FZF_HEADER_LABEL", &o.header_label),
        ] {
            set(name, &label.text);
        }
        set("FZF_DIRECTION", if o.layout == Layout::Default { "up" } else { "down" });
        if !o.nth.is_empty() {
            let ranges: Vec<String> = o.nth.iter().map(|r| r.to_string()).collect();
            set("FZF_NTH", &ranges.join(","));
        }
        if let Some((_, template)) = &o.with_nth {
            set("FZF_WITH_NTH", template);
        }
        if o.raw {
            set("FZF_RAW", if self.current().is_some_and(|i| self.is_match(i)) { "1" } else { "0" });
        }
        if o.wrap {
            set("FZF_WRAP", if o.wrap_word { "word" } else { "char" });
        }
        let state = match (o.no_input, self.paused) {
            (true, _) => "hidden",
            (_, true) => "disabled",
            _ => "enabled",
        };
        set("FZF_INPUT_STATE", state);
        let numbers = [
            ("FZF_TOTAL_COUNT", self.count),
            ("FZF_MATCH_COUNT", self.matched()),
            ("FZF_SELECT_COUNT", self.selected.len()),
            ("FZF_LINES", self.areas.height as usize),
            ("FZF_COLUMNS", self.areas.width as usize),
            ("FZF_POS", self.len().min(self.cursor + 1)),
            ("FZF_CLICK_HEADER_LINE", self.header_click.line),
            ("FZF_CLICK_HEADER_COLUMN", self.header_click.column),
            ("FZF_CLICK_FOOTER_LINE", self.footer_click.line),
            ("FZF_CLICK_FOOTER_COLUMN", self.footer_click.column),
        ];
        for (name, n) in numbers {
            set(name, &n.to_string());
        }
        if let Some((word, nth)) = self.clicked_header_word() {
            set("FZF_CLICK_HEADER_WORD", &word);
            set("FZF_CLICK_HEADER_NTH", &nth);
        }
        if let Some(word) = self.clicked_footer_word() {
            set("FZF_CLICK_FOOTER_WORD", &word);
        }
        if let Some(p) = self.areas.preview.filter(|p| p.inner.h > 0) {
            let (lines, columns) = (p.inner.h.to_string(), p.inner.w.to_string());
            if for_preview {
                set("LINES", &lines);
                set("COLUMNS", &columns);
            }
            set("FZF_PREVIEW_LINES", &lines);
            set("FZF_PREVIEW_COLUMNS", &columns);
            set("FZF_PREVIEW_TOP", &(top + p.inner.y).to_string());
            set("FZF_PREVIEW_LEFT", &p.inner.x.to_string());
        }
        if let Some(i) = self.current() {
            let text = self.output(i);
            if text.len() <= MAX_ITEM {
                raw("FZF_CURRENT_ITEM", &text);
            }
        }
        env
    }

    /// The word of the header under the last click, and its number for
    /// `change-nth`, which counts the words of the lines above too.
    fn clicked_header_word(&self) -> Option<(String, String)> {
        let line = self.header_click.line.checked_sub(1)?;
        let own = self.o.header.clone();
        let mut items: Vec<String> = Vec::new();
        if let Some(found) = &self.found {
            items = found.header.iter().take(self.o.header_lines).map(|h| lossy(&h.0).into_owned()).collect();
        }
        let count = own.len() + items.len();
        // As they are numbered by clicks.
        let lines: Vec<String> = match self.o.layout {
            Layout::Reverse => own.into_iter().chain(items).collect(),
            Layout::Default => items.into_iter().rev().chain(own).collect(),
            Layout::ReverseList => items.into_iter().chain(own).collect(),
        };
        let text = |s: &str| Styled::new(s, &mut Default::default()).text;
        let clicked = text(lines.get(line)?);
        let mut words = Vec::new();
        let mut before = 0;
        for l in &lines[..line] {
            self.o.delimiter.split(text(l).as_bytes(), &mut words);
            before += words.len();
            words.clear();
        }
        let (n, word, words) = self.word_at(&clicked, &self.o.delimiter, self.header_click.column)?;
        let last = line + 1 == count && n + 1 == words;
        Some((word, format!("{}{}", before + n + 1, if last { ".." } else { "" })))
    }

    fn clicked_footer_word(&self) -> Option<String> {
        let line = self.o.footer.get(self.footer_click.line.checked_sub(1)?)?;
        let line = Styled::new(line, &mut Default::default()).text;
        Some(self.word_at(&line, &Delimiter::Awk, self.footer_click.column)?.1)
    }

    /// The number of the word at a column, the word, and how many there are.
    fn word_at(&self, line: &str, delimiter: &Delimiter, column: usize) -> Option<(usize, String, usize)> {
        let line = first_line(line);
        let column = column.checked_sub(1)?;
        let mut words = Vec::new();
        delimiter.split(line.as_bytes(), &mut words);
        for (n, range) in words.iter().enumerate() {
            let before = crate::text::expand_tabs(line.get(..range.start)?, 0, self.o.tabstop);
            let start = width(&before);
            let word = crate::text::expand_tabs(line.get(range.clone())?, start, self.o.tabstop);
            let word = word.trim_end();
            let blank = word.len() - word.trim_start().len();
            if column >= start + blank && column < start + width(word) {
                return Some((n, word.to_owned(), words.len()));
            }
        }
        None
    }
}

/// Adds a variable for one command.
pub fn with(mut env: Env, name: &str, value: String) -> Env {
    env.push((name.into(), OsString::from_vec(value.into_bytes())));
    env
}
