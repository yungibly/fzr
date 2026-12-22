//! The items as the finder sees them: `--with-nth` applied, and the way back
//! to the line that was read.
use fzr_core::{Attr, Chunk, ChunkBuilder, Color, Pool, Snapshot, Span, Store, Style, ansi};
use fzr_matcher::fields::{Delimiter, Template};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

/// What `--with-nth` makes of each line.
#[derive(Clone, Debug)]
pub struct View {
    pub template: Option<Template>,
    pub delimiter: Delimiter,
    pub ansi: bool,
}

/// Items and, if a view is applied, the lines behind them under the same
/// indexes.
#[derive(Clone, Default)]
pub struct Items {
    pub shown: Snapshot,
    pub raw: Option<Snapshot>,
    pub ansi: bool,
}

impl Items {
    pub fn text(&self, index: u32) -> &[u8] {
        self.shown.text(index)
    }
    pub fn colors(&self, index: u32) -> &[Span] {
        let (chunk, i) = self.shown.locate(index);
        chunk.colors(i)
    }
    /// What accepting the item prints.
    pub fn output(&self, index: u32) -> Cow<'_, [u8]> {
        match &self.raw {
            None => self.shown.output(index).into(),
            Some(raw) if self.ansi && memchr::memchr2(0x1b, 0x0e, raw.text(index)).is_some() => {
                let mut out = Vec::new();
                ansi::strip(raw.text(index), &mut Style::default(), &mut out, &mut Vec::new());
                out.into()
            }
            Some(raw) => raw.text(index).into(),
        }
    }
}

/// Applies a [`View`] to a growing list of chunks.
pub struct Derived {
    view: View,
    store: Arc<Store>,
    /// Number of raw items that have been taken over.
    done: u32,
    /// Colour at the end of the last line.
    state: Style,
}

/// Chunks that a thread takes on at once; their results must be kept in order.
const BATCH: usize = 64;

impl Derived {
    /// For items from the index `first` on.
    pub fn new(view: View, first: u32) -> Derived {
        Derived { view, store: Store::starting_at(first), done: first, state: Style::default() }
    }

    /// Raw items from this index on are yet to be looked at.
    pub fn needs(&self) -> u32 {
        // Colours can go on from any line to the next.
        if self.view.ansi { self.done } else { u32::MAX }
    }

    /// Adds the chunks of `raw` that are new since the last call. Those that
    /// have been trimmed in the meantime are left out.
    pub fn follow(&mut self, raw: &Snapshot, pool: &Pool) {
        let first = raw.chunks.first().map_or(0, |c| c.base());
        if first > self.done {
            (self.store, self.done) = (Store::starting_at(first), first);
        }
        let new = &raw.chunks[raw.chunks.partition_point(|c| c.base() < self.done)..];
        self.done = raw.total;
        if self.view.ansi {
            // Colours can go on in the next line.
            for chunk in new {
                self.store.push(self.view.apply(chunk, &mut self.state));
            }
            return;
        }
        for batch in new.chunks(BATCH) {
            let slots: Vec<Mutex<ChunkBuilder>> = batch.iter().map(|_| Mutex::default()).collect();
            pool.run(batch.len(), |_, i| {
                *slots[i].lock().unwrap() = self.view.apply(&batch[i], &mut Style::default());
            });
            for slot in slots {
                self.store.push(slot.into_inner().unwrap());
            }
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        self.store.snapshot()
    }

    /// As [`Store::trim`].
    pub fn trim(&self, first: u32) {
        self.store.trim(first);
    }
}

impl View {
    fn apply(&self, chunk: &Chunk, state: &mut Style) -> ChunkBuilder {
        let mut out = ChunkBuilder::new();
        let (mut line, mut text, mut spans) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..chunk.len() {
            let index = Some(chunk.base() + i as u32);
            let raw = chunk.text(i);
            line.clear();
            if !self.ansi {
                match &self.template {
                    Some(t) => t.display(raw, index, &self.delimiter, &mut line),
                    None => line.extend_from_slice(raw),
                }
                out.push(&line);
                continue;
            }
            text.clear();
            spans.clear();
            match &self.template {
                None => ansi::strip(raw, state, &mut text, &mut spans),
                Some(t) => {
                    self.fill_colored(t, raw, index, state, &mut line);
                    ansi::strip(&line, &mut Style::default(), &mut text, &mut spans);
                    let shown = spans.iter().filter(|s| s.style.bg != Color::Default).map(|s| s.end as usize).max();
                    let blank = text.iter().rev().take_while(|b| b.is_ascii_whitespace()).count();
                    let len = (text.len() - blank).max(shown.unwrap_or(0));
                    text.truncate(len);
                    spans.retain_mut(|s| {
                        s.end = s.end.min(len as u32);
                        s.start < s.end || s.style.attr.has(Attr::FULL_BG) && s.start <= len as u32
                    });
                }
            }
            out.push_colored(&text, &spans);
        }
        out
    }

    /// Fills in the template with fields that each bring their own colour,
    /// so that they keep it wherever they end up.
    fn fill_colored(&self, t: &Template, raw: &[u8], index: Option<u32>, state: &mut Style, out: &mut Vec<u8>) {
        let line = fzr_matcher::to_valid(raw);
        let line = line.as_bytes();
        let mut ranges = Vec::new();
        self.delimiter.split(line, &mut ranges);
        let mut scratch = Vec::new();
        let fields: Vec<Vec<u8>> = ranges
            .into_iter()
            .map(|r| {
                let mut field = b"\x1b[m".to_vec();
                sgr(*state, &mut field);
                field.extend_from_slice(&line[r.clone()]);
                scratch.clear();
                ansi::strip(&line[r], state, &mut scratch, &mut Vec::new());
                field
            })
            .collect();
        let fields: Vec<&[u8]> = fields.iter().map(|f| &f[..]).collect();
        t.render(&fields, index, &self.delimiter, out);
    }
}

/// The escape sequence that turns the default style into `style`.
fn sgr(style: Style, out: &mut Vec<u8>) {
    use std::io::Write;
    let mut codes: Vec<String> = Vec::new();
    let attrs = [
        (Attr::BOLD, "1"),
        (Attr::DIM, "2"),
        (Attr::ITALIC, "3"),
        (Attr::BLINK, "5"),
        (Attr::REVERSE, "7"),
        (Attr::STRIKE, "9"),
    ];
    codes.extend(attrs.iter().filter(|a| style.attr.has(a.0)).map(|a| a.1.to_owned()));
    if style.attr.has(Attr::UNDERLINE) {
        let kind = (style.attr.0 & Attr::UNDERLINE_STYLE.0) >> 7;
        codes.push(if kind == 0 { "4".into() } else { format!("4:{}", kind + 1) });
    }
    for (color, base) in [(style.fg, 38), (style.bg, 48)] {
        match color {
            Color::Default => {}
            Color::Indexed(i) => codes.push(format!("{base};5;{i}")),
            Color::Rgb(r, g, b) => codes.push(format!("{base};2;{r};{g};{b}")),
        }
    }
    if !codes.is_empty() {
        let _ = write!(out, "\x1b[{}m", codes.join(";"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn items(view: View, lines: &[&str]) -> Items {
        let store = Store::new();
        let pool = Pool::new(2);
        let mut derived = Derived::new(view.clone(), 0);
        // Several chunks, taken in two steps.
        for part in lines.chunks(2) {
            let mut b = ChunkBuilder::new();
            part.iter().for_each(|l| b.push(l.as_bytes()));
            store.push(b);
            derived.follow(&store.snapshot(), &pool);
        }
        Items { shown: derived.snapshot(), raw: Some(store.snapshot()), ansi: view.ansi }
    }

    fn view(template: &str, ansi: bool) -> View {
        View { template: Some(Template::parse(template).unwrap()), delimiter: Delimiter::Awk, ansi }
    }

    #[test]
    fn lines_keep_their_index_and_output() {
        let it = items(view("{n}:{2}", false), &["a b c", "d e f", "g h", "i", "j k"]);
        let texts: Vec<_> = (0..5).map(|i| String::from_utf8_lossy(it.text(i)).into_owned()).collect();
        assert_eq!(texts, ["0:b", "1:e", "2:h", "3:", "4:k"]);
        assert_eq!(&*it.output(1), b"d e f");
    }

    #[test]
    fn many_chunks_at_once_stay_in_order() {
        let (store, pool) = (Store::new(), Pool::new(3));
        for i in 0..200 {
            let mut b = ChunkBuilder::new();
            b.push(format!("x {i}").as_bytes());
            store.push(b);
        }
        let mut derived = Derived::new(view("2", false), 0);
        derived.follow(&store.snapshot(), &pool);
        let shown = derived.snapshot();
        assert_eq!(shown.total, 200);
        for i in 0..200 {
            assert_eq!(shown.text(i), i.to_string().as_bytes());
        }
    }

    #[test]
    fn fields_keep_their_colours() {
        // The colour starts in the first field and is still on in the second,
        // which is the only one shown, and in the next line.
        let it = items(view("2", true), &["\x1b[31mone two\x1b[m x", "\x1b[1;44ma b  ", "c d"]);
        assert_eq!(it.text(0), b"two");
        assert_eq!(it.colors(0), [Span { start: 0, end: 3, style: Style { fg: Color::Indexed(1), ..Style::default() } }]);
        assert_eq!(it.text(1), b"b  ", "blanks with a background stay");
        assert_eq!(it.colors(2)[0].style.bg, Color::Indexed(4));
        assert_eq!(&*it.output(1), b"a b  ");
    }

    #[test]
    fn styles_survive_the_round_trip() {
        let styles = [
            Style { fg: Color::Rgb(1, 2, 3), bg: Color::Indexed(200), attr: Attr::BOLD | Attr::ITALIC },
            Style { fg: Color::Indexed(9), bg: Color::Default, attr: Attr::UNDERLINE | Attr::UNDERLINE_CURLY },
        ];
        for style in styles {
            let mut line = Vec::new();
            sgr(style, &mut line);
            line.push(b'x');
            let (mut state, mut text, mut spans) = (Style::default(), Vec::new(), Vec::new());
            ansi::strip(&line, &mut state, &mut text, &mut spans);
            assert_eq!((state, &text[..]), (style, &b"x"[..]));
        }
    }
}
