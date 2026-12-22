//! The query line. Editing follows fzf's terminal.go, down to which text each
//! action leaves for `yank`.
use crate::text;

/// fzf's limit on the length of a query, in characters.
pub const MAX_CHARS: usize = 1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Word {
    /// Letters and digits.
    Normal,
    /// The same, but also split where camelCase does.
    Sub,
    /// `--filepath-word`: anything between slashes.
    Path,
}

/// Every method that can change the text returns whether it did.
#[derive(Clone, Debug, Default)]
pub struct LineEditor {
    text: String,
    /// Byte offset of the cursor.
    cursor: usize,
    yanked: String,
    path_words: bool,
    /// Byte offset of the first character that `view` shows.
    scroll: usize,
}

/// The part of the line that fits on the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View<'a> {
    pub before: &'a str,
    pub after: &'a str,
    /// Column of the cursor, which is the width of `before`.
    pub cursor: usize,
}

impl LineEditor {
    /// Starts with the cursor at the end of `text`. `path_words` is
    /// `--filepath-word`.
    pub fn new(text: &str, path_words: bool) -> Self {
        let mut line = LineEditor { path_words, ..Default::default() };
        line.set(text);
        line
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
    /// Byte offset of the cursor.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Replaces the text, as `change-query` does, and moves to its end.
    pub fn set(&mut self, text: &str) -> bool {
        let new: String = text.chars().map(|c| if c == '\t' { ' ' } else { c }).take(MAX_CHARS).collect();
        let changed = new != self.text;
        self.cursor = new.len();
        self.text = new;
        changed
    }

    pub fn insert(&mut self, text: &str) -> bool {
        self.text.insert_str(self.cursor, text);
        self.cursor += text.len();
        if self.text.len() > MAX_CHARS
            && let Some((end, _)) = self.text.char_indices().nth(MAX_CHARS)
        {
            self.text.truncate(end);
            self.cursor = self.cursor.min(end);
        }
        !text.is_empty()
    }

    pub fn insert_char(&mut self, c: char) -> bool {
        self.insert(c.encode_utf8(&mut [0; 4]))
    }

    /// Inserts pasted text: line breaks and tabs inside it become spaces, and
    /// control characters are dropped.
    pub fn paste(&mut self, text: &str) -> bool {
        let text = text.trim_end_matches(['\r', '\n']).replace("\r\n", " ");
        let clean: String = text
            .chars()
            .map(|c| if matches!(c, '\r' | '\n' | '\t') { ' ' } else { c })
            .filter(|c| !c.is_control())
            .take(MAX_CHARS)
            .collect();
        self.insert(&clean)
    }

    /// `yank`
    pub fn yank(&mut self) -> bool {
        let text = std::mem::take(&mut self.yanked);
        let changed = self.insert(&text);
        self.yanked = text;
        changed
    }

    /// `clear-query`
    pub fn clear(&mut self) -> bool {
        self.set("")
    }
    /// `cancel` with a query. Without one it ends the finder.
    pub fn cancel(&mut self) -> bool {
        self.yanked = std::mem::take(&mut self.text);
        self.cursor = 0;
        !self.yanked.is_empty()
    }

    pub fn beginning_of_line(&mut self) {
        self.cursor = 0;
    }
    pub fn end_of_line(&mut self) {
        self.cursor = self.text.len();
    }
    pub fn backward_char(&mut self) {
        self.cursor = self.previous();
    }
    pub fn forward_char(&mut self) {
        self.cursor = self.following();
    }
    pub fn backward_word(&mut self) {
        self.cursor = self.word_start(self.word());
    }
    pub fn forward_word(&mut self) {
        self.cursor = self.word_end(self.word());
    }
    pub fn backward_subword(&mut self) {
        self.cursor = self.word_start(Word::Sub);
    }
    pub fn forward_subword(&mut self) {
        self.cursor = self.word_end(Word::Sub);
    }

    /// `delete-char`
    pub fn delete_char(&mut self) -> bool {
        let to = self.following();
        self.cut(self.cursor, to).is_some()
    }
    /// `backward-delete-char`
    pub fn backward_delete_char(&mut self) -> bool {
        self.cut(self.previous(), self.cursor).is_some()
    }
    /// `kill-line`: to the end
    pub fn kill_line(&mut self) -> bool {
        self.kill(self.cursor, self.text.len())
    }
    /// `unix-line-discard`: from the beginning
    pub fn unix_line_discard(&mut self) -> bool {
        self.kill(0, self.cursor)
    }
    /// `unix-word-rubout`: back to white space
    pub fn unix_word_rubout(&mut self) -> bool {
        let space = |c| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0c');
        let start = self.last_boundary(|a, b| space(a) && !space(b));
        self.kill(start, self.cursor)
    }
    pub fn kill_word(&mut self) -> bool {
        self.kill(self.cursor, self.word_end(self.word()))
    }
    pub fn backward_kill_word(&mut self) -> bool {
        self.kill(self.word_start(self.word()), self.cursor)
    }
    pub fn kill_subword(&mut self) -> bool {
        self.kill(self.cursor, self.word_end(Word::Sub))
    }
    pub fn backward_kill_subword(&mut self) -> bool {
        self.kill(self.word_start(Word::Sub), self.cursor)
    }

    /// What to show in `width` columns. Scrolls as fzf does: as little as it
    /// takes to have the cursor in view and, if there is that much, half the
    /// width before it.
    pub fn view(&mut self, width: usize) -> View<'_> {
        let width = width.max(1);
        let before = &self.text[..self.cursor];
        let (least, _) = text::fit_end(before, width);
        let context = before.chars().count().min(width) / 2;
        let most = before[least..].char_indices().nth(context).map_or(before.len(), |(at, _)| least + at);
        self.scroll = if text::width(&self.text) <= width { 0 } else { self.scroll.clamp(least, most) };
        // Not between a character and its marks
        let starts = text::clusters(before).map(|c| c.start).chain([before.len()]);
        self.scroll = starts.take_while(|&s| s <= self.scroll).last().unwrap_or(0);
        let before = &before[self.scroll..];
        let cursor = text::width(before);
        let after = &self.text[self.cursor..];
        let (len, _) = text::fit(after, width.saturating_sub(cursor));
        View { before, after: &after[..len], cursor }
    }

    /// Moves the cursor to the character shown in this column of the last
    /// `view`.
    pub fn click(&mut self, column: usize) {
        let (len, _) = text::fit(&self.text[self.scroll..], column);
        self.cursor = self.scroll + len;
    }

    fn previous(&self) -> usize {
        self.text[..self.cursor].char_indices().next_back().map_or(0, |(at, _)| at)
    }
    fn following(&self) -> usize {
        self.cursor + self.text[self.cursor..].chars().next().map_or(0, char::len_utf8)
    }

    fn cut(&mut self, from: usize, to: usize) -> Option<String> {
        if from >= to {
            return None;
        }
        let cut = self.text.drain(from..to).collect();
        self.cursor = from;
        Some(cut)
    }

    fn kill(&mut self, from: usize, to: usize) -> bool {
        match self.cut(from, to) {
            Some(text) => {
                self.yanked = text;
                true
            }
            None => false,
        }
    }

    fn word(&self) -> Word {
        if self.path_words { Word::Path } else { Word::Normal }
    }

    fn word_start(&self, word: Word) -> usize {
        self.last_boundary(|a, b| match word {
            Word::Normal => !is_word(a) && is_word(b),
            Word::Sub => is_hump(a, b) || !is_word(a) && is_word(b),
            Word::Path => a == '/' && b != '/',
        })
    }

    fn word_end(&self, word: Word) -> usize {
        let after = &self.text[self.cursor..];
        let boundary = |a, b| match word {
            Word::Normal => is_word(a) && !is_word(b),
            Word::Sub => is_hump(a, b) || is_word(a) && !is_word(b),
            Word::Path => a != '/' && b == '/',
        };
        let mut chars = after.char_indices().peekable();
        while let Some((_, a)) = chars.next() {
            if let Some(&(at, b)) = chars.peek()
                && boundary(a, b)
            {
                return self.cursor + at;
            }
        }
        self.text.len()
    }

    /// The last place before the cursor between two characters that satisfy
    /// `boundary`, or the beginning.
    ///
    /// fzf searches with a two-character pattern, whose matches do not
    /// overlap, so a boundary right after another one is passed over.
    fn last_boundary(&self, boundary: impl Fn(char, char) -> bool) -> usize {
        let mut last = 0;
        let mut previous = None;
        for (at, c) in self.text[..self.cursor].char_indices() {
            if previous.is_some_and(|p| boundary(p, c)) {
                last = at;
                previous = None;
            } else {
                previous = Some(c);
            }
        }
        last
    }
}

fn is_hump(a: char, b: char) -> bool {
    a.is_ascii_lowercase() && b.is_ascii_uppercase()
}

/// Unicode categories L and N, which are fzf's letters and digits.
fn is_word(c: char) -> bool {
    c.is_alphanumeric() && (c.is_ascii() || !is_mark(c as u32))
}

fn is_mark(c: u32) -> bool {
    let i = MARKS.partition_point(|&(_, end)| end < c);
    MARKS.get(i).is_some_and(|&(start, _)| start <= c)
}

/// What Rust counts as alphanumeric in addition: vowel signs, circled letters
/// and the like.
#[rustfmt::skip]
static MARKS: &[(u32, u32)] = &[
    (0x345, 0x345), (0x363, 0x36f), (0x5b0, 0x5bd), (0x5bf, 0x5bf), (0x5c1, 0x5c2), (0x5c4, 0x5c5),
    (0x5c7, 0x5c7), (0x610, 0x61a), (0x64b, 0x657), (0x659, 0x65f), (0x670, 0x670), (0x6d6, 0x6dc),
    (0x6e1, 0x6e4), (0x6e7, 0x6e8), (0x6ed, 0x6ed), (0x711, 0x711), (0x730, 0x73f), (0x7a6, 0x7b0),
    (0x816, 0x817), (0x81b, 0x823), (0x825, 0x827), (0x829, 0x82c), (0x897, 0x897), (0x8d4, 0x8df),
    (0x8e3, 0x8e9), (0x8f0, 0x903), (0x93a, 0x93b), (0x93e, 0x94c), (0x94e, 0x94f), (0x955, 0x957),
    (0x962, 0x963), (0x981, 0x983), (0x9be, 0x9c4), (0x9c7, 0x9c8), (0x9cb, 0x9cc), (0x9d7, 0x9d7),
    (0x9e2, 0x9e3), (0xa01, 0xa03), (0xa3e, 0xa42), (0xa47, 0xa48), (0xa4b, 0xa4c), (0xa51, 0xa51),
    (0xa70, 0xa71), (0xa75, 0xa75), (0xa81, 0xa83), (0xabe, 0xac5), (0xac7, 0xac9), (0xacb, 0xacc),
    (0xae2, 0xae3), (0xafa, 0xafc), (0xb01, 0xb03), (0xb3e, 0xb44), (0xb47, 0xb48), (0xb4b, 0xb4c),
    (0xb56, 0xb57), (0xb62, 0xb63), (0xb82, 0xb82), (0xbbe, 0xbc2), (0xbc6, 0xbc8), (0xbca, 0xbcc),
    (0xbd7, 0xbd7), (0xc00, 0xc04), (0xc3e, 0xc44), (0xc46, 0xc48), (0xc4a, 0xc4c), (0xc55, 0xc56),
    (0xc62, 0xc63), (0xc81, 0xc83), (0xcbe, 0xcc4), (0xcc6, 0xcc8), (0xcca, 0xccc), (0xcd5, 0xcd6),
    (0xce2, 0xce3), (0xcf3, 0xcf3), (0xd00, 0xd03), (0xd3e, 0xd44), (0xd46, 0xd48), (0xd4a, 0xd4c),
    (0xd57, 0xd57), (0xd62, 0xd63), (0xd81, 0xd83), (0xdcf, 0xdd4), (0xdd6, 0xdd6), (0xdd8, 0xddf),
    (0xdf2, 0xdf3), (0xe31, 0xe31), (0xe34, 0xe3a), (0xe4d, 0xe4d), (0xeb1, 0xeb1), (0xeb4, 0xeb9),
    (0xebb, 0xebc), (0xecd, 0xecd), (0xf71, 0xf83), (0xf8d, 0xf97), (0xf99, 0xfbc), (0x102b, 0x1036),
    (0x1038, 0x1038), (0x103b, 0x103e), (0x1056, 0x1059), (0x105e, 0x1060), (0x1062, 0x1064), (0x1067, 0x106d),
    (0x1071, 0x1074), (0x1082, 0x108d), (0x108f, 0x108f), (0x109a, 0x109d), (0x1712, 0x1713), (0x1732, 0x1733),
    (0x1752, 0x1753), (0x1772, 0x1773), (0x17b6, 0x17c8), (0x1885, 0x1886), (0x18a9, 0x18a9), (0x1920, 0x192b),
    (0x1930, 0x1938), (0x1a17, 0x1a1b), (0x1a55, 0x1a5e), (0x1a61, 0x1a74), (0x1abf, 0x1ac0), (0x1acc, 0x1ace),
    (0x1b00, 0x1b04), (0x1b35, 0x1b43), (0x1b80, 0x1b82), (0x1ba1, 0x1ba9), (0x1bac, 0x1bad), (0x1be7, 0x1bf1),
    (0x1c24, 0x1c36), (0x1dd3, 0x1df4), (0x24b6, 0x24e9), (0x2de0, 0x2dff), (0xa674, 0xa67b), (0xa69e, 0xa69f),
    (0xa802, 0xa802), (0xa80b, 0xa80b), (0xa823, 0xa827), (0xa880, 0xa881), (0xa8b4, 0xa8c3), (0xa8c5, 0xa8c5),
    (0xa8ff, 0xa8ff), (0xa926, 0xa92a), (0xa947, 0xa952), (0xa980, 0xa983), (0xa9b4, 0xa9bf), (0xa9e5, 0xa9e5),
    (0xaa29, 0xaa36), (0xaa43, 0xaa43), (0xaa4c, 0xaa4d), (0xaa7b, 0xaa7d), (0xaab0, 0xaab0), (0xaab2, 0xaab4),
    (0xaab7, 0xaab8), (0xaabe, 0xaabe), (0xaaeb, 0xaaef), (0xaaf5, 0xaaf5), (0xabe3, 0xabea), (0xfb1e, 0xfb1e),
    (0x10376, 0x1037a), (0x10a01, 0x10a03), (0x10a05, 0x10a06), (0x10a0c, 0x10a0f), (0x10d24, 0x10d27),
    (0x10d69, 0x10d69), (0x10eab, 0x10eac), (0x10efa, 0x10efc), (0x11000, 0x11002), (0x11038, 0x11045),
    (0x11073, 0x11074), (0x11080, 0x11082), (0x110b0, 0x110b8), (0x110c2, 0x110c2), (0x11100, 0x11102),
    (0x11127, 0x11132), (0x11145, 0x11146), (0x11180, 0x11182), (0x111b3, 0x111bf), (0x111ce, 0x111cf),
    (0x1122c, 0x11234), (0x11237, 0x11237), (0x1123e, 0x1123e), (0x11241, 0x11241), (0x112df, 0x112e8),
    (0x11300, 0x11303), (0x1133e, 0x11344), (0x11347, 0x11348), (0x1134b, 0x1134c), (0x11357, 0x11357),
    (0x11362, 0x11363), (0x113b8, 0x113c0), (0x113c2, 0x113c2), (0x113c5, 0x113c5), (0x113c7, 0x113ca),
    (0x113cc, 0x113cd), (0x11435, 0x11441), (0x11443, 0x11445), (0x114b0, 0x114c1), (0x115af, 0x115b5),
    (0x115b8, 0x115be), (0x115dc, 0x115dd), (0x11630, 0x1163e), (0x11640, 0x11640), (0x116ab, 0x116b5),
    (0x1171d, 0x1172a), (0x1182c, 0x11838), (0x11930, 0x11935), (0x11937, 0x11938), (0x1193b, 0x1193c),
    (0x11940, 0x11940), (0x11942, 0x11942), (0x119d1, 0x119d7), (0x119da, 0x119df), (0x119e4, 0x119e4),
    (0x11a01, 0x11a0a), (0x11a35, 0x11a39), (0x11a3b, 0x11a3e), (0x11a51, 0x11a5b), (0x11a8a, 0x11a97),
    (0x11b60, 0x11b67), (0x11c2f, 0x11c36), (0x11c38, 0x11c3e), (0x11c92, 0x11ca7), (0x11ca9, 0x11cb6),
    (0x11d31, 0x11d36), (0x11d3a, 0x11d3a), (0x11d3c, 0x11d3d), (0x11d3f, 0x11d41), (0x11d43, 0x11d43),
    (0x11d47, 0x11d47), (0x11d8a, 0x11d8e), (0x11d90, 0x11d91), (0x11d93, 0x11d96), (0x11ef3, 0x11ef6),
    (0x11f00, 0x11f01), (0x11f03, 0x11f03), (0x11f34, 0x11f3a), (0x11f3e, 0x11f40), (0x1611e, 0x1612e),
    (0x16f4f, 0x16f4f), (0x16f51, 0x16f87), (0x16f8f, 0x16f92), (0x16ff0, 0x16ff1), (0x1bc9e, 0x1bc9e),
    (0x1e000, 0x1e006), (0x1e008, 0x1e018), (0x1e01b, 0x1e021), (0x1e023, 0x1e024), (0x1e026, 0x1e02a),
    (0x1e08f, 0x1e08f), (0x1e6e3, 0x1e6e3), (0x1e6e6, 0x1e6e6), (0x1e6ee, 0x1e6ef), (0x1e6f5, 0x1e6f5),
    (0x1e947, 0x1e947), (0x1f130, 0x1f149), (0x1f150, 0x1f169), (0x1f170, 0x1f189),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `f` on a line with the cursor at `|` and shows the result likewise.
    fn edit(line: &str, f: impl FnOnce(&mut LineEditor)) -> String {
        edit_with(line, false, f).0
    }
    fn edit_with(line: &str, path_words: bool, f: impl FnOnce(&mut LineEditor)) -> (String, String) {
        let at = line.find('|').unwrap();
        let mut l = LineEditor::new(&line.replace('|', ""), path_words);
        l.cursor = at;
        f(&mut l);
        let mut text = l.text.clone();
        text.insert(l.cursor, '|');
        (text, l.yanked)
    }

    #[test]
    fn moves_by_character() {
        assert_eq!(edit("한글|", |l| l.backward_char()), "한|글");
        assert_eq!(edit("|한글", |l| l.backward_char()), "|한글");
        assert_eq!(edit("|한글", |l| l.forward_char()), "한|글");
        assert_eq!(edit("한글|", |l| l.forward_char()), "한글|");
        assert_eq!(edit("ab|c", |l| l.beginning_of_line()), "|abc");
        assert_eq!(edit("ab|c", |l| l.end_of_line()), "abc|");
    }

    #[test]
    fn moves_by_word() {
        let back = |s: &str| edit(s, |l| l.backward_word());
        assert_eq!(back("foo bar-baz|"), "foo bar-|baz");
        assert_eq!(back("foo bar-|baz"), "foo |bar-baz");
        assert_eq!(back("foo |bar"), "|foo bar");
        assert_eq!(back("foo   |"), "|foo   ");
        assert_eq!(back("한글 été1|"), "한글 |été1");
        let forward = |s: &str| edit(s, |l| l.forward_word());
        assert_eq!(forward("|foo bar"), "foo| bar");
        assert_eq!(forward("foo| bar"), "foo bar|");
        assert_eq!(forward("|  - "), "  - |");
        assert_eq!(forward("foo|"), "foo|");
    }

    #[test]
    fn moves_by_subword() {
        let back = |s: &str| edit(s, |l| l.backward_subword());
        assert_eq!(back("fooBarBaz|"), "fooBar|Baz");
        assert_eq!(back("fooBar|Baz"), "foo|BarBaz");
        assert_eq!(back("FOO bar|"), "FOO |bar");
        // The boundary before B overlaps the one before a.
        assert_eq!(back("x aB|"), "x |aB");
        let forward = |s: &str| edit(s, |l| l.forward_subword());
        assert_eq!(forward("|fooBar baz"), "foo|Bar baz");
        assert_eq!(forward("foo|Bar baz"), "fooBar| baz");
    }

    #[test]
    fn moves_by_path_component() {
        let run = |s: &str, f: fn(&mut LineEditor)| edit_with(s, true, f).0;
        assert_eq!(run("/usr/local-x/|", |l| l.backward_word()), "/usr/|local-x/");
        assert_eq!(run("/usr/lo|cal", |l| l.backward_word()), "/usr/|local");
        assert_eq!(run("|/usr/local", |l| l.forward_word()), "/usr|/local");
        // Subwords stay what they were.
        assert_eq!(run("/usr/local-x|", |l| l.backward_subword()), "/usr/local-|x");
    }

    #[test]
    fn kills_and_yanks() {
        let run = |s: &str, f: fn(&mut LineEditor) -> bool| edit_with(s, false, |l| _ = f(l));
        let two = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(run("foo b|ar", |l| l.kill_line()), two("foo b|", "ar"));
        assert_eq!(run("foo b|ar", |l| l.unix_line_discard()), two("|ar", "foo b"));
        assert_eq!(run("a foo-bar|x", |l| l.unix_word_rubout()), two("a |x", "foo-bar"));
        assert_eq!(run("a b  |x", |l| l.unix_word_rubout()), two("a |x", "b  "));
        assert_eq!(run("a foo-bar|x", |l| l.backward_kill_word()), two("a foo-|x", "bar"));
        assert_eq!(run("a |foo-bar", |l| l.kill_word()), two("a |-bar", "foo"));
        assert_eq!(run("fooBar|", |l| l.backward_kill_subword()), two("foo|", "Bar"));
        assert_eq!(run("|fooBar", |l| l.kill_subword()), two("|Bar", "foo"));
        // Nothing to kill leaves the last kill alone.
        assert_eq!(run("a|b", |l| l.kill_line() && { l.end_of_line(); l.kill_line() }), two("a|", "b"));
        assert_eq!(run("a|b", |l| l.cancel() && l.yank() && l.yank()), two("abab|", "ab"));
        // Deleting single characters does not count as killing.
        assert_eq!(run("a|bc", |l| l.delete_char()), two("a|c", ""));
        assert_eq!(run("한글|c", |l| l.backward_delete_char()), two("한|c", ""));
    }

    #[test]
    fn reports_changes() {
        let mut l = LineEditor::new("", false);
        assert!(!l.backward_delete_char() && !l.delete_char() && !l.kill_word() && !l.yank() && !l.clear());
        assert!(l.insert("a\tb") && l.set("ab") && !l.set("ab") && l.clear());
    }

    #[test]
    fn pasted_text_stays_on_one_line() {
        let mut l = LineEditor::new("", false);
        l.paste("foo\r\nbar\tbaz\x1b[31m\x07\r");
        assert_eq!(l.as_str(), "foo bar baz[31m");
    }

    #[test]
    fn length_is_limited() {
        let mut l = LineEditor::new("ab", false);
        l.backward_char();
        l.paste(&"한".repeat(5000));
        assert_eq!(l.as_str().chars().count(), MAX_CHARS);
        assert_eq!(l.cursor(), l.as_str().len());
    }

    #[test]
    fn letters_and_digits_only() {
        for c in "aZ0é한٣Ⅷ½ª".chars() {
            assert!(is_word(c), "{c}");
        }
        for c in "_-/ .\u{301}\u{93f}ⓐ\u{903}€".chars() {
            assert!(!is_word(c), "{c}");
        }
        assert!(MARKS.windows(2).all(|w| w[0].1 < w[1].0));
    }

    #[test]
    fn view_follows_the_cursor() {
        let mut l = LineEditor::new("0123456789abcdef", false);
        let show = |l: &mut LineEditor, w| {
            let v = l.view(w);
            assert_eq!(text::width(v.before), v.cursor);
            assert!(v.cursor + text::width(v.after) <= w);
            format!("{}|{}", v.before, v.after)
        };
        assert_eq!(show(&mut l, 100), "0123456789abcdef|");
        assert_eq!(show(&mut l, 8), "89abcdef|");
        l.backward_char();
        assert_eq!(show(&mut l, 8), "89abcde|f");
        for _ in 0..3 {
            l.backward_char();
        }
        assert_eq!(show(&mut l, 8), "89ab|cdef");
        l.backward_char();
        assert_eq!(show(&mut l, 8), "789a|bcde");
        l.click(6);
        assert_eq!(show(&mut l, 8), "789abc|de");
        l.beginning_of_line();
        assert_eq!(show(&mut l, 8), "|01234567");
        l.end_of_line();
        l.view(8);
        l.set("0123456");
        assert_eq!(show(&mut l, 8), "0123456|");
        l.set("日本語日本語");
        assert_eq!(show(&mut l, 5), "本語|");
        l.set("e\u{301}e\u{301}e\u{301}");
        assert_eq!(show(&mut l, 2), "e\u{301}e\u{301}|");
        assert_eq!(show(&mut l, 1), "e\u{301}|");
        l.set("日");
        assert_eq!(show(&mut l, 1), "|");
        l.clear();
        assert_eq!(show(&mut l, 5), "|");
    }
}
