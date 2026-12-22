//! `{}`, `{q}`, `{+2..}` and the like in commands. Ported from fzf's
//! terminal.go.
use crate::exec::{Shell, TempFile};
use fzr_matcher::fields::{Delimiter, Range, join, parse_ranges};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Set {
    Current,
    Selected,
    Matched,
}

#[derive(Clone, Debug, PartialEq)]
enum What {
    Whole,
    Number,
    Fields(Vec<Range>),
}

#[derive(Clone, Debug, PartialEq)]
enum Piece {
    Text(String),
    Query,
    QueryFields { ranges: Vec<Range>, keep_space: bool },
    Action,
    Prompt,
    Items { set: Set, what: What, file: bool, raw: bool, keep_space: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Command(Vec<Piece>);

/// What a command depends on, and so when a preview has to run again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    /// Any placeholder at all.
    pub slot: bool,
    pub selected: bool,
    pub matched: bool,
    /// The query, or something else that does not come from an item.
    pub query: bool,
}

/// An item, or its absence, which still counts as one empty word.
#[derive(Clone, Debug, Default)]
pub struct Item<'a> {
    pub index: Option<u32>,
    pub text: Cow<'a, [u8]>,
}

pub struct Context<'a> {
    pub query: &'a str,
    pub action: &'a str,
    pub prompt: &'a str,
    pub delimiter: &'a Delimiter,
    pub shell: &'a Shell,
    /// Ends each line of a `{f}` file.
    pub separator: u8,
    pub current: Vec<Item<'a>>,
    pub selected: Vec<Item<'a>>,
    pub matched: Vec<Item<'a>>,
}

/// Length of the placeholder at the start of `s`, which begins with `{`. Follows
/// `{[+*sfr]*[0-9,-.]*}|{q(?::s?[0-9,-.]+)?}|{fzf:(?:query|action|prompt)}|{[+*]?f?nf?}`.
fn placeholder_len(s: &str) -> Option<usize> {
    let inner = &s[1..s.find('}')?];
    let range = |b: u8| b.is_ascii_digit() || matches!(b, b',' | b'-' | b'.');
    let fields = |s: &str| s.bytes().all(range);
    let items = fields(inner.trim_start_matches(['+', '*', 's', 'f', 'r']));
    let query = inner == "q"
        || inner.strip_prefix("q:").is_some_and(|r| {
            let r = r.strip_prefix('s').unwrap_or(r);
            !r.is_empty() && fields(r)
        });
    let named = matches!(inner, "fzf:query" | "fzf:action" | "fzf:prompt");
    let number = matches!(inner.strip_prefix(['+', '*']).unwrap_or(inner), "n" | "fn" | "nf" | "fnf");
    (items || query || named || number).then_some(inner.len() + 2)
}

fn parse_piece(inner: &str) -> Piece {
    match inner {
        "fzf:query" => return Piece::Query,
        "fzf:action" => return Piece::Action,
        "fzf:prompt" => return Piece::Prompt,
        _ => {}
    }
    let has = |flag: char| inner.contains(flag);
    let rest = inner.trim_matches(|c: char| "+*sfrn".contains(c));
    if rest == "q" {
        return Piece::Query;
    }
    let keep_space = has('s');
    if let Some(ranges) = rest.strip_prefix("q:") {
        let ranges = ranges.trim_start_matches('s');
        return match parse_ranges(ranges) {
            Ok(ranges) => Piece::QueryFields { ranges, keep_space },
            Err(_) => Piece::Text(format!("{{q:{ranges}}}")),
        };
    }
    let what = if has('n') {
        What::Number
    } else if rest.is_empty() {
        What::Whole
    } else {
        match parse_ranges(rest) {
            Ok(ranges) => What::Fields(ranges),
            Err(_) => return Piece::Text(format!("{{{rest}}}")),
        }
    };
    let set = if has('*') {
        Set::Matched
    } else if has('+') {
        Set::Selected
    } else {
        Set::Current
    };
    Piece::Items { set, what, file: has('f'), raw: has('r'), keep_space }
}

impl Command {
    pub fn parse(template: &str) -> Command {
        let mut pieces = Vec::new();
        let mut text = String::new();
        let mut rest = template;
        while let Some(open) = rest.find('{') {
            let Some(len) = placeholder_len(&rest[open..]) else {
                text.push_str(&rest[..open + 1]);
                rest = &rest[open + 1..];
                continue;
            };
            let found = &rest[open..open + len];
            // A backslash keeps the placeholder from being replaced.
            if let Some(before) = rest[..open].strip_suffix('\\') {
                text.push_str(before);
                text.push_str(found);
            } else {
                text.push_str(&rest[..open]);
                match parse_piece(&found[1..len - 1]) {
                    Piece::Text(s) => text.push_str(&s),
                    piece => {
                        if !text.is_empty() {
                            pieces.push(Piece::Text(std::mem::take(&mut text)));
                        }
                        pieces.push(piece);
                    }
                }
            }
            rest = &rest[open + len..];
        }
        text.push_str(rest);
        if !text.is_empty() {
            pieces.push(Piece::Text(text));
        }
        Command(pieces)
    }

    pub fn needs(&self) -> Needs {
        let mut n = Needs::default();
        for piece in &self.0 {
            n.slot |= !matches!(piece, Piece::Text(_));
            match piece {
                Piece::Text(_) => {}
                Piece::Items { set, .. } => {
                    n.selected |= *set == Set::Selected;
                    n.matched |= *set == Set::Matched;
                }
                _ => n.query = true,
            }
        }
        n
    }

    /// The command line, and the files it refers to. They have to outlive it.
    pub fn render(&self, c: &Context, all_selected: bool) -> (Vec<u8>, Vec<TempFile>) {
        let mut out = Vec::new();
        let mut files = Vec::new();
        for piece in &self.0 {
            match piece {
                Piece::Text(s) => out.extend_from_slice(s.as_bytes()),
                Piece::Query => c.shell.quote(c.query.as_bytes(), &mut out),
                Piece::Prompt => c.shell.quote(c.prompt.as_bytes(), &mut out),
                Piece::Action => out.extend_from_slice(c.action.as_bytes()),
                Piece::QueryFields { ranges, keep_space } => {
                    let mut word = Vec::new();
                    join(c.query.as_bytes(), &Delimiter::Awk, ranges, &mut word);
                    c.shell.quote(if *keep_space { &word } else { trim(&word) }, &mut out);
                }
                Piece::Items { set, what, file, raw, keep_space } => {
                    let items = match set {
                        Set::Matched => &c.matched,
                        Set::Selected => &c.selected,
                        Set::Current if all_selected => &c.selected,
                        Set::Current => &c.current,
                    };
                    let bare = *file || *raw;
                    let mut content = Vec::new();
                    let to = if *file { &mut content } else { &mut out };
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 && !*file {
                            to.push(b' ');
                        }
                        put(item, what, *keep_space, bare, c, to);
                        if *file {
                            to.push(c.separator);
                        }
                    }
                    if *file {
                        if items.is_empty() {
                            content.push(c.separator);
                        }
                        // As in fzf, a file that cannot be written leaves a gap.
                        if let Ok(f) = TempFile::with(&content) {
                            out.extend_from_slice(f.path());
                            files.push(f);
                        }
                    }
                }
            }
        }
        (out, files)
    }
}

fn put(item: &Item, what: &What, keep_space: bool, bare: bool, c: &Context, out: &mut Vec<u8>) {
    let mut word = Vec::new();
    let text = match what {
        What::Number => {
            let n = item.index.map_or("''".into(), |n| n.to_string());
            out.extend_from_slice(n.as_bytes());
            return;
        }
        What::Whole => &item.text[..],
        What::Fields(ranges) => {
            join(&item.text, c.delimiter, ranges, &mut word);
            // Blanks go below, unless they are to be kept.
            let text = match c.delimiter {
                Delimiter::Awk => &word[..],
                d => d.strip(&word),
            };
            if keep_space { text } else { trim(text) }
        }
    };
    if bare {
        out.extend_from_slice(text);
    } else {
        c.shell.quote(text, out);
    }
}

fn trim(word: &[u8]) -> &[u8] {
    std::str::from_utf8(word).map_or(word.trim_ascii(), |s| s.trim().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(index: u32, text: &str) -> Item<'static> {
        Item { index: Some(index), text: Cow::Owned(text.as_bytes().to_vec()) }
    }

    fn render_with(template: &str, delimiter: &str, plus: bool) -> String {
        let delimiter = if delimiter.is_empty() { Delimiter::Awk } else { Delimiter::parse(delimiter) };
        let c = Context {
            query: "  query's  words ",
            action: "up",
            prompt: "> ",
            delimiter: &delimiter,
            shell: &Shell::new("sh -c"),
            separator: b'\n',
            current: vec![item(3, " foo'bar  baz ")],
            selected: vec![item(1, "a,b"), item(5, "c,d ,")],
            matched: vec![item(1, "x"), item(2, "y"), item(3, "z")],
        };
        let (out, files) = Command::parse(template).render(&c, plus);
        let mut out = String::from_utf8(out).unwrap();
        for f in files {
            let path = String::from_utf8(f.path().to_vec()).unwrap();
            out = out.replace(&path, &format!("<{}>", std::fs::read_to_string(&path).unwrap()));
        }
        out
    }
    fn render(template: &str) -> String {
        render_with(template, "", false)
    }

    #[test]
    fn whole_items() {
        assert_eq!(render("echo {} x"), r"echo ' foo'\''bar  baz ' x");
        assert_eq!(render("{r}"), " foo'bar  baz ");
        assert_eq!(render("{+}"), "'a,b' 'c,d ,'");
        assert_eq!(render("{*}"), "'x' 'y' 'z'");
        assert_eq!(render_with("{}", "", true), "'a,b' 'c,d ,'");
        assert_eq!(render("{n} {+n} {*n}"), "3 1 5 1 2 3");
    }

    #[test]
    fn fields() {
        assert_eq!(render("{1}|{2}|{-1}|{3}"), r"'foo'\''bar'|'baz'|'baz'|''");
        assert_eq!(render("{s1}"), r"'foo'\''bar  '");
        assert_eq!(render("{1..}"), r"'foo'\''bar  baz'");
        assert_eq!(render_with("{+2} {+s2} {+1,2}", ",", false), "'b' 'd' 'b' 'd ' 'a,b' 'c,d'");
        assert_eq!(render_with("{+r1}", ",", false), "a c");
    }

    #[test]
    fn query_action_prompt() {
        assert_eq!(render("{q}"), r"'  query'\''s  words '");
        assert_eq!(render("{fzf:query}{fzf:action}{fzf:prompt}"), r"'  query'\''s  words 'up'> '");
        assert_eq!(render("{q:1} {q:2} {q:s1} {q:-1}"), r"'query'\''s' 'words' 'query'\''s  ' 'words'");
    }

    #[test]
    fn files() {
        assert_eq!(render("cat {+f}"), "cat <a,b\nc,d ,\n>");
        assert_eq!(render("cat {*nf} {f}"), "cat <1\n2\n3\n> < foo'bar  baz \n>");
        assert_eq!(render_with("{+f1}", ",", false), "<a\nc\n>");
    }

    #[test]
    fn what_is_left_alone() {
        for s in ["{x}", "{ }", "{", "}", "a{b}c", "${VAR}", "{q:}", "{fzf:foo}", "{{x}}", "awk '{print}'"] {
            assert_eq!(render(s), s);
        }
        assert_eq!(render(r"\{} \{q} \{+1}"), "{} {q} {+1}");
        assert_eq!(render("{0}"), "{0}");
        assert_eq!(render("{{n}}"), "{3}");
    }

    #[test]
    fn needs() {
        let n = |s: &str| {
            let n = Command::parse(s).needs();
            (n.slot, n.selected, n.matched, n.query)
        };
        assert_eq!(n("date"), (false, false, false, false));
        assert_eq!(n("{1}"), (true, false, false, false));
        assert_eq!(n("{+1} {q:1}"), (true, true, false, true));
        assert_eq!(n(r"\{+} {*}"), (true, false, true, false));
        assert_eq!(n("{fzf:action}"), (true, false, false, true));
    }

    #[test]
    fn a_missing_item_is_an_empty_word() {
        let c = Context {
            query: "",
            action: "",
            prompt: "",
            delimiter: &Delimiter::Awk,
            shell: &Shell::new("sh -c"),
            separator: 0,
            current: vec![Item::default()],
            selected: vec![],
            matched: vec![],
        };
        assert_eq!(Command::parse("{} {n} {+}.").render(&c, false).0, b"'' '' .");
    }
}
