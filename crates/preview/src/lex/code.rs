//! The lexer for programming languages, driven by a table per language.
use super::{Ctx, Paint, ahead, char_len, escape_len, hash, is_word, number_len, run};
use crate::theme::Class;
use memchr::memmem;
use std::sync::OnceLock;

/// A programming language. `words` holds groups separated by `|`: keywords,
/// keywords that introduce a function name, keywords that introduce a type
/// name, types, constants, built-in functions.
pub(crate) struct Code {
    pub words: &'static str,
    pub rules: &'static [Rule],
    /// Prefixes a string literal may have. An `r` in one turns escapes off
    /// and an `f` turns `{}` interpolation on.
    pub prefixes: &'static str,
    /// Bytes besides letters, digits and `_` that names may contain.
    pub ident: &'static str,
    pub flags: u32,
}

/// Case does not matter for `words`, which are in lower case.
pub(crate) const NOCASE: u32 = 1;
/// Capitalised names are types.
pub(crate) const CAPS: u32 = 1 << 1;
/// Names in capitals are constants.
pub(crate) const UPPER: u32 = 1 << 2;
/// A name before `(` is a function.
pub(crate) const CALLS: u32 = 1 << 3;
/// `name!(..)` is a macro and `#[..]` an attribute; raw strings are `r#".."#`.
pub(crate) const RUST: u32 = 1 << 4;
/// `@name` is a decorator, annotation or compiler directive.
pub(crate) const AT: u32 = 1 << 5;
/// `#name` at the start of a line is a directive.
pub(crate) const PREPROC: u32 = 1 << 6;
/// `$name` and `${name}` are variables.
pub(crate) const DOLLAR: u32 = 1 << 7;
/// `q()`, `m//`, `s///` and their relatives exist.
pub(crate) const QUOTES: u32 = 1 << 8;
/// `:name` is a symbol.
pub(crate) const SYMBOLS: u32 = 1 << 9;
/// `/../` is a regular expression where a value may start.
pub(crate) const REGEX: u32 = 1 << 10;
/// `<<NAME` or `<<<NAME` starts a here-document.
pub(crate) const HEREDOC: u32 = 1 << 11;
/// `%w[..]` and its relatives exist.
pub(crate) const PERCENT: u32 = 1 << 12;
/// `~r/../` and its relatives exist.
pub(crate) const SIGILS: u32 = 1 << 13;
/// The name after `(` is a function.
pub(crate) const LISP: u32 = 1 << 14;
/// The first name of a line is a label or an instruction.
pub(crate) const ASM: u32 = 1 << 15;
/// Raw strings are `R"tag(..)tag"`.
pub(crate) const CPP_RAW: u32 = 1 << 16;
/// Long strings are `[==[..]==]`, and comments may use them.
pub(crate) const LUA: u32 = 1 << 17;
/// Raw strings are `#".."#`.
pub(crate) const HASH_RAW: u32 = 1 << 18;
/// Names ending in `_t` are types.
pub(crate) const TYPE_T: u32 = 1 << 19;
/// A name at the very start of a line is being defined.
pub(crate) const FIRST: u32 = 1 << 20;
/// `#[..]` is an attribute, though `#` starts a comment.
pub(crate) const HASH_ATTR: u32 = 1 << 21;
/// `@name` is a variable.
pub(crate) const AT_VARS: u32 = 1 << 22;
/// `%name` is a variable.
pub(crate) const PERCENT_VARS: u32 = 1 << 23;
/// `-name` is an option, and names with a hyphen are commands.
pub(crate) const OPTIONS: u32 = 1 << 25;
/// A backquote before a name makes a directive, and `8'hFF` is a number.
pub(crate) const TICKS: u32 = 1 << 24;

/// `match` and `case` are keywords only at the head of a block.
pub(crate) const SOFT: u32 = 1 << 26;
/// Code in `${..}` within backquotes may run over lines and hold more of its
/// kind.
pub(crate) const TEMPLATES: u32 = 1 << 27;

/// A comment or string form. Rules are tried in order, so longer openings
/// come first.
#[derive(Clone, Copy)]
pub(crate) struct Rule {
    open: &'static str,
    /// Empty: runs to the end of the line.
    close: &'static str,
    class: Class,
    how: u32,
}

/// May run over several lines.
const MULTI: u32 = 1;
const NESTS: u32 = 1 << 1;
/// Has backslash escapes. Without `MULTI`, one at the end of the line
/// continues the string on the next.
const ESCAPES: u32 = 1 << 2;
/// A doubled closing quote stands for itself.
const DOUBLED: u32 = 1 << 3;
/// These inside are interpolated: `${..}`, `#{..}`, `{..}`, `\(..)`, and
/// `$name` and `$(..)`.
const DOLLARS: u32 = 1 << 4;
const HASHES: u32 = 1 << 5;
const BRACES: u32 = 1 << 6;
const SLASHES: u32 = 1 << 14;
const NAMES: u32 = 1 << 15;
/// Only at the very start of a line, or as its first text.
const COLUMN0: u32 = 1 << 7;
const FIRST_TEXT: u32 = 1 << 8;
/// Not right after a name or a value.
const APART: u32 = 1 << 9;
/// Must be followed by a blank or the end of the line.
const GAP: u32 = 1 << 10;
/// Must close on the same line, or it is no string at all.
const CLOSED: u32 = 1 << 11;
/// Must hold exactly one character or escape.
const CHAR: u32 = 1 << 12;
/// Nix: `'''`, `''$` and `''\` are escapes in a `''` string.
const NIX: u32 = 1 << 13;

impl Rule {
    const fn new(open: &'static str, close: &'static str, class: Class, how: u32) -> Self {
        Rule { open, close, class, how }
    }
    const fn with(self, how: u32) -> Self {
        Rule { how: self.how | how, ..self }
    }
    /// Comment to the end of the line.
    pub const fn line(open: &'static str) -> Self {
        Rule::new(open, "", Class::Comment, 0)
    }
    pub const fn block(open: &'static str, close: &'static str) -> Self {
        Rule::new(open, close, Class::Comment, MULTI)
    }
    /// A string with backslash escapes on one line.
    pub const fn str(quote: &'static str) -> Self {
        Rule::new(quote, quote, Class::String, ESCAPES)
    }
    /// A string with backslash escapes over any number of lines.
    pub const fn text(quote: &'static str) -> Self {
        Rule::new(quote, quote, Class::String, ESCAPES | MULTI)
    }
    /// A string without escapes over any number of lines.
    pub const fn raw(open: &'static str, close: &'static str) -> Self {
        Rule::new(open, close, Class::String, MULTI)
    }
    /// A character literal; anything else after the quote leaves it alone.
    pub const fn char() -> Self {
        Rule::new("'", "'", Class::String, CHAR | ESCAPES)
    }
    /// A string without escapes on one line.
    pub const fn raw_line(quote: &'static str) -> Self {
        Rule::new(quote, quote, Class::String, 0)
    }
    /// A string with escapes on one line whose ends differ.
    pub const fn str_from(open: &'static str, close: &'static str) -> Self {
        Rule::new(open, close, Class::String, ESCAPES)
    }
    /// Something between two marks on one line, if both are there.
    pub const fn between(open: &'static str, close: &'static str, class: Class) -> Self {
        Rule::new(open, close, class, CLOSED)
    }
    pub const fn of(self, class: Class) -> Self {
        Rule { class, ..self }
    }
    pub const fn nests(self) -> Self {
        self.with(NESTS)
    }
    pub const fn doubled(self) -> Self {
        Rule { how: (self.how & !ESCAPES) | DOUBLED, ..self }
    }
    pub const fn dollars(self) -> Self {
        self.with(DOLLARS)
    }
    /// Also interpolates `$name` and `$(..)`.
    pub const fn names(self) -> Self {
        self.with(DOLLARS | NAMES)
    }
    pub const fn slashes(self) -> Self {
        self.with(SLASHES)
    }
    pub const fn hashes(self) -> Self {
        self.with(HASHES)
    }
    pub const fn braces(self) -> Self {
        self.with(BRACES)
    }
    pub const fn column0(self) -> Self {
        self.with(COLUMN0)
    }
    pub const fn first(self) -> Self {
        self.with(FIRST_TEXT)
    }
    pub const fn apart(self) -> Self {
        self.with(APART)
    }
    pub const fn gap(self) -> Self {
        self.with(GAP)
    }
    pub const fn closed(self) -> Self {
        self.with(CLOSED)
    }
    pub const fn nix(self) -> Self {
        self.with(NIX)
    }
}

// `Ctx::kind` is a rule's index plus one, or one of these.
/// `"` and `Ctx::n` hashes end it.
const HASHED: u8 = 200;
/// `)`, a delimiter with hash `Ctx::tag`, and `"` end it.
const CPP: u8 = 201;
/// `]`, `Ctx::n` equals signs and `]` end it.
const LONG: u8 = 202;
const LONG_COMMENT: u8 = 203;
/// A line whose first word has hash `Ctx::tag` ends it.
const HERE: u8 = 204;
/// The byte `Ctx::tag` ends it, after `Ctx::n` more of them.
const DELIMITED: u8 = 205;

/// Code within `${..}`, nothing special.
const INSERT: u8 = 206;

// With `TEMPLATES`, `Ctx::n` and `Ctx::tag` hold `Lexer::inserts` and
// `Lexer::braces` instead.
/// `Lexer::braces` has room for no more.
const MAX_INSERTS: u8 = 4;

// Flags in `Ctx::n` for the rules that make strings.
const RAW: u8 = 1;
const FORMAT: u8 = 2;

const SPACE: u8 = 1;
const START: u8 = 2;
const PART: u8 = 4;
const DIGIT: u8 = 8;
const RULE: u8 = 16;
const SIGN: u8 = 32;

/// A table made ready for lookups, once per language, when first needed.
pub(crate) struct Compiled {
    bytes: [u8; 256],
    /// For each first byte, the lengths that words starting with it have.
    lengths: [u32; 256],
    slots: Vec<Option<(&'static [u8], Word)>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Word {
    Keyword,
    Function,
    TypeName,
    Type,
    Constant,
    Builtin,
}

impl Compiled {
    pub fn new(code: &Code) -> Self {
        let mut bytes = [0u8; 256];
        for b in 0..=255u8 {
            let i = b as usize;
            if b.is_ascii_whitespace() {
                bytes[i] |= SPACE;
            }
            if b.is_ascii_digit() {
                bytes[i] |= DIGIT | PART;
            } else if is_word(b) {
                bytes[i] |= START | PART;
            }
        }
        for b in code.ident.bytes() {
            bytes[b as usize] |= PART;
            // Most of these may only continue a name.
            if matches!(b, b'$' | b'.') || code.flags & LISP != 0 {
                bytes[b as usize] |= START;
            }
        }
        for r in code.rules {
            bytes[r.open.as_bytes()[0] as usize] |= RULE;
        }
        let mut sign = |on: u32, list: &str| {
            if code.flags & on != 0 {
                list.bytes().for_each(|b| bytes[b as usize] |= SIGN);
            }
        };
        sign(RUST, "#'");
        sign(HASH_ATTR | PREPROC | HASH_RAW, "#");
        sign(AT, "@");
        sign(DOLLAR, "$");
        sign(AT_VARS, "@");
        sign(PERCENT_VARS, "%");
        sign(TICKS, "`");
        sign(OPTIONS, "-");
        sign(SYMBOLS, ":");
        sign(REGEX, "/");
        sign(HEREDOC, "<");
        sign(PERCENT, "%?");
        sign(SIGILS, "~");
        sign(LUA, "[-");
        sign(ASM, ".%$");
        sign(LISP, "\\#");

        let count = code.words.split_ascii_whitespace().count();
        let mut slots = vec![None; (count * 2).next_power_of_two().max(2)];
        let mut lengths = [0; 256];
        let kinds =
            [Word::Keyword, Word::Function, Word::TypeName, Word::Type, Word::Constant, Word::Builtin];
        for (group, kind) in code.words.split('|').zip(kinds) {
            for word in group.split_ascii_whitespace() {
                let word = word.as_bytes();
                lengths[word[0] as usize] |= 1 << word.len().min(31);
                let mut at = hash(word) as usize;
                while slots[at & (slots.len() - 1)].is_some() {
                    at += 1;
                }
                let mask = slots.len() - 1;
                slots[at & mask] = Some((word, kind));
            }
        }
        Compiled { bytes, lengths, slots }
    }

    fn word(&self, w: &[u8], nocase: bool) -> Option<Word> {
        let first = if nocase { w[0].to_ascii_lowercase() } else { w[0] };
        if self.lengths[first as usize] >> w.len().min(31) & 1 == 0 {
            return None;
        }
        let mut lower = [0; 32];
        let w = if nocase {
            let lower = lower.get_mut(..w.len())?;
            lower.copy_from_slice(w);
            lower.make_ascii_lowercase();
            lower
        } else {
            w
        };
        let mask = self.slots.len() - 1;
        let mut at = hash(w) as usize;
        while let Some((word, kind)) = self.slots[at & mask] {
            if word == w {
                return Some(kind);
            }
            at += 1;
        }
        None
    }
}

/// What came before, as far as it changes what comes next.
#[derive(Clone, Copy, PartialEq)]
enum Prev {
    /// An operator or nothing: a value may start here.
    Open,
    /// A name, literal or closing bracket.
    Value,
    /// A dot: the next name is a member, even if it reads like a keyword.
    Dot,
    /// `fn` and the like.
    Function,
    /// `struct` and the like.
    TypeName,
}

/// A `Code` with room for its compiled form.
pub(crate) struct Table {
    code: Code,
    compiled: OnceLock<Compiled>,
}

impl Table {
    pub const fn new(code: Code) -> Self {
        Table { code, compiled: OnceLock::new() }
    }
}

pub(crate) fn line(table: &'static Table, s: &[u8], ctx: &mut Ctx, p: &mut Paint) {
    let code = &table.code;
    let table = table.compiled.get_or_init(|| Compiled::new(code));
    Lexer { code, table, s, ctx, p, misses: 0, inserts: 0, braces: 0 }.run();
}

struct Lexer<'a, 'p> {
    code: &'static Code,
    table: &'static Compiled,
    s: &'a [u8],
    ctx: &'a mut Ctx,
    p: &'a mut Paint<'p>,
    /// Slashes on this line that turned out to open no regular expression.
    misses: usize,
    /// How many `${` around this place are still open.
    inserts: u8,
    /// A byte for each of them, the innermost lowest: open braces inside.
    braces: u32,
}

/// Regular expressions can be long, so each search for the end of one goes to
/// the end of the line. After this many in vain, slashes are just slashes.
const MISSES: usize = 32;

impl Lexer<'_, '_> {
    fn has(&self, flag: u32) -> bool {
        self.code.flags & flag != 0
    }

    fn at(&self, i: usize) -> u8 {
        self.s.get(i).copied().unwrap_or(0)
    }

    /// Whether names may contain `b` in this language: `Foo::bar`, `a.b`.
    fn name_byte(&self, b: u8) -> bool {
        self.part(b) || b == b':' && self.has(QUOTES)
    }

    fn part(&self, b: u8) -> bool {
        self.table.bytes[b as usize] & PART != 0
    }

    fn name_end(&self, from: usize) -> usize {
        from + run(&self.s[from.min(self.s.len())..], |b| self.part(b))
    }

    fn run(&mut self) {
        if !self.has(TEMPLATES) {
            return self.tokens();
        }
        (self.inserts, self.braces) = (self.ctx.n, self.ctx.tag);
        let kind = if self.ctx.kind == INSERT { 0 } else { self.ctx.kind };
        *self.ctx = Ctx { kind, n: 0, tag: 0 };
        self.tokens();
        if self.inserts > 0 {
            let kind = if self.ctx.kind == 0 { INSERT } else { self.ctx.kind };
            *self.ctx = Ctx { kind, n: self.inserts, tag: self.braces };
        }
    }

    fn tokens(&mut self) {
        let s = self.s;
        let mut prev = Prev::Open;
        let mut i = 0;
        if self.ctx.kind == 0 && s.starts_with(b"#!") && matches!(self.at(2), b'/' | b' ') {
            self.p.put(0, s.len(), Class::Comment);
            return;
        }
        if self.ctx.kind != 0 {
            let Some(end) = self.resume() else { return };
            *self.ctx = Ctx::default();
            i = end;
            prev = Prev::Value;
        }
        let first = i + run(&s[i..], |b| b.is_ascii_whitespace());
        let mut here = None;
        i = first;
        while i < s.len() {
            let b = s[i];
            let kind = self.table.bytes[b as usize];
            if kind & SPACE != 0 {
                i += 1;
                continue;
            }
            if self.inserts > 0 && matches!(b, b'{' | b'}') {
                i = self.brace(i);
                prev = if b == b'{' { Prev::Open } else { Prev::Value };
                if self.ctx.kind != 0 {
                    return;
                }
                continue;
            }
            if kind & SIGN != 0
                && let Some(end) = self.sign(i, first, &mut prev, &mut here)
            {
                i = end;
                if self.ctx.kind != 0 {
                    return;
                }
                continue;
            }
            if kind & RULE != 0
                && let Some(end) = self.rule(i, i, first, prev, 0)
            {
                i = end;
                prev = Prev::Value;
                if self.ctx.kind != 0 {
                    return;
                }
                continue;
            }
            if kind & START != 0 {
                i = self.name(i, first, &mut prev);
                if self.ctx.kind != 0 {
                    return;
                }
                continue;
            }
            if kind & DIGIT != 0 || (b == b'.' && prev == Prev::Open && self.at(i + 1).is_ascii_digit()) {
                let mut end = i + number_len(&s[i..]);
                if self.has(TICKS) && self.at(end) == b'\'' {
                    // Verilog's `8'hFF`.
                    end += 1 + run(&s[end + 1..], |b| is_word(b) || b == b'?');
                }
                self.p.put(i, end, Class::Number);
                prev = Prev::Value;
                i = end;
                continue;
            }
            prev = match b {
                b')' | b']' | b'}' => Prev::Value,
                b'.' => Prev::Dot,
                _ => Prev::Open,
            };
            i += 1;
        }
        if let Some(tag) = here {
            *self.ctx = Ctx { kind: HERE, n: 0, tag };
        }
    }

    /// Counts the brace at `i`. The one that closes a `${` takes the rest of
    /// the string along.
    fn brace(&mut self, i: usize) -> usize {
        let depth = self.braces & 0xff;
        if self.s[i] == b'{' {
            self.braces += (depth < 0xff) as u32;
            return i + 1;
        }
        if depth > 0 {
            self.braces -= 1;
            return i + 1;
        }
        self.p.put(i, i + 1, Class::Escape);
        self.inserts -= 1;
        self.braces >>= 8;
        let rules = self.code.rules;
        let Some(index) = rules.iter().position(|r| r.how & DOLLARS != 0) else { return i + 1 };
        *self.ctx = Ctx { kind: index as u8 + 1, n: 0, tag: 0 };
        let end = self.quoted(&rules[index], i + 1, i + 1);
        if end.is_some() {
            *self.ctx = Ctx::default();
        }
        end.unwrap_or(self.s.len())
    }

    /// Handles a name at `i` and whatever is glued to it.
    fn name(&mut self, i: usize, first: usize, prev: &mut Prev) -> usize {
        let s = self.s;
        let mut end = self.name_end(i);
        // A name may continue with but not end in a hyphen: `a - b`, `a->b`.
        if s[end - 1] == b'-' && end - i > 1 && !self.has(LISP) {
            end = i + s[i..end].iter().rposition(|&b| b != b'-').map_or(1, |n| n + 1);
        }
        if self.has(RUST) && &s[i..end] == b"r" && self.at(end) == b'#' && is_word(self.at(end + 1)) {
            // A raw name: `r#type` is no keyword.
            *prev = Prev::Value;
            return self.name_end(end + 1);
        }
        let w = &s[i..end];
        let next = self.at(end);

        if matches!(next, b'"' | b'\'' | b'#')
            && let Some(end) = self.prefixed(i, end)
        {
            *prev = Prev::Value;
            return end;
        }
        if self.has(QUOTES)
            && *prev != Prev::Dot
            && let Some(end) = self.quote_like(i, end)
        {
            *prev = Prev::Value;
            return end;
        }

        let word = match *prev {
            Prev::Dot if w == b"await" => Some(Word::Keyword),
            Prev::Dot => None,
            _ if self.has(SOFT) && matches!(w, b"match" | b"case") && !(i == first && s.contains(&b':')) => None,
            _ => self.table.word(w, self.has(NOCASE)),
        };
        let was = std::mem::replace(prev, Prev::Value);
        let class = match word {
            Some(Word::Keyword) => {
                *prev = Prev::Open;
                Class::Keyword
            }
            Some(Word::Function) => {
                *prev = Prev::Function;
                Class::Keyword
            }
            Some(Word::TypeName) => {
                *prev = Prev::TypeName;
                Class::Keyword
            }
            Some(Word::Type) => Class::Type,
            Some(Word::Constant) => Class::Constant,
            Some(Word::Builtin) => {
                // `print <<END` and `split /,/`.
                *prev = if self.has(QUOTES) { Prev::Open } else { Prev::Value };
                Class::Function
            }
            None => {
                if self.has(ASM) && i == first {
                    if next == b':' { Class::Function } else { Class::Keyword }
                } else if self.has(RUST) && next == b'!' && matches!(self.at(end + 1), b'(' | b'[' | b'{' | b' ') {
                    self.p.put(i, end + 1, Class::Preproc);
                    *prev = Prev::Open;
                    return end + 1;
                } else if was == Prev::TypeName {
                    Class::Type
                } else if was == Prev::Function
                    || (self.has(LISP) && i > 0 && s[i - 1] == b'(')
                    || (self.has(CALLS) && self.calls(end))
                    || (self.has(OPTIONS) && w.contains(&b'-'))
                    || (self.has(FIRST) && i == 0)
                {
                    Class::Function
                } else if self.has(UPPER) && w.len() > 1 && w[0].is_ascii_uppercase() && !w.iter().any(u8::is_ascii_lowercase) {
                    Class::Constant
                } else if (self.has(CAPS) && w[0].is_ascii_uppercase())
                    || (self.has(TYPE_T) && w.len() > 2 && w.ends_with(b"_t"))
                {
                    Class::Type
                } else {
                    Class::Text
                }
            }
        };
        self.p.put(i, end, class);
        end
    }

    /// Whether what stands at `from..to` after a value reads as an argument
    /// and not as an operator: there is a blank before it but none after.
    fn argument(&self, from: usize, to: usize) -> bool {
        from > 0 && self.s[from - 1] == b' ' && !matches!(self.at(to), 0 | b' ')
    }

    /// Whether an argument list follows a name that ends at `end`.
    fn calls(&self, end: usize) -> bool {
        match self.at(end) {
            b'(' => true,
            // GNU style puts a blank before it.
            b' ' => self.at(end + 1) == b'(',
            b':' => self.s[end..].starts_with(b"::<"),
            _ => false,
        }
    }

    /// A string whose prefix is the name `i..end`.
    fn prefixed(&mut self, i: usize, end: usize) -> Option<usize> {
        let s = self.s;
        let prefix = &s[i..end];
        if self.has(RUST) && matches!(prefix, b"r" | b"br" | b"cr") {
            let hashes = run(&s[end..], |b| b == b'#');
            if self.at(end + hashes) == b'"' {
                return Some(self.hashed(i, end + hashes + 1, hashes));
            }
        }
        if s[end] == b'#' {
            return None;
        }
        if self.has(CPP_RAW) && prefix.last() == Some(&b'R') && prefix.len() <= 3 && s[end] == b'"' {
            let tag = &s[end + 1..];
            let n = run(&tag[..tag.len().min(17)], |b| b != b'(' && b != b'"');
            if self.at(end + 1 + n) == b'(' {
                *self.ctx = Ctx { kind: CPP, n: n as u8, tag: hash(&tag[..n]) };
                return Some(self.cpp_raw(i, end + n + 2));
            }
        }
        let known = self.code.prefixes.split_ascii_whitespace().any(|k| k.as_bytes().eq_ignore_ascii_case(prefix));
        if !known {
            return None;
        }
        let holds = |b: u8| prefix.iter().any(|p| p.eq_ignore_ascii_case(&b));
        let flags = if holds(b'r') { RAW } else { 0 } | if holds(b'f') { FORMAT } else { 0 };
        self.rule(end, i, usize::MAX, Prev::Open, flags)
    }

    /// Tries the rules on the text at `i`, painting from `from`.
    fn rule(&mut self, i: usize, from: usize, first: usize, prev: Prev, flags: u8) -> Option<usize> {
        let s = self.s;
        let rest = &s[i..];
        for (index, r) in self.code.rules.iter().enumerate() {
            let open = r.open.as_bytes();
            if open[0] != rest[0] || !rest.starts_with(open) {
                continue;
            }
            let after = i + open.len();
            if (r.how & COLUMN0 != 0 && i != 0)
                || (r.how & FIRST_TEXT != 0 && i != first)
                || (r.how & GAP != 0 && !matches!(self.at(after), 0 | b' ' | b'\t'))
                || (r.how & APART != 0
                    && i > 0
                    && (matches!(prev, Prev::Value | Prev::Dot) && !s[i - 1].is_ascii_whitespace()))
                || (r.how & CHAR != 0 && !char_literal(rest))
                || (r.how & CLOSED != 0 && !closes(&s[after..], r))
            {
                continue;
            }
            if r.close.is_empty() {
                self.p.put(from, s.len(), r.class);
                return Some(s.len());
            }
            *self.ctx = Ctx { kind: index as u8 + 1, n: flags, tag: 0 };
            let end = if r.class == Class::Comment {
                self.comment(r, from, after)
            } else {
                self.quoted(r, from, after)
            };
            return Some(match end {
                Some(end) => {
                    *self.ctx = Ctx::default();
                    end
                }
                None => {
                    if r.how & MULTI == 0 && !(r.how & ESCAPES != 0 && continues(s)) {
                        *self.ctx = Ctx::default();
                    }
                    s.len()
                }
            });
        }
        None
    }

    /// Continues what the previous line left open. None if it stays open.
    fn resume(&mut self) -> Option<usize> {
        let ctx = *self.ctx;
        match ctx.kind {
            HASHED | CPP | LONG | LONG_COMMENT | DELIMITED => {
                let end = match ctx.kind {
                    HASHED => self.hashed(0, 0, ctx.n as usize),
                    CPP => self.cpp_raw(0, 0),
                    DELIMITED => self.delimited(0, 0),
                    _ => self.long(0, 0),
                };
                if self.ctx.kind != 0 {
                    return None;
                }
                Some(if ctx.kind == DELIMITED { self.flags(end) } else { end })
            }
            HERE => {
                let from = run(self.s, |b| b.is_ascii_whitespace());
                let mut end = from + run(&self.s[from..], is_word);
                if hash(&self.s[from..end]) != ctx.tag {
                    // Quoted, the word may be anything.
                    end = self.s.trim_ascii_end().len().max(from);
                }
                if end > from && hash(&self.s[from..end]) == ctx.tag {
                    self.p.put(from, end, Class::Escape);
                    return Some(end);
                }
                self.p.put(0, self.s.len(), Class::String);
                None
            }
            index => {
                let r = &self.code.rules[index as usize - 1];
                let end = if r.class == Class::Comment {
                    self.comment(r, 0, 0)
                } else {
                    self.quoted(r, 0, 0)
                };
                if end.is_none() && r.how & MULTI == 0 && !continues(self.s) {
                    return Some(self.s.len());
                }
                end
            }
        }
    }

    /// Paints a comment up to its end, if that is on this line.
    fn comment(&mut self, r: &Rule, from: usize, mut i: usize) -> Option<usize> {
        let (s, open, close) = (self.s, r.open.as_bytes(), r.close.as_bytes());
        let mut end = None;
        if r.how & COLUMN0 != 0 {
            // `=begin` and `=cut` stand on lines of their own.
            if i == 0 && s.starts_with(close) {
                end = Some(s.len());
            }
        } else if r.how & NESTS == 0 {
            end = memmem::find(&s[i..], close).map(|n| i + n + close.len());
        } else {
            while i < s.len() {
                if s[i] == close[0] && s[i..].starts_with(close) {
                    i += close.len();
                    if self.ctx.n == 0 {
                        end = Some(i);
                        break;
                    }
                    self.ctx.n -= 1;
                } else if s[i] == open[0] && s[i..].starts_with(open) {
                    i += open.len();
                    self.ctx.n = self.ctx.n.saturating_add(1);
                } else {
                    i += 1;
                }
            }
        }
        self.p.put(from, end.unwrap_or(s.len()), r.class);
        end
    }

    /// Paints a string up to its end, if that is on this line.
    fn quoted(&mut self, r: &Rule, mut from: usize, mut i: usize) -> Option<usize> {
        let (s, close) = (self.s, r.close.as_bytes());
        let raw = self.ctx.n & RAW != 0;
        let mut inserts = r.how & (DOLLARS | HASHES | BRACES | NAMES);
        if self.ctx.n & FORMAT != 0 {
            inserts |= BRACES;
        }
        while i < s.len() {
            let b = s[i];
            let mut special = 0;
            if b == close[0] && s[i..].starts_with(close) {
                let after = self.at(i + close.len());
                let stands = (r.how & NIX != 0 && matches!(after, b'\'' | b'$' | b'\\'))
                    || (r.how & DOUBLED != 0 && after == close[0]);
                if !stands {
                    self.p.put(from, i + close.len(), r.class);
                    return Some(i + close.len());
                }
                special = close.len() + 1;
            } else if b == b'\\' && r.how & ESCAPES != 0 {
                if raw {
                    // Not an escape, yet a quote after it does not close.
                    i = (i + 2).min(s.len());
                    continue;
                }
                special = match self.at(i + 1) {
                    b'(' if r.how & SLASHES != 0 => 1 + balanced(ahead(&s[i + 1..]), b'(', b')').unwrap_or(1),
                    _ => escape_len(&s[i..]),
                };
            } else if inserts != 0 {
                if self.has(TEMPLATES)
                    && self.inserts < MAX_INSERTS
                    && s[i..].starts_with(b"${")
                    && balanced(&s[i + 1..], b'{', b'}').is_none()
                {
                    // What follows is code, until `brace` finds the end.
                    self.p.put(from, i, r.class);
                    self.p.put(i, i + 2, Class::Escape);
                    self.inserts += 1;
                    self.braces <<= 8;
                    return Some(i + 2);
                }
                special = insert_len(&s[i..], inserts);
            }
            if special == 0 {
                i += 1;
                continue;
            }
            self.p.put(from, i, r.class);
            i = (i + special).min(s.len());
            self.p.put(i - special.min(i), i, Class::Escape);
            from = i;
        }
        self.p.put(from, s.len(), r.class);
        None
    }

    /// A raw string closed by a quote and `hashes` hashes.
    fn hashed(&mut self, from: usize, body: usize, hashes: usize) -> usize {
        let s = self.s;
        let closes = |&q: &usize| run(&s[body + q + 1..], |b| b == b'#') >= hashes;
        let end = memchr::memchr_iter(b'"', &s[body..]).find(closes).map(|q| body + q + 1 + hashes);
        self.p.put(from, end.unwrap_or(s.len()), Class::String);
        *self.ctx = match end {
            Some(_) => Ctx::default(),
            None => Ctx { kind: HASHED, n: hashes.min(255) as u8, tag: 0 },
        };
        end.unwrap_or(s.len())
    }

    fn cpp_raw(&mut self, from: usize, body: usize) -> usize {
        let (s, n) = (self.s, self.ctx.n as usize);
        let closes = |&q: &usize| {
            let tag = &s[body + q + 1..];
            tag.get(n) == Some(&b'"') && hash(&tag[..n]) == self.ctx.tag
        };
        let end = memchr::memchr_iter(b')', &s[body..]).find(closes).map(|q| body + q + n + 2);
        self.p.put(from, end.unwrap_or(s.len()), Class::String);
        if end.is_some() {
            *self.ctx = Ctx::default();
        }
        end.unwrap_or(s.len())
    }

    /// A Lua long bracket, whose level and purpose are in `ctx`.
    fn long(&mut self, from: usize, body: usize) -> usize {
        let (s, n) = (self.s, self.ctx.n as usize);
        let closes = |&q: &usize| {
            let rest = &s[body + q + 1..];
            run(rest, |b| b == b'=') == n && rest.get(n) == Some(&b']')
        };
        let end = memchr::memchr_iter(b']', &s[body..]).find(closes).map(|q| body + q + n + 2);
        let class = if self.ctx.kind == LONG { Class::String } else { Class::Comment };
        self.p.put(from, end.unwrap_or(s.len()), class);
        if end.is_some() {
            *self.ctx = Ctx::default();
        }
        end.unwrap_or(s.len())
    }

    /// Text up to a chosen delimiter, which is in `ctx` with its nesting.
    fn delimited(&mut self, from: usize, mut i: usize) -> usize {
        let s = self.s;
        let close = self.ctx.tag as u8;
        let open = opening(close);
        while i < s.len() {
            let b = s[i];
            if b == b'\\' {
                i += 1;
            } else if b == close {
                if self.ctx.n == 0 {
                    self.p.put(from, i + 1, Class::String);
                    *self.ctx = Ctx::default();
                    return i + 1;
                }
                self.ctx.n -= 1;
            } else if b == open {
                self.ctx.n = self.ctx.n.saturating_add(1);
            }
            i += 1;
        }
        self.p.put(from, s.len(), Class::String);
        s.len()
    }

    /// Paints the letters that follow a regular expression: `/../ix`.
    fn flags(&mut self, at: usize) -> usize {
        let end = at + run(&self.s[at..], |b| b.is_ascii_lowercase());
        self.p.put(at, end, Class::String);
        end
    }

    /// Starts `delimited` at the opening delimiter `s[at]`. Brackets may
    /// close on a later line; other delimiters must close on this one.
    fn delimiter(&mut self, from: usize, at: usize) -> Option<usize> {
        let open = self.at(at);
        let close = match open {
            b'(' => b')',
            b'[' => b']',
            b'{' => b'}',
            b'<' => b'>',
            _ if open.is_ascii_punctuation() => open,
            _ => return None,
        };
        if close == open && !closes_with(&self.s[at + 1..], close) {
            return None;
        }
        *self.ctx = Ctx { kind: DELIMITED, n: 0, tag: close as u32 };
        Some(self.delimited(from, at + 1))
    }

    /// Perl's `q()`, `m//`, `s///` and so on, named by `i..end`.
    fn quote_like(&mut self, i: usize, end: usize) -> Option<usize> {
        let parts = match &self.s[i..end] {
            b"q" | b"qq" | b"qw" | b"qr" | b"m" => 1,
            b"s" | b"tr" | b"y" => 2,
            _ => return None,
        };
        // `y => 1`, `$x{s}` and `s,` are not quotes.
        if matches!(self.at(end), b'=' | b',' | b';' | b')' | b'}' | b'-' | b'>' | b'\'' | b'"' | b' ' | 0)
            || (i > 0 && matches!(self.at(i - 1), b'{' | b'$' | b'@' | b'%' | b'&' | b'>'))
        {
            return None;
        }
        let open = self.at(end);
        let mut stop = self.delimiter(i, end)?;
        if parts == 2 && self.ctx.kind == 0 {
            if matches!(open, b'(' | b'[' | b'{' | b'<') {
                if self.at(stop) == open {
                    stop = self.delimiter(stop, stop)?;
                }
            } else if closes_with(&self.s[stop..], open) {
                *self.ctx = Ctx { kind: DELIMITED, n: 0, tag: open as u32 };
                stop = self.delimited(stop, stop);
            }
        }
        Some(if self.ctx.kind == 0 { self.flags(stop) } else { stop })
    }

    /// Handles a byte that means something only in some languages. None
    /// leaves it to the rules.
    fn sign(&mut self, i: usize, first: usize, prev: &mut Prev, here: &mut Option<u32>) -> Option<usize> {
        let s = self.s;
        let next = self.at(i + 1);
        match s[i] {
            b'#' if self.has(RUST | HASH_ATTR) => {
                if next != b'[' && !(next == b'!' && self.at(i + 2) == b'[') {
                    return None;
                }
                let open = i + 1 + (next == b'!') as usize;
                // If it goes on, what follows is read like other code.
                let end = attribute_len(ahead(&s[open..])).map_or_else(|| self.name_end(open + 1), |n| open + n);
                self.p.put(i, end, Class::Preproc);
                *prev = Prev::Open;
                Some(end)
            }
            b'\\' | b'#' if self.has(LISP) => {
                // Characters: `\a`, `\"` and `#\newline`.
                let at = i + (s[i] == b'#') as usize;
                if self.at(at) != b'\\' || at + 1 >= s.len() {
                    return None;
                }
                let end = at + 1 + char_len(&s[at + 1..]);
                let end = end + run(&s[end..], |b| b.is_ascii_alphanumeric());
                self.p.put(i, end, Class::String);
                *prev = Prev::Value;
                Some(end)
            }
            b'#' if self.has(HASH_RAW) => {
                let hashes = run(&s[i..], |b| b == b'#');
                if self.at(i + hashes) == b'"' {
                    *prev = Prev::Value;
                    return Some(self.hashed(i, i + hashes + 1, hashes));
                }
                let end = self.name_end(i + hashes);
                self.p.put(i, end, Class::Preproc);
                Some(end)
            }
            b'#' => {
                if i != first {
                    return None;
                }
                let name = i + 1 + run(&s[i + 1..], super::blank);
                let end = self.name_end(name);
                if name == end || s[name].is_ascii_digit() {
                    return None;
                }
                self.p.put(i, end, Class::Preproc);
                *prev = Prev::Open;
                let after = end + run(&s[end..], super::blank);
                match &s[name..end] {
                    b"include" | b"import" | b"include_next" if self.at(after) == b'<' => {
                        let close = memchr::memchr(b'>', &s[after..]).map_or(s.len(), |n| after + n + 1);
                        self.p.put(after, close, Class::String);
                        Some(close)
                    }
                    b"error" | b"warning" | b"pragma" | b"region" => {
                        self.p.put(after, s.len(), Class::String);
                        Some(s.len())
                    }
                    b"define" => {
                        let close = self.name_end(after);
                        let class = if self.at(close) == b'(' { Class::Function } else { Class::Constant };
                        self.p.put(after, close, class);
                        Some(close)
                    }
                    _ => Some(end),
                }
            }
            b'\'' => {
                // Rust: a lifetime or label unless it is a character.
                if char_literal(&s[i..]) || !(is_word(next) && !next.is_ascii_digit()) {
                    return None;
                }
                let end = self.name_end(i + 1);
                self.p.put(i, end, Class::Variable);
                *prev = Prev::Value;
                Some(end)
            }
            b'@' if self.has(AT) => {
                if !is_word(next) || (i > 0 && is_word(s[i - 1])) {
                    return None;
                }
                let mut end = self.name_end(i + 1);
                while self.at(end) == b'.' && is_word(self.at(end + 1)) {
                    end = self.name_end(end + 1);
                }
                self.p.put(i, end, Class::Preproc);
                *prev = match &s[i + 1..end] {
                    b"interface" | b"implementation" | b"protocol" | b"class" => Prev::TypeName,
                    _ => Prev::Open,
                };
                Some(end)
            }
            sigil @ (b'$' | b'@' | b'%')
                if self.has(match sigil {
                    b'$' => DOLLAR,
                    b'@' => AT_VARS,
                    _ => PERCENT_VARS,
                }) =>
            {
                // `%` is a remainder after a value, unless it reads `a %b`.
                if sigil == b'%' && *prev == Prev::Value && !(s[i - 1] == b' ' && is_word(next)) {
                    return None;
                }
                let mut end = i + 1;
                // `$#array` in Perl and `@@class` in Ruby.
                if (sigil == b'$' && next == b'#') || (sigil == b'@' && next == b'@') {
                    end += 1;
                }
                if self.at(end) == b'{' && is_word(self.at(end + 1)) {
                    end += 1;
                    end += run(&s[end..], |b| is_word(b) || b == b':');
                    end += (self.at(end) == b'}') as usize;
                } else {
                    let name = end + run(&s[end..], |b| is_word(b) || matches!(b, b':' | b'.') && self.name_byte(b));
                    if name > end {
                        end = name;
                        while s[end - 1] == b':' {
                            end -= 1;
                        }
                    } else if sigil == b'$'
                        && self.has(AT_VARS)
                        && matches!(self.at(end), b'!'..=b'/' | b':'..=b'@' | b'\\' | b'`' | b'~')
                    {
                        end += 1;
                    }
                }
                if end <= i + 1 {
                    return None;
                }
                self.p.put(i, end, Class::Variable);
                *prev = Prev::Value;
                Some(end)
            }
            b'%' if self.has(PERCENT) => {
                if matches!(prev, Prev::Dot | Prev::Function) || (*prev == Prev::Value && !self.argument(i, i + 1)) {
                    return None;
                }
                let open = i + 1 + matches!(next, b'w' | b'W' | b'i' | b'I' | b'q' | b'Q' | b'r' | b'x' | b's') as usize;
                let mark = self.at(open);
                let named = open > i + 1 && mark.is_ascii_punctuation() && !b"=.,;)]}_".contains(&mark);
                if !named && !matches!(mark, b'(' | b'[' | b'{' | b'<' | b'|' | b'!' | b'/') {
                    return None;
                }
                let end = self.delimiter(i, open)?;
                *prev = Prev::Value;
                Some(if next == b'r' && self.ctx.kind == 0 { self.flags(end) } else { end })
            }
            b'?' => {
                // A character in Ruby: `?a` or `?\n`, but not `x ? a : b`.
                if *prev != Prev::Open || matches!(next, 0 | b' ') {
                    return None;
                }
                let escaped = next == b'\\';
                let end = i + 1 + if escaped { escape_len(&s[i + 1..]) } else { char_len(&s[i + 1..]) };
                if is_word(self.at(end)) {
                    return None;
                }
                self.p.put(i, end, Class::String);
                *prev = Prev::Value;
                Some(end)
            }
            b'~' => {
                let open = i + 2;
                if !next.is_ascii_alphabetic() || !self.at(open).is_ascii_punctuation() {
                    return None;
                }
                *prev = Prev::Value;
                if s[open..].starts_with(b"\"\"\"") {
                    return self.rule(open, i, usize::MAX, Prev::Open, next.is_ascii_uppercase() as u8 * RAW);
                }
                let end = self.delimiter(i, open)?;
                Some(if self.ctx.kind == 0 { self.flags(end) } else { end })
            }
            b':' => {
                let before = if i == 0 { 0 } else { s[i - 1] };
                if before == b':' || is_word(before) || next == b':' {
                    // Step over `::` so that its second half is no symbol.
                    return (next == b':').then(|| {
                        *prev = Prev::Open;
                        i + 2
                    });
                }
                let mut end = if next == b'"' { i + 1 } else { self.name_end(i + 1) };
                if end == i + 1 && self.has(PERCENT) && matches!(before, 0 | b' ' | b'(' | b'[' | b',') {
                    // Ruby's operators have symbols too: `:+`, `:[]=`.
                    end += run(&s[end..], |b| b"+-*/%=<>![]~&|^".contains(&b));
                }
                if end == i + 1 {
                    return None;
                }
                self.p.put(i, end, Class::Constant);
                *prev = Prev::Value;
                Some(end)
            }
            b'/' => {
                // Where here-documents exist, `//` starts no comment and
                // expressions may run over several lines.
                let bold = self.has(HEREDOC);
                // Division may open a line but not follow an operator.
                let divides = i == first && matches!(next, b'=' | b' ');
                let closing_tag = i > 0 && s[i - 1] == b'<';
                // Ruby calls methods without parentheses: `s.match /../`.
                let argument =
                    self.has(PERCENT) && *prev == Prev::Value && self.argument(i, i + 1) && next != b'=';
                if (matches!(prev, Prev::Value | Prev::Dot | Prev::Function) && !argument)
                    || closing_tag
                    || (!bold && (divides || matches!(next, b'/' | b'*')))
                    || self.misses > MISSES
                {
                    return None;
                }
                let Some(end) = regex_len(&s[i..]).map(|n| i + n) else {
                    self.misses += 1;
                    if !bold || argument || divides {
                        return None;
                    }
                    *self.ctx = Ctx { kind: DELIMITED, n: 0, tag: b'/' as u32 };
                    return Some(self.delimited(i, i + 1));
                };
                self.p.put(i, end, Class::String);
                *prev = Prev::Value;
                Some(end)
            }
            b'<' => {
                let arrows = run(&s[i..], |b| b == b'<');
                if arrows < 2 {
                    return None;
                }
                let mut at = i + arrows;
                let marked = matches!(self.at(at), b'-' | b'~');
                at += marked as usize;
                at += run(&s[at..], |b| b == b' ' && arrows == 3);
                let quote = matches!(self.at(at), b'"' | b'\'' | b'`');
                at += quote as usize;
                let word = |b| if quote { b != s[at - 1] } else { is_word(b) };
                let end = at + run(&s[at..], word);
                let name = &s[at..end];
                let plain = name.first().is_some_and(|b| b.is_ascii_uppercase() || *b == b'_')
                    && (*prev != Prev::Value || self.argument(i, at));
                if name.is_empty() || name[0].is_ascii_digit() || !(marked || quote || plain || arrows == 3) {
                    return Some(i + arrows);
                }
                let end = end + (quote && self.at(end) == s[at - 1]) as usize;
                here.get_or_insert(hash(name));
                self.p.put(i, end, Class::Escape);
                *prev = Prev::Value;
                Some(end)
            }
            b'-' if self.has(OPTIONS) => {
                let name = i + run(&s[i..], |b| b == b'-');
                if (i > 0 && !super::blank(s[i - 1])) || !self.at(name).is_ascii_alphabetic() {
                    *prev = Prev::Open;
                    return Some(name);
                }
                let end = self.name_end(name);
                self.p.put(i, end, Class::Attribute);
                *prev = Prev::Open;
                Some(end)
            }
            b'[' | b'-' => {
                let open = if s[i] == b'-' {
                    if next != b'-' || self.at(i + 2) != b'[' {
                        return None;
                    }
                    i + 2
                } else {
                    i
                };
                let level = run(&s[open + 1..], |b| b == b'=');
                if self.at(open + 1 + level) != b'[' {
                    return None;
                }
                let kind = if open == i { LONG } else { LONG_COMMENT };
                *self.ctx = Ctx { kind, n: level.min(255) as u8, tag: 0 };
                *prev = Prev::Value;
                Some(self.long(i, open + level + 2))
            }
            b'.' | b'%' | b'$' => {
                // Assembly: directives, registers and immediates.
                let end = self.name_end(i + 1);
                if end == i + 1 {
                    return None;
                }
                let class = match s[i] {
                    b'.' if i == first && self.at(end) == b':' => Class::Function,
                    b'.' if i == first => Class::Preproc,
                    b'.' => return None,
                    b'%' => Class::Variable,
                    _ => Class::Constant,
                };
                self.p.put(i, end, class);
                *prev = Prev::Value;
                Some(end)
            }
            b'`' if self.has(TICKS) => {
                let end = self.name_end(i + 1);
                self.p.put(i, end, Class::Preproc);
                *prev = Prev::Open;
                Some(end)
            }
            _ => None,
        }
    }
}

fn opening(close: u8) -> u8 {
    match close {
        b')' => b'(',
        b']' => b'[',
        b'}' => b'{',
        b'>' => b'<',
        _ => 0,
    }
}

/// Whether the line ends in a backslash that is not itself escaped.
fn continues(s: &[u8]) -> bool {
    s.iter().rev().take_while(|&&b| b == b'\\').count() % 2 == 1
}

fn closes_with(s: &[u8], close: u8) -> bool {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 1,
            b if b == close => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

fn closes(s: &[u8], r: &Rule) -> bool {
    if r.how & ESCAPES != 0 {
        closes_with(s, r.close.as_bytes()[0])
    } else {
        memmem::find(s, r.close.as_bytes()).is_some()
    }
}

/// Whether `s`, which starts with `'`, starts with a character literal.
fn char_literal(s: &[u8]) -> bool {
    let inner = match s.get(1) {
        None | Some(b'\'') => return false,
        Some(b'\\') => escape_len(&s[1..]),
        Some(_) => char_len(&s[1..]),
    };
    s.get(1 + inner) == Some(&b'\'')
}

/// Length of the interpolation at `s[0]`, or 0.
fn insert_len(s: &[u8], how: u32) -> usize {
    let open = match s[0] {
        b'$' if how & DOLLARS != 0 => 1,
        b'#' if how & HASHES != 0 => 1,
        b'{' if how & BRACES != 0 => 0,
        _ => return 0,
    };
    if s.get(open) != Some(&b'{') {
        if s[0] != b'$' || how & NAMES == 0 {
            return 0;
        }
        if s.get(1) == Some(&b'(') {
            return balanced(ahead(&s[1..]), b'(', b')').map_or(0, |n| n + 1);
        }
        let name = run(&s[1..], is_word);
        return if name > 0 && !s[1].is_ascii_digit() { name + 1 } else { 0 };
    }
    if open == 0 && s.get(1) == Some(&b'{') {
        return 2;
    }
    // A brace that never closes here is just a brace in formats, but after a
    // sign it takes the rest of the line.
    if open == 0 {
        return balanced(ahead(s), b'{', b'}').unwrap_or(0);
    }
    balanced(&s[open..], b'{', b'}').map_or(s.len(), |n| open + n)
}

/// Length of what lies between the bracket at `s[0]` and its partner.
fn balanced(s: &[u8], open: u8, close: u8) -> Option<usize> {
    let mut depth = 0;
    for (i, &b) in s.iter().enumerate() {
        if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// Length of the brackets at `s[0]`, minding strings inside.
fn attribute_len(s: &[u8]) -> Option<usize> {
    let mut depth = 0;
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'[' => depth += 1,
            b']' => depth -= 1,
            b'"' => {
                i += 1;
                while *s.get(i)? != b'"' {
                    i += 1 + (s[i] == b'\\') as usize;
                }
            }
            _ => {}
        }
        i += 1;
        if depth == 0 {
            return Some(i);
        }
    }
    None
}

/// Length of the regular expression at `s[0]`, with its flags.
fn regex_len(s: &[u8]) -> Option<usize> {
    let mut class = false;
    let mut i = 1;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 1,
            b'[' => class = true,
            b']' => class = false,
            // Interpolated code may hold slashes of its own.
            b'#' if s.get(i + 1) == Some(&b'{') => i += balanced(ahead(&s[i + 1..]), b'{', b'}').unwrap_or(0),
            b'/' if !class => return Some(i + 1 + run(&s[i + 1..], |b| b.is_ascii_lowercase())),
            _ => {}
        }
        i += 1;
    }
    None
}
