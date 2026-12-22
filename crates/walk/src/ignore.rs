//! `.gitignore` files and their kin, with git's rules of precedence.
//!
//! Most patterns name a file (`target`), an extension (`*.o`) or one path
//! (`/doc/build`). Those are found by hash, so their number does not matter;
//! the rest are tried one by one.
use crate::git::Repo;
use crate::glob::Glob;
use crate::hash::{Key, hash, mix};
use std::sync::Arc;

/// The rules of one ignore file.
pub struct RuleSet {
    /// Length of the directory the rules are relative to, with its slash.
    base: usize,
    rules: Vec<Rule>,
    by_name: Table,
    by_ext: Table,
    /// Rules that neither table finds, last first.
    others: Vec<u32>,
    content: u64,
}

struct Rule {
    test: Test,
    negated: bool,
    dir_only: bool,
}

enum Test {
    /// The whole name.
    Name(Vec<u8>),
    /// The whole path, relative to the rule's directory.
    Path(Vec<u8>),
    /// End of the name (`*.o`).
    Suffix(Vec<u8>),
    /// Start of the name (`tags*`).
    Prefix(Vec<u8>),
    NameGlob(Glob),
    /// A literal start of the path, then a pattern for the rest.
    PathGlob(Vec<u8>, Glob),
}

/// What the rules are asked about.
pub struct Subject<'a> {
    path: &'a [u8],
    name: &'a [u8],
    is_dir: bool,
    name_hash: u64,
    /// Of the name's part from its last dot, if it has one.
    ext_hash: Option<u64>,
}

impl<'a> Subject<'a> {
    /// `path` is absolute; its last `name_len` bytes are the name.
    pub fn new(path: &'a [u8], name_len: usize, is_dir: bool) -> Subject<'a> {
        let name = &path[path.len() - name_len..];
        let key = Key::secret();
        Subject { path, name, is_dir, name_hash: key.hash(name), ext_hash: ext(name).map(|e| key.hash(e)) }
    }
}

/// Rule numbers by key, a hash with [`Key::secret`]: with any other, a file
/// could hold patterns that all end up in the same place. Numbers under one
/// key are found last rule first.
#[derive(Default)]
struct Table {
    /// Open addressing, a power of two long: key, and 1 + the index of its
    /// last rule in `links`.
    slots: Vec<(u64, u32)>,
    /// Rule number, and 1 + the index of the key's previous rule.
    links: Vec<(u32, u32)>,
}

impl Table {
    fn new(keys: &[(u64, u32)]) -> Table {
        if keys.is_empty() {
            return Table::default();
        }
        let mut t = Table {
            slots: vec![(0, 0); (keys.len() * 2).next_power_of_two()],
            links: Vec::with_capacity(keys.len()),
        };
        for &(key, rule) in keys {
            let at = t.slot(key);
            t.links.push((rule, t.slots[at].1));
            t.slots[at] = (key, t.links.len() as u32);
        }
        t
    }
    #[inline]
    fn slot(&self, key: u64) -> usize {
        let mask = self.slots.len() - 1;
        let mut at = key as usize & mask;
        while self.slots[at].1 != 0 && self.slots[at].0 != key {
            at = (at + 1) & mask;
        }
        at
    }
    #[inline]
    fn find(&self, key: u64) -> impl Iterator<Item = u32> {
        let mut next = if self.slots.is_empty() { 0 } else { self.slots[self.slot(key)].1 };
        std::iter::from_fn(move || {
            let (rule, prev) = *self.links.get((next as usize).checked_sub(1)?)?;
            next = prev;
            Some(rule)
        })
    }
}

/// The part of a name from its last dot, if it has one.
fn ext(name: &[u8]) -> Option<&[u8]> {
    name.iter().rposition(|&b| b == b'.').map(|i| &name[i..])
}

impl RuleSet {
    /// `base` is the length of the ignore file's directory with a final
    /// slash. With `fold`, subjects must come in lower case.
    pub fn parse(text: &[u8], base: usize, fold: bool) -> RuleSet {
        let content = hash(text);
        let text = text.strip_prefix(b"\xef\xbb\xbf").unwrap_or(text);
        let mut rules = Vec::new();
        for line in text.split(|&b| b == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            // Git handles lines as C strings.
            let line = line.split(|&b| b == 0).next().unwrap_or_default();
            if !line.starts_with(b"#") {
                rules.extend(Rule::parse(trim(line), fold));
            }
        }
        let (mut names, mut exts, mut others) = (Vec::new(), Vec::new(), Vec::new());
        let key = Key::secret();
        for (i, r) in rules.iter().enumerate() {
            let i = i as u32;
            match &r.test {
                Test::Name(n) => names.push((key.hash(n), i)),
                Test::Path(p) => names.push((key.hash(p.rsplit(|&b| b == b'/').next().unwrap()), i)),
                Test::Suffix(s) if ext(s).is_some() => exts.push((key.hash(ext(s).unwrap()), i)),
                _ => others.push(i),
            }
        }
        others.reverse();
        RuleSet { base, rules, by_name: Table::new(&names), by_ext: Table::new(&exts), others, content }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Identifies the rules and what they are relative to.
    pub fn id(&self) -> u64 {
        mix(self.content, self.base as u64)
    }

    /// Some(true) if the last rule that matches ignores the subject,
    /// Some(false) if it re-includes it.
    pub fn check(&self, s: &Subject) -> Option<bool> {
        let hit = |i: &u32| {
            let r = &self.rules[*i as usize];
            (!r.dir_only || s.is_dir) && r.test.matches(s, self.base)
        };
        let mut best = None;
        if !self.by_name.slots.is_empty() {
            best = self.by_name.find(s.name_hash).find(hit);
        }
        if !self.by_ext.slots.is_empty()
            && let Some(h) = s.ext_hash
        {
            best = best.max(self.by_ext.find(h).find(hit));
        }
        best = best.max(self.others.iter().copied().take_while(|&i| best < Some(i)).find(hit));
        best.map(|i| !self.rules[i as usize].negated)
    }
}

/// Drops trailing spaces that no backslash protects.
fn trim(line: &[u8]) -> &[u8] {
    let mut end = 0;
    let mut i = 0;
    while i < line.len() {
        match line[i] {
            b' ' => {}
            b'\\' if i + 1 == line.len() => return line,
            b'\\' => {
                i += 1;
                end = i + 1;
            }
            _ => end = i + 1,
        }
        i += 1;
    }
    &line[..end]
}

fn is_special(b: u8) -> bool {
    matches!(b, b'*' | b'?' | b'[' | b'\\')
}

impl Rule {
    /// None if the pattern can never match.
    fn parse(line: &[u8], fold: bool) -> Option<Rule> {
        let negated = line.starts_with(b"!");
        let p = &line[negated as usize..];
        let dir_only = p.ends_with(b"/");
        let p = &p[..p.len() - dir_only as usize];
        let test = if p.contains(&b'/') { path_test(p, fold) } else { name_test(p, fold) }?;
        Some(Rule { test, negated, dir_only })
    }
}

fn literal(p: &[u8], fold: bool) -> Vec<u8> {
    if fold { p.to_ascii_lowercase() } else { p.to_vec() }
}

fn name_test(p: &[u8], fold: bool) -> Option<Test> {
    if p.is_empty() {
        return None;
    }
    let plain = p.iter().position(|&b| is_special(b)).unwrap_or(p.len());
    if plain == p.len() {
        return Some(Test::Name(literal(p, fold)));
    }
    if p[0] == b'*' && !p[1..].iter().any(|&b| is_special(b)) {
        return Some(Test::Suffix(literal(&p[1..], fold)));
    }
    if p[plain..].iter().all(|&b| b == b'*') {
        return Some(Test::Prefix(literal(&p[..plain], fold)));
    }
    if !p.iter().any(|&b| matches!(b, b'*' | b'?' | b'[')) {
        // Only backslashes; one at the very end matches nothing.
        let mut name = Vec::with_capacity(p.len());
        let mut it = p.iter();
        while let Some(&b) = it.next() {
            // As in `Glob::new`, escaped letters are not folded.
            name.push(if b == b'\\' { *it.next()? } else { literal(&[b], fold)[0] });
        }
        return Some(Test::Name(name));
    }
    Glob::new(p, fold).map(Test::NameGlob)
}

fn path_test(p: &[u8], fold: bool) -> Option<Test> {
    let p = p.strip_prefix(b"/").unwrap_or(p);
    let plain = p.iter().position(|&b| is_special(b)).unwrap_or(p.len());
    if plain == p.len() {
        return (plain > 0).then(|| Test::Path(literal(p, fold)));
    }
    // `**/name` means the same as `name`, unless the name is itself `**`.
    if let Some(name) = p.strip_prefix(b"**/")
        && !name.contains(&b'/')
        && !(name.len() > 1 && name.iter().all(|&b| b == b'*'))
    {
        return name_test(name, fold);
    }
    // Git compares the literal start first and then forgets it, so what
    // follows is parsed as if the pattern began there.
    Some(Test::PathGlob(literal(&p[..plain], fold), Glob::new(&p[plain..], fold)?))
}

impl Test {
    fn matches(&self, s: &Subject, base: usize) -> bool {
        match self {
            Test::Name(n) => s.name == n,
            Test::Path(p) => &s.path[base..] == p,
            Test::Suffix(e) => s.name.ends_with(e),
            Test::Prefix(p) => s.name.starts_with(p),
            Test::NameGlob(g) => g.matches(s.name),
            Test::PathGlob(start, g) => {
                s.path[base..].strip_prefix(&start[..]).is_some_and(|rest| g.matches(rest))
            }
        }
    }
}

/// All rules that apply to the entries of a directory.
#[derive(Clone, Default)]
pub struct Rules {
    /// From `.ignore` files, outermost directory first. They have the last
    /// word, even over what git tracks.
    pub dot: Vec<Arc<RuleSet>>,
    /// From `.gitignore` files inside `repo`, outermost directory first.
    pub git: Vec<Arc<RuleSet>>,
    pub repo: Option<Arc<Repo>>,
    /// Git ignores the directory itself, and so everything in it.
    pub excluded: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Show,
    /// Hidden by an `.ignore` file.
    Hide,
    /// Ignored by git's rules: hidden unless git tracks it.
    GitIgnored,
}

impl Rules {
    pub fn is_empty(&self) -> bool {
        self.dot.is_empty() && self.repo.is_none()
    }

    /// Judges an entry by its absolute path, whose last `name_len` bytes are
    /// the name. `folded` is scratch space.
    pub fn check(&self, path: &[u8], name_len: usize, is_dir: bool, folded: &mut Vec<u8>) -> Verdict {
        let mut s = Subject::new(path, name_len, is_dir);
        match self.dot.iter().rev().find_map(|r| r.check(&s)) {
            Some(true) => return Verdict::Hide,
            Some(false) => return Verdict::Show,
            None => {}
        }
        let Some(repo) = &self.repo else { return Verdict::Show };
        if self.excluded {
            return Verdict::GitIgnored;
        }
        if repo.fold {
            folded.clear();
            folded.extend(path.iter().map(u8::to_ascii_lowercase));
            s = Subject::new(folded, name_len, is_dir);
        }
        match self.git.iter().rev().chain(&repo.excludes).find_map(|r| r.check(&s)) {
            Some(true) => Verdict::GitIgnored,
            _ => Verdict::Show,
        }
    }

    /// Changes whenever the rules do.
    pub fn id(&self) -> u64 {
        let dot = self.dot.iter().fold(1 + self.excluded as u64, |h, r| mix(h, r.id()));
        let git = self.git.iter().fold(dot, |h, r| mix(h, !r.id()));
        self.repo.as_ref().map_or(git, |r| mix(git, r.id()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::made_up_names;

    fn check(rules: &str, path: &str) -> Option<bool> {
        let set = RuleSet::parse(rules.as_bytes(), 1, false);
        let (path, is_dir) = path.strip_suffix('/').map_or((path, false), |p| (p, true));
        let path = format!("/{path}");
        let name = path.rsplit('/').next().unwrap();
        set.check(&Subject::new(path.as_bytes(), name.len(), is_dir))
    }

    #[test]
    fn the_last_match_wins_whatever_its_form() {
        let rules = "*.o\n!keep.o\n/a/keep.o\nk*\n!k?ep.o\n";
        assert_eq!(check(rules, "x.o"), Some(true));
        assert_eq!(check(rules, "keep.o"), Some(false));
        assert_eq!(check("!keep.o\n*.o\n", "keep.o"), Some(true));
        assert_eq!(check("k?ep.o\n!*.o\n", "keep.o"), Some(false));
        assert_eq!(check("keep.o\n!keep.o\n/a/keep.o\n", "a/keep.o"), Some(true));
        assert_eq!(check("keep.o\n!keep.o\n/a/keep.o\n", "b/keep.o"), Some(false));
    }

    #[test]
    fn directories_and_anchors() {
        assert_eq!(check("build/\n", "a/build/"), Some(true));
        assert_eq!(check("build/\n", "a/build"), None);
        assert_eq!(check("/build\n", "build"), Some(true));
        assert_eq!(check("/build\n", "a/build"), None);
        assert_eq!(check("a/b\n", "x/a/b"), None);
        assert_eq!(check("doc/*.txt\n", "doc/a.txt"), Some(true));
        assert_eq!(check("doc/*.txt\n", "doc/x/a.txt"), None);
        assert_eq!(check("**/x\n", "a/b/x"), Some(true));
    }

    #[test]
    fn odd_lines() {
        assert_eq!(check("# x\n\n   \n/\n!\n", "x"), None);
        assert_eq!(check("\\#x\n", "#x"), Some(true));
        assert_eq!(check("\\!x\n", "!x"), Some(true));
        assert_eq!(check("x  \r\n", "x"), Some(true));
        assert_eq!(check("x\\ \n", "x "), Some(true));
        assert_eq!(check("\u{feff}x", "x"), Some(true));
        assert_eq!(check("*.tar.gz\n", "a.tar.gz"), Some(true));
        assert_eq!(check("*.tar.gz\n", "a.gz"), None);
        assert_eq!(check("*.\n", "a."), Some(true));
        assert_eq!(check("*\n", ".x"), Some(true));
    }

    /// Git's `core.ignoreCase`, for which names come in lower case.
    #[test]
    fn folding_case() {
        let hit = |rule: &str, name: &str| {
            let set = RuleSet::parse(rule.as_bytes(), 1, true);
            set.check(&Subject::new(format!("/{name}").as_bytes(), name.len(), false)).is_some()
        };
        assert!(hit("Foo", "foo") && hit("*.O", "x.o") && hit("F?o", "foo") && hit("/D/F*", "d/f"));
        assert!(hit("[A-F]oo", "foo") && !hit("[F]oo", "foo"));
        assert!(!hit("\\Foo", "foo") && !hit("*\\O", "foo") && hit("\\fOO", "foo"));
    }

    /// Patterns for which a known hash is the same would share one slot, and
    /// be compared with every name for which it is the same too.
    #[test]
    fn made_up_names_do_not_collide() {
        for names in made_up_names(1000) {
            if names[0].iter().any(|&b| is_special(b)) {
                continue;
            }
            for star in [&b""[..], b"*"] {
                let text: Vec<u8> = names.iter().flat_map(|n| [star, n, b"\n"].concat()).collect();
                let set = RuleSet::parse(&text, 1, false);
                let table = if star.is_empty() { &set.by_name } else { &set.by_ext };
                let used = table.slots.iter().filter(|s| s.1 != 0).count();
                assert_eq!(used, names.len(), "{:?}", names[0]);
                let path = [b"/", &names[7][..]].concat();
                assert_eq!(set.check(&Subject::new(&path, names[7].len(), false)), Some(true));
            }
        }
    }
}
