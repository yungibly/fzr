//! Tests of the matching code below the level of a search. The cases and
//! expected scores of the first few are fzf's own (src/algo/algo_test.go).
use crate::algo::{Algo, Kind, Match, Needle, Scratch};
use crate::ascii::AsciiTerm;
use crate::chars;
use crate::pattern::{Pattern, Term};
use crate::query::Fast;
use crate::{Case, Options, Scheme};
use fzr_core::kernel::FuzzyKernel;
use fzr_core::{ChunkBuilder, Store};

/// A random number generator that is good enough for making up texts.
pub struct Rng(pub u64);
impl Rng {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        ((self.0 >> 33) as usize) % n
    }
    pub fn pick<'a, T: ?Sized>(&mut self, from: &[&'a T]) -> &'a T {
        from[self.below(from.len())]
    }
    /// Up to `max` pieces in a row.
    pub fn text(&mut self, pieces: &[&str], max: usize) -> String {
        (0..self.below(max + 1)).map(|_| self.pick(pieces)).collect()
    }
}

const ASCII: &[&str] = &["a", "b", "c", "A", "B", "ab", "foo", "Foo", "1", "2", "_", "-", ".", "/", " ", "\t", ",", ":"];
const WIDE: &[&str] = &["a", "b", "B", "/", " ", "é", "É", "e\u{301}", "ß", "ẞ", "K", "Ⅳ", "ⅳ", "日", "本", "İ", "ǅ", "ǆ", "Å", "\u{3000}"];

fn runes(s: &str) -> Vec<u32> {
    s.chars().map(|c| c as u32).collect()
}

struct Case1<'a> {
    case_sensitive: bool,
    normalize: bool,
    text: &'a str,
    needle: &'a str,
}

/// The extent and score of a match, on text as bytes and as characters.
fn find(algo: &Algo, kind: Kind, c: &Case1) -> Found {
    let needle = if c.case_sensitive { c.needle.into() } else { c.needle.to_lowercase() };
    let text = runes(&needle);
    let needle = Needle { kind, text: &text, case_sensitive: c.case_sensitive, normalize: c.normalize };
    let mut scratch = Scratch::default();
    let extent = |m: Match, pos: &[u32]| match pos {
        [] => (m.start, m.end, m.score),
        _ => (*pos.iter().min().unwrap() as usize, *pos.iter().max().unwrap() as usize + 1, m.score),
    };
    let mut pos = Vec::new();
    let wide = algo.find(&runes(c.text)[..], &needle, Some(&mut pos), &mut scratch);
    let wide = wide.map(|m| extent(m, &pos));
    if c.text.is_ascii() {
        let mut pos = Vec::new();
        let ascii = algo.find(c.text.as_bytes(), &needle, Some(&mut pos), &mut scratch);
        assert_eq!(ascii.map(|m| extent(m, &pos)), wide, "{} in {}", c.needle, c.text);
        let score = algo.find(c.text.as_bytes(), &needle, None, &mut scratch).map(|m| m.score);
        assert_eq!(score, wide.map(|w| w.2), "{} in {}", c.needle, c.text);
    }
    wide
}

/// Beginning, end and score of a match.
type Found = Option<(usize, usize, i64)>;

const SPACE: i64 = 10;
const DELIM: i64 = 9;
const WORD: i64 = 8;
const CAMEL: i64 = 7;
const NEXT: i64 = 4;

#[test]
fn fuzzy_like_fzf() {
    let cases: &[(bool, &str, &str, Found)] = &[
        (false, "fooBarbaz1", "oBZ", Some((2, 9, 48 + CAMEL - 3 - 3))),
        (false, "foo bar baz", "fbb", Some((0, 9, 48 + SPACE * 4 - 6 - 4))),
        (false, "/AutomatorDocument.icns", "rdoc", Some((9, 13, 64 + CAMEL + NEXT * 2))),
        (false, "/man1/zshcompctl.1", "zshc", Some((6, 10, 64 + DELIM * 5))),
        (false, "/.oh-my-zsh/cache", "zshc", Some((8, 13, 64 + WORD * 4 - 3 + DELIM))),
        (false, ".vimrc", ".vimrc", Some((0, 6, 96 + SPACE * 7))),
        (false, "/.vimrc", ".vimrc", Some((1, 7, 96 + DELIM * 7))),
        (false, "a.vimrc", ".vimrc", Some((1, 7, 96 + WORD * 7))),
        (false, "ab0123 456", "12356", Some((3, 10, 80 + NEXT * 3 - 3 - 1))),
        (false, "abc123 456", "12356", Some((3, 10, 80 + CAMEL * 4 + NEXT - 3 - 1))),
        (false, "foo/bar/baz", "fbb", Some((0, 9, 48 + SPACE * 2 + DELIM * 2 - 6 - 4))),
        (false, "fooBarBaz", "fbb", Some((0, 7, 48 + SPACE * 2 + CAMEL * 2 - 6 - 2))),
        (false, "foo barbaz", "fbb", Some((0, 8, 48 + SPACE * 3 - 6 - 3))),
        (false, "fooBar Baz", "foob", Some((0, 4, 64 + SPACE * 5))),
        (false, "xFoo-Bar Baz", "foo-b", Some((1, 6, 80 + CAMEL * 4 + WORD * 2))),
        (true, "fooBarbaz", "oBz", Some((2, 9, 48 + CAMEL - 3 - 3))),
        (true, "Foo/Bar/Baz", "FBB", Some((0, 9, 48 + SPACE * 2 + DELIM * 2 - 6 - 4))),
        (true, "FooBarBaz", "FBB", Some((0, 7, 48 + SPACE * 2 + CAMEL * 2 - 6 - 2))),
        (true, "FooBar Baz", "FooB", Some((0, 4, 64 + SPACE * 5))),
        (true, "foo-bar", "o-ba", Some((2, 6, 64 + WORD * 3))),
        (true, "fooBarbaz", "oBZ", None),
        (true, "Foo Bar Baz", "fbb", None),
        (true, "fooBarbaz", "fooBarbazz", None),
    ];
    for (forward, v1) in [(true, true), (true, false), (false, true), (false, false)] {
        let algo = Algo::new(Scheme::Default, forward, v1);
        for &(case_sensitive, text, needle, want) in cases {
            let c = Case1 { case_sensitive, normalize: false, text, needle };
            assert_eq!(find(&algo, Kind::Fuzzy, &c), want, "{needle} in {text}, {forward} {v1}");
        }
    }
}

#[test]
fn direction_matters() {
    let find = |kind, forward, v1, text, needle| {
        let c = Case1 { case_sensitive: false, normalize: false, text, needle };
        find(&Algo::new(Scheme::Default, forward, v1), kind, &c)
    };
    assert_eq!(find(Kind::Fuzzy, true, true, "foobar fb", "fb"), Some((0, 4, 32 + SPACE * 2 - 4)));
    assert_eq!(find(Kind::Fuzzy, false, true, "foobar fb", "fb"), Some((7, 9, 32 + SPACE * 3)));
    assert_eq!(find(Kind::Exact, true, false, "foobar foob", "oo"), Some((1, 3, 32 + NEXT)));
    assert_eq!(find(Kind::Exact, false, false, "foobar foob", "oo"), Some((8, 10, 32 + NEXT)));
    // Searching forwards, a word boundary ends the search for one character.
    assert_eq!(find(Kind::Fuzzy, true, false, "-a a", "a"), Some((1, 2, 16 + WORD * 2)));
    assert_eq!(find(Kind::Fuzzy, false, false, "-a a", "a"), Some((3, 4, 16 + SPACE * 2)));
}

#[test]
fn other_kinds_like_fzf() {
    use Kind::*;
    let foo = 48 + SPACE * 4;
    let cases: &[(Kind, bool, &str, &str, Found)] = &[
        (Exact, true, "fooBarbaz", "oBA", None),
        (Exact, true, "fooBarbaz", "fooBarbazz", None),
        (Exact, false, "fooBarbaz", "oBA", Some((2, 5, 48 + CAMEL + NEXT))),
        (Exact, false, "/AutomatorDocument.icns", "rdoc", Some((9, 13, 64 + CAMEL + NEXT * 2))),
        (Exact, false, "/man1/zshcompctl.1", "zshc", Some((6, 10, 64 + DELIM * 5))),
        (Exact, false, "/.oh-my-zsh/cache", "zsh/c", Some((8, 13, 80 + WORD * 5 + DELIM))),
        (Prefix, true, "fooBarbaz", "Foo", None),
        (Prefix, false, "fooBarBaz", "baz", None),
        (Prefix, false, "fooBarbaz", "Foo", Some((0, 3, foo))),
        (Prefix, false, "foOBarBaZ", "foo", Some((0, 3, foo))),
        (Prefix, false, "f-oBarbaz", "f-o", Some((0, 3, foo))),
        (Prefix, false, " fooBar", "foo", Some((1, 4, foo))),
        (Prefix, false, " fooBar", " fo", Some((0, 3, foo))),
        (Prefix, false, "     fo", "foo", None),
        (Suffix, true, "fooBarbaz", "Baz", None),
        (Suffix, false, "fooBarbaz", "Foo", None),
        (Suffix, false, "fooBarbaz", "baz", Some((6, 9, 48 + NEXT * 2))),
        (Suffix, false, "fooBarBaZ", "baz", Some((6, 9, 48 + CAMEL * 4))),
        (Suffix, false, "fooBarbaz ", "baz", Some((6, 9, 48 + NEXT * 2))),
        (Suffix, false, "fooBarbaz ", "baz ", Some((6, 10, 64 + NEXT * 2 + SPACE))),
        (Equal, false, " foo ", "foo", Some((1, 4, 48 + SPACE * 4))),
        (Equal, false, " food", "foo", None),
        (Boundary, false, "xfoo foox", "foo", None),
        (Boundary, false, "xfoo foo", "foo", Some((5, 8, 48 + SPACE * 2 + SPACE * 2 + 2 * SPACE))),
    ];
    for forward in [true, false] {
        let algo = Algo::new(Scheme::Default, forward, false);
        for &(kind, case_sensitive, text, needle, want) in cases {
            let c = Case1 { case_sensitive, normalize: false, text, needle };
            let found = find(&algo, kind, &c);
            if kind == Boundary {
                // Only the place: parity tests cover the score.
                assert_eq!(found.map(|f| (f.0, f.1)), want.map(|w| (w.0, w.1)), "{needle} in {text}");
            } else {
                assert_eq!(found, want, "{kind:?} {needle} in {text}");
            }
        }
    }
}

#[test]
fn normalised_like_fzf() {
    use Kind::*;
    let (v2, v1) =
        (Algo::new(Scheme::Default, true, false), Algo::new(Scheme::Default, true, true));
    let test = |text, needle, kinds: &[Kind], want| {
        for &kind in kinds {
            let c = Case1 { case_sensitive: false, normalize: true, text, needle };
            assert_eq!(find(&v2, kind, &c), Some(want), "{kind:?} {needle}");
            assert_eq!(find(&v1, kind, &c), Some(want), "{kind:?} {needle}");
        }
    };
    test("Só Danço Samba", "So", &[Fuzzy, Prefix, Exact], (0, 2, 62));
    test("Só Danço Samba", "sodc", &[Fuzzy], (0, 7, 97));
    test("Danço", "danco", &[Fuzzy, Prefix, Suffix, Exact, Equal], (0, 5, 140));
}

#[test]
fn long_text() {
    let mut text = "x".repeat(0x1FFFE);
    text.replace_range(0xFFFF..0x10000, "z");
    let c = Case1 { case_sensitive: true, normalize: false, text: &text, needle: "zx" };
    let algo = Algo::new(Scheme::Default, true, false);
    assert_eq!(find(&algo, Kind::Fuzzy, &c), Some((0xFFFF, 0x10001, 32 + NEXT)));
}

/// Scores recorded from fzf. `FZR_GOLDEN` may name a file with more of them.
#[test]
fn golden_scores() {
    let small = concat!(env!("CARGO_MANIFEST_DIR"), "/../core/tests/data/scores.tsv");
    let file = std::env::var("FZR_GOLDEN").unwrap_or(small.into());
    let data = std::fs::read(&file).expect("no golden scores");
    let mut scratch = Scratch::default();
    let algos = [Scheme::Default, Scheme::Path, Scheme::History].map(|s| Algo::new(s, true, false));
    let mut count = 0;
    for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let fields: Vec<&[u8]> = line.split(|&b| b == b'\t').collect();
        let [scheme, case_sensitive, needle, text, score] = fields[..] else { panic!("bad line") };
        let algo = match scheme {
            b"default" => &algos[0],
            b"path" => &algos[1],
            b"history" => &algos[2],
            _ => panic!("unknown scheme"),
        };
        let needle_text: Vec<u32> = needle.iter().map(|&b| b as u32).collect();
        let needle = Needle {
            kind: Kind::Fuzzy,
            text: &needle_text,
            case_sensitive: case_sensitive == b"true",
            normalize: false,
        };
        let want = std::str::from_utf8(score).unwrap().parse::<i64>().ok();
        let found = algo.find(text, &needle, None, &mut scratch).map(|m| m.score);
        assert_eq!(found, want, "{}", String::from_utf8_lossy(line));
        count += 1;
    }
    assert!(count > 1000);
}

/// The scan over ASCII items against the scalar code, with every kind of term
/// that uses it,
/// both dense and sparse candidates, and matches across item boundaries.
#[test]
fn ascii_scan_agrees() {
    let mut r = Rng(1);
    let mut scratch = Scratch::default();
    let mut found = 0;
    for round in 0..3000 {
        let pieces = if round % 3 == 0 { &ASCII[..5] } else { ASCII };
        let n = 1 + r.below(150);
        let max = [3, 12, 60][r.below(3)];
        let mut b = ChunkBuilder::new();
        (0..n).for_each(|_| b.push(r.text(pieces, max).as_bytes()));
        let chunk = Store::new().push(b);

        let kind = [Kind::Exact, Kind::Exact, Kind::Boundary, Kind::Prefix, Kind::Suffix, Kind::Equal][r.below(6)];
        let case_sensitive = r.below(3) == 0;
        let max = [1, 3, 8][r.below(3)];
        let mut needle = r.text(pieces, max);
        if r.below(2) == 0 {
            // A piece of an item.
            let text = String::from_utf8(chunk.text(r.below(n)).to_vec()).unwrap();
            let from = r.below(text.len() + 1);
            needle = text[from..text.len().min(from + 1 + r.below(12))].into();
        }
        if needle.is_empty() {
            continue;
        }
        if !case_sensitive {
            needle = needle.to_ascii_lowercase();
        }
        let scheme = [Scheme::Default, Scheme::Path, Scheme::History][r.below(3)];
        let algo = Algo::new(scheme, r.below(2) == 0, false);
        let text = runes(&needle);
        let wide = Needle { kind, text: &text, case_sensitive, normalize: true };
        let term = AsciiTerm::new(&algo, kind, needle.as_bytes(), case_sensitive);

        let mut candidates = vec![0u64; n.div_ceil(64)];
        let sparse = r.below(3) == 0;
        for i in 0..n {
            candidates[i / 64] |= ((!sparse || r.below(12) == 0) as u64) << (i % 64);
        }
        let want: Vec<(usize, i64)> = (0..n)
            .filter(|i| candidates[i / 64] >> (i % 64) & 1 == 1)
            .filter_map(|i| Some((i, algo.find(chunk.text(i), &wide, None, &mut scratch)?.score)))
            .collect();
        found += want.len();
        for (name, scan) in AsciiTerm::scans() {
            for scored in [true, false] {
                let mut got = Vec::new();
                scan(&term, &algo, &chunk, &mut candidates.clone(), scored, &mut |i, s| got.push((i, s)));
                got.iter_mut().zip(&want).filter(|_| !scored).for_each(|(g, w)| g.1 = w.1);
                assert_eq!(got, want, "{name} {kind:?} {needle:?} sensitive {case_sensitive} scored {scored} forward {}", algo.forward);
            }
        }
    }
    assert!(found > 10_000, "{found}");
}

/// Terms of a single character are left to the kernel, which has to pick the
/// occurrence that the scalar code picks.
#[test]
fn single_characters_agree() {
    let mut r = Rng(2);
    let mut scratch = Scratch::default();
    for _ in 0..2000 {
        let mut b = ChunkBuilder::new();
        let max = [3, 12, 60, 400][r.below(4)];
        (0..1 + r.below(150)).for_each(|_| b.push(r.text(ASCII, max).as_bytes()));
        let chunk = Store::new().push(b);
        let term = Term {
            kind: r.pick(&[&Kind::Fuzzy, &Kind::Exact]).to_owned(),
            inverse: false,
            text: vec![r.pick(&["a", "b", "f", "A", "1", "_", "-", ".", "/", " ", ","]).as_bytes()[0] as u32],
            alt: None,
            case_sensitive: r.below(2) == 0,
            normalize: true,
        };
        let term = Term { case_sensitive: term.case_sensitive || term.text[0] == 65, ..term };
        let scheme = [Scheme::Default, Scheme::Path, Scheme::History][r.below(3)];
        let algo = Algo::new(scheme, r.below(2) == 0, false);
        let Fast::Kernel(kernel) = Fast::new(&algo, &term) else { panic!("{term:?}") };
        let mut hits = Vec::new();
        kernel.run(&chunk, None, &mut Default::default(), &mut hits);
        let needle = term.needles().next().unwrap();
        let find = |i| Some((i, algo.find(chunk.text(i), &needle, None, &mut scratch)?.score));
        let want: Vec<(usize, i64)> = (0..chunk.len()).filter_map(find).collect();
        let got: Vec<_> = hits.iter().map(|h| (h.item as usize, h.score as i64)).collect();
        assert_eq!(got, want, "{term:?} forward {}", algo.forward);
    }
}

/// The limit holds for all matches, wherever they begin, and is not so high
/// that it would be of no use.
#[test]
fn limit_from_holds() {
    let mut r = Rng(3);
    let (mut s, mut within, mut reached, mut below) = (Scratch::default(), 0, 0, 0);
    for round in 0..300_000 {
        // Few different characters make for runs that compete with gaps.
        let pieces = [&["a", "A", "b", "/"][..], &["a", "b", "c", "-", "1"], ASCII][round % 3];
        let text = r.text(pieces, 16);
        let needle = runes(&r.text(pieces, 6).to_lowercase());
        if needle.is_empty() {
            continue;
        }
        let needle = Needle { kind: Kind::Fuzzy, text: &needle, case_sensitive: false, normalize: true };
        let scheme = [Scheme::Default, Scheme::Path, Scheme::History][r.below(3)];
        let algo = Algo::new(scheme, r.below(2) == 0, false);
        let mut pos = Vec::new();
        let Some(m) = algo.find(text.as_bytes(), &needle, Some(&mut pos), &mut s) else { continue };
        let start = *pos.iter().min().unwrap() as usize;
        for from in 0..text.len() {
            let limit = algo.limit_from(text.as_bytes(), from, &needle, &mut s).unwrap_or(0);
            if from <= start {
                assert!(limit >= m.score, "{needle:?} in {text} from {from}");
                within += 1;
                reached += (limit == m.score) as usize;
            } else {
                below += (limit < m.score) as usize;
            }
        }
    }
    assert!(within > 100_000 && reached > within / 3 && below > 100_000, "{within} {reached} {below}");
}

fn parse(query: &str) -> Vec<Vec<Term>> {
    Pattern::parse(&Options::default(), query).sets
}

/// Kind, inverse, text, case sensitivity.
fn describe(sets: &[Vec<Term>]) -> Vec<Vec<(Kind, bool, String, bool)>> {
    let text = |t: &Term| t.text.iter().map(|&c| char::from_u32(c).unwrap()).collect();
    let term = |t: &Term| (t.kind, t.inverse, text(t), t.case_sensitive);
    sets.iter().map(|s| s.iter().map(term).collect()).collect()
}

#[test]
fn parsing() {
    use Kind::*;
    // From fzf's src/pattern_test.go.
    let all = "aaa 'bbb ^ccc ddd$ !eee !'fff !^ggg !hhh$ | ^iii$ ^xxx | 'yyy | zzz$ | !ZZZ |";
    let t = |kind, inverse, text: &str| (kind, inverse, text.to_string(), text == "ZZZ");
    assert_eq!(
        describe(&parse(all)),
        [
            vec![t(Fuzzy, false, "aaa")],
            vec![t(Exact, false, "bbb")],
            vec![t(Prefix, false, "ccc")],
            vec![t(Suffix, false, "ddd")],
            vec![t(Exact, true, "eee")],
            vec![t(Fuzzy, true, "fff")],
            vec![t(Prefix, true, "ggg")],
            vec![t(Suffix, true, "hhh"), t(Equal, false, "iii")],
            vec![t(Prefix, false, "xxx"), t(Exact, false, "yyy"), t(Suffix, false, "zzz"), t(Exact, true, "ZZZ")],
        ]
    );
    let one = |q| describe(&parse(q)).concat();
    assert!(one("' ^ !' !^").is_empty());
    assert_eq!(one("$"), [t(Fuzzy, false, "$")]);
    assert_eq!(one("a\\ b\\  "), [t(Fuzzy, false, "a b ")]);
    assert_eq!(one("'foo'"), [t(Boundary, false, "foo")]);
    assert_eq!(one("!'foo'"), [t(Boundary, true, "foo")]);
    assert_eq!(one("''"), [t(Exact, false, "'")]);
    assert_eq!(one("^a$"), [t(Equal, false, "a")]);
    assert_eq!(one("| a"), [t(Fuzzy, false, "|"), t(Fuzzy, false, "a")]);
    let exact = Pattern::parse(&Options { exact: true, ..Options::default() }, "a 'b !c !'d");
    let kinds: Vec<Kind> = exact.sets.iter().map(|s| s[0].kind).collect();
    assert_eq!(kinds, [Exact, Fuzzy, Exact, Fuzzy]);
    assert!(one("É")[0].3);
    assert_eq!(parse("é")[0][0].alt, Some(runes("e\u{301}")));
    let ignore = Pattern::parse(&Options { case: Case::Ignore, ..Options::default() }, "FoO");
    assert_eq!(describe(&ignore.sets)[0][0], (Fuzzy, false, "foo".into(), false));
    let literal = Options { extended: false, ..Options::default() };
    assert_eq!(describe(&Pattern::parse(&literal, " a |^b ").sets)[0][0], t(Fuzzy, false, " a |^b "));
}

/// Wherever `narrows` says so, all matches of one query are in the other.
#[test]
fn narrowing_is_sound() {
    let mut r = Rng(7);
    let mut scratch = Scratch::default();
    let (mut narrowed, mut checked) = (0, 0);
    for round in 0..60_000 {
        let pieces = if round % 2 == 0 { WIDE } else { &ASCII[..13] };
        let opts = Options {
            exact: r.below(6) == 0,
            literal: r.below(6) == 0,
            case: [Case::Smart, Case::Smart, Case::Ignore, Case::Respect][r.below(4)],
            ..Options::default()
        };
        let term = |r: &mut Rng| {
            r.pick(&["", "", "", "", "'", "^", "!", "!'"]).to_string() + &r.text(pieces, 3) + r.pick(&["", "", "", "$", "'"])
        };
        let a = [term(&mut r), term(&mut r)].join(r.pick(&[" ", " | "]));
        // What it takes to type or delete a character, or another query.
        let b = match r.below(4) {
            0 => a.chars().take(r.below(a.len() + 1)).collect(),
            1 => a.clone() + r.pick(pieces),
            2 => r.pick(pieces).to_string() + &a,
            _ => term(&mut r),
        };
        let (a, b) = (Pattern::parse(&opts, &a), Pattern::parse(&opts, &b));
        let algo = Algo::new(Scheme::Default, true, r.below(4) == 0);
        for (a, b) in [(&a, &b), (&b, &a)] {
            if a == b || !a.narrows(b) {
                continue;
            }
            narrowed += 1;
            for _ in 0..12 {
                let text = runes(&r.text(pieces, 9));
                let mut matches = |p: &Pattern| {
                    p.find(&algo, &[(&text[..], 0)], false, &mut Vec::new(), None, &mut scratch).is_some()
                };
                if matches(a) {
                    checked += 1;
                    assert!(matches(b), "{a:?}\n{b:?}\n{text:x?}");
                }
            }
        }
    }
    assert!(narrowed > 10_000 && checked > 10_000, "{narrowed} {checked}");
    let narrows = |a: &str, b: &str| {
        let parse = |q| Pattern::parse(&Options::default(), q);
        parse(a).narrows(&parse(b))
    };
    // What people do all the time must not start from scratch.
    for (a, b) in [("ab", "a"), ("ab", ""), ("a b", "a"), ("aB", "a"), ("'abc", "'ab"), ("^ab", "^a"), ("ab !c", "ab"),
                   ("bc$", "c$"), ("'ab", "ab"), ("é", ""), ("caf\u{e9}s", "caf\u{e9}"), ("a", "a | b"), ("!a", "!ab")] {
        assert!(narrows(a, b), "{a} {b}");
    }
    for (a, b) in [("a", "ab"), ("ab", "'ab"), ("a | b", "a"), ("!ab", "!a"), ("'ⅳ", "ⅳ"), ("a", "A")] {
        assert!(!narrows(a, b), "{a} {b}");
    }
}

#[test]
fn boundaries_of_unicode() {
    let algo = Algo::new(Scheme::Default, true, false);
    for (text, needle, found) in [("日本 語", "日本", true), ("日本語", "日本", false), ("«é»", "é", true)] {
        let c = Case1 { case_sensitive: false, normalize: false, text, needle };
        assert_eq!(find(&algo, Kind::Boundary, &c).is_some(), found, "{text}");
    }
    assert_eq!(chars::normalize('é' as u32), 'e' as u32);
}
