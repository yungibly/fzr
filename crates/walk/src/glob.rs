//! Git's glob patterns, compiled. `*` and `?` stop at slashes, `**` between
//! slashes spans directories, `[...]` knows ranges, negation and classes.
//!
//! Matching takes time proportional to pattern length times text length at
//! worst: when a later star is reached, the earliest way to get there is as
//! good as any, so earlier stars never need another look.

#[derive(Debug)]
enum Token {
    Byte(u8),
    /// `?`: any byte but a slash.
    Any,
    /// A bracket expression, as a set of 256 bits.
    Set(Box<[u64; 4]>),
    /// Any run of bytes without a slash.
    Star,
    /// `**/`: nothing, or anything that ends in a slash.
    Dirs,
    /// Any run of bytes at all.
    Deep,
}

#[derive(Debug)]
pub struct Glob {
    tokens: Vec<Token>,
    fold: bool,
}

impl Glob {
    /// None if the pattern can never match, such as one with an open bracket.
    /// With `fold`, ASCII case is ignored.
    pub fn new(p: &[u8], fold: bool) -> Option<Glob> {
        let mut tokens = Vec::with_capacity(p.len());
        let lower = |b: u8| if fold { b.to_ascii_lowercase() } else { b };
        let mut i = 0;
        while i < p.len() {
            match p[i] {
                b'\\' => {
                    i += 1;
                    // Git does not fold these, though it folds the text: with
                    // `fold`, an escaped capital matches nothing.
                    tokens.push(Token::Byte(*p.get(i)?));
                }
                b'?' => tokens.push(Token::Any),
                b'[' => {
                    let (set, end) = bracket(p, i + 1, fold)?;
                    tokens.push(Token::Set(Box::new(set)));
                    i = end;
                }
                b'*' => {
                    let start = i;
                    while p.get(i + 1) == Some(&b'*') {
                        i += 1;
                    }
                    let rest = &p[i + 1..];
                    let between = (start == 0 || p[start - 1] == b'/')
                        && (rest.is_empty() || rest[0] == b'/' || rest.starts_with(b"\\/"));
                    if i == start || !between {
                        tokens.push(Token::Star);
                    } else if rest.first() == Some(&b'/') {
                        tokens.push(Token::Dirs);
                        i += 1;
                    } else {
                        tokens.push(Token::Deep);
                    }
                }
                b => tokens.push(Token::Byte(lower(b))),
            }
            i += 1;
        }
        Some(Glob { tokens, fold })
    }

    pub fn matches(&self, text: &[u8]) -> bool {
        let toks = &self.tokens[..];
        let (mut p, mut t) = (0, 0);
        // Where to resume when a match fails: the token after the last star,
        // and the first byte that star has not swallowed yet.
        let mut star: Option<(usize, usize)> = None;
        // The same for the last `Dirs` (true) or `Deep` (false).
        let mut deep: Option<(usize, usize, bool)> = None;
        loop {
            match toks.get(p) {
                None if t == text.len() => return true,
                None => {}
                Some(Token::Star) => {
                    p += 1;
                    star = Some((p, t));
                    continue;
                }
                Some(tok @ (Token::Dirs | Token::Deep)) => {
                    p += 1;
                    deep = Some((p, t, matches!(tok, Token::Dirs)));
                    star = None;
                    continue;
                }
                Some(tok) => {
                    if let Some(&b) = text.get(t) {
                        let b = if self.fold { b.to_ascii_lowercase() } else { b };
                        let hit = match tok {
                            Token::Byte(x) => b == *x,
                            Token::Any => b != b'/',
                            Token::Set(s) => s[b as usize / 64] >> (b % 64) & 1 == 1,
                            _ => unreachable!(),
                        };
                        if hit {
                            p += 1;
                            t += 1;
                            continue;
                        }
                    }
                }
            }
            if let Some((sp, st)) = star
                && text.get(st).is_some_and(|&b| b != b'/')
            {
                star = Some((sp, st + 1));
                (p, t) = (sp, st + 1);
                continue;
            }
            star = None;
            let Some((dp, dt, dirs)) = deep else { return false };
            let step = if dirs { text[dt..].iter().position(|&b| b == b'/') } else { Some(0) };
            let Some(next) = step.map(|s| dt + s + 1).filter(|&n| n <= text.len()) else {
                return false;
            };
            deep = Some((dp, next, dirs));
            (p, t) = (dp, next);
        }
    }
}

/// Parses a bracket expression that starts after the `[` at `i`. Returns the
/// set and the index of the closing bracket.
fn bracket(p: &[u8], mut i: usize, fold: bool) -> Option<([u64; 4], usize)> {
    let mut set = [0u64; 4];
    let mut add = |b: u8| set[b as usize / 64] |= 1 << (b % 64);
    let negated = matches!(p.get(i), Some(b'!' | b'^'));
    i += negated as usize;
    // Start of a possible range; 0 when there is none.
    let mut prev = 0;
    // A `]` right after the opening is an ordinary member.
    let mut first = true;
    loop {
        let mut c = *p.get(i)?;
        if c == b']' && !first {
            break;
        }
        first = false;
        if c == b'\\' {
            i += 1;
            c = *p.get(i)?;
            add(c);
            prev = c;
        } else if c == b'-' && prev != 0 && p.get(i + 1).is_some_and(|&n| n != b']') {
            i += 1;
            let mut to = p[i];
            if to == b'\\' {
                i += 1;
                to = *p.get(i)?;
            }
            for b in prev..=to {
                add(b);
                // Text is folded to lower case before it gets here.
                if fold && b.is_ascii_uppercase() {
                    add(b.to_ascii_lowercase());
                }
            }
            prev = 0;
        } else if c == b'[' && p.get(i + 1) == Some(&b':') {
            let start = i + 2;
            let end = start + p[start..].iter().position(|&b| b == b']')?;
            if end == start || p[end - 1] != b':' {
                // Not a class after all.
                add(b'[');
                prev = b'[';
            } else {
                let class = &p[start..end - 1];
                for b in 0..128 {
                    if in_class(b, class, fold)? {
                        add(b);
                    }
                }
                prev = 0;
                i = end;
            }
        } else {
            add(c);
            prev = c;
        }
        i += 1;
    }
    if negated {
        set = set.map(|w| !w);
    }
    // The slash is in the first word.
    set[0] &= !(1 << b'/');
    Some((set, i))
}

/// None for an unknown class.
fn in_class(b: u8, class: &[u8], fold: bool) -> Option<bool> {
    Some(match class {
        b"alnum" => b.is_ascii_alphanumeric(),
        b"alpha" => b.is_ascii_alphabetic(),
        b"blank" => b == b' ' || b == b'\t',
        b"cntrl" => b.is_ascii_control(),
        b"digit" => b.is_ascii_digit(),
        b"graph" => b.is_ascii_graphic(),
        b"lower" => b.is_ascii_lowercase(),
        b"print" => b.is_ascii_graphic() || b == b' ',
        b"punct" => b.is_ascii_punctuation(),
        b"space" => matches!(b, b' ' | b'\t' | b'\n' | b'\r'),
        b"upper" => b.is_ascii_uppercase() || fold && b.is_ascii_lowercase(),
        b"xdigit" => b.is_ascii_hexdigit(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(p: &str, t: &str) -> bool {
        Glob::new(p.as_bytes(), false).is_some_and(|g| g.matches(t.as_bytes()))
    }

    // What git itself does is tested in `tests::git`; these document it.
    #[test]
    fn stars_and_slashes() {
        assert!(m("a*c", "abbc") && m("a*c", "ac") && !m("a*c", "a/c") && !m("a*c", "abcd"));
        assert!(m("*/b", "a/b") && !m("*/b", "a/a/b") && !m("*/b", "b"));
        assert!(m("**/b", "b") && m("**/b", "a/a/b") && !m("**/b", "ab"));
        assert!(m("a/**/b", "a/b") && m("a/**/b", "a/x/y/b") && !m("a/**/b", "a/xb"));
        assert!(m("a/**", "a/x/y") && !m("a/**", "a"));
        assert!(m("a**b", "axxb") && !m("a**b", "a/b"));
        assert!(m("**/a*b/**/c", "x/a/ab/q/c") && !m("**/a*b/**/c", "x/a/ab/q/cc"));
    }

    #[test]
    fn brackets() {
        assert!(m("[a-c]x", "bx") && !m("[a-c]x", "dx") && !m("[!a-c]", "b") && m("[^a-c]", "d"));
        assert!(m("[]-]", "]") && m("[]-]", "-") && !m("[a", "a") && !m("[!a]", "/"));
        assert!(m("[[:digit:]x]", "7") && !m("[[:nope:]x]", "x") && m("[[:x]", ":"));
        assert!(m(r"[\]a]", "]") && m(r"\[a]", "[a]") && !m("a\\", "a\\"));
    }

    #[test]
    fn long_inputs_take_linear_space_and_quadratic_time() {
        let p = "*a".repeat(500) + "b";
        assert!(!m(&p, &"a".repeat(4000)));
        let p = "**/a/".repeat(300) + "b";
        assert!(!m(&p, &"a/".repeat(2000)));
    }
}
