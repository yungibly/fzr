//! Characters as fzf sees them: decoded one at a time with every invalid byte
//! standing for U+FFFD, classified by Go's tables, lowercased one to one, and
//! with Latin letters reduced to ASCII. Everything here is about characters
//! outside ASCII unless it says otherwise.
use crate::unicode_data::{INFO, LOWER, NORMALIZED};
use fzr_core::kernel::{UPPER, WHITE};

const HAS_LOWER: u8 = 8;
const HAS_NORMALIZED: u8 = 16;
const REPLACEMENT: u32 = 0xFFFD;

/// `INFO` spread out for the basic plane.
static BMP: [u8; 0x10000] = {
    let mut table = [0; 0x10000];
    let mut run = 0;
    while INFO[run] >> 8 < 0x10000 {
        let mut c = INFO[run] >> 8;
        let end = INFO[run + 1] >> 8;
        while c < end && c < 0x10000 {
            table[c as usize] = INFO[run] as u8;
            c += 1;
        }
        run += 1;
    }
    table
};

#[inline]
fn info(c: u32) -> u8 {
    match BMP.get(c as usize) {
        Some(&i) => i,
        None => INFO[INFO.partition_point(|&run| run >> 8 <= c) - 1] as u8,
    }
}

/// Class of a character that is not ASCII.
#[inline]
pub fn class(c: u32) -> u8 {
    info(c) & 7
}

#[inline]
pub fn is_space(c: u32) -> bool {
    if c < 128 { is_ascii_space(c as u8) } else { class(c) == WHITE }
}

#[inline]
pub fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t'..=b'\r')
}

/// The simple lowercase mapping, for any character.
#[inline]
pub fn to_lower(c: u32) -> u32 {
    if c < 128 {
        (c as u8).to_ascii_lowercase() as u32
    } else if info(c) & HAS_LOWER == 0 {
        c
    } else {
        let run = &LOWER[LOWER.partition_point(|r| r.1 < c)];
        c.wrapping_add_signed(run.2)
    }
}

/// The ASCII character fzf takes `c` for, or `c` itself. For any character.
#[inline]
pub fn normalize(c: u32) -> u32 {
    if c < 128 || info(c) & HAS_NORMALIZED == 0 {
        return c;
    }
    match NORMALIZED.binary_search_by_key(&(c as u16), |e| e.0) {
        Ok(i) => NORMALIZED[i].1 as u32,
        Err(_) => c,
    }
}

/// Whether [`to_lower`] and [`normalize`] could turn `c` into ASCII.
#[inline]
pub fn may_become_ascii(c: u32) -> bool {
    c >= 128 && match info(c) {
        i if i & HAS_NORMALIZED != 0 => true,
        i => i & HAS_LOWER != 0 && normalize(to_lower(c)) < 128,
    }
}

/// Whether `text` has a character for which [`may_become_ascii`] holds.
pub fn any_becomes_ascii(mut text: &[u8]) -> bool {
    while let Some(at) = text.iter().position(|b| !b.is_ascii()) {
        let (c, n) = decode_one(&text[at..]);
        if may_become_ascii(c) {
            return true;
        }
        text = &text[at + n..];
    }
    false
}

/// The characters outside ASCII whose lowercase form is `c`, except itself.
fn uppercase_of(c: u32) -> impl Iterator<Item = u32> {
    LOWER.iter().filter_map(move |&(first, last, delta)| {
        let upper = c.wrapping_add_signed(-delta);
        ((first..=last).contains(&upper) && to_lower(upper) == c).then_some(upper)
    })
}

/// Whether no other character has the lowercase form `c`.
pub fn is_only_lowercase_of_itself(c: u32) -> bool {
    uppercase_of(c).next().is_none()
}

/// Whether `c` is the lowercase form of capital letters at most, and not of,
/// say, U+2163, a numeral.
pub fn is_lowercase_of_capitals(c: u32) -> bool {
    uppercase_of(c).all(|upper| class(upper) == UPPER)
}

/// Decodes the character at the start of `b`, which must not be empty.
/// An invalid byte is one U+FFFD.
#[inline]
pub fn decode_one(b: &[u8]) -> (u32, usize) {
    let tail = |i: usize| b.get(i).filter(|&&x| x & 0xC0 == 0x80).map(|&x| (x & 0x3F) as u32);
    let b0 = b[0] as u32;
    let decoded = match b0 {
        0..=0x7F => return (b0, 1),
        0xC2..=0xDF => tail(1).map(|x| ((b0 & 0x1F) << 6 | x, 2)),
        0xE0..=0xEF => tail(1)
            .zip(tail(2))
            .map(|(x, y)| ((b0 & 0xF) << 12 | x << 6 | y, 3))
            .filter(|&(c, _)| c >= 0x800 && !(0xD800..0xE000).contains(&c)),
        0xF0..=0xF4 => tail(1)
            .zip(tail(2))
            .zip(tail(3))
            .map(|((x, y), z)| ((b0 & 7) << 18 | x << 12 | y << 6 | z, 4))
            .filter(|&(c, _)| (0x10000..0x110000).contains(&c)),
        _ => None,
    };
    decoded.unwrap_or((REPLACEMENT, 1))
}

/// Replaces the contents of `out` with the characters of `text`.
pub fn decode(text: &[u8], out: &mut Vec<u32>) {
    out.clear();
    out.reserve(text.len());
    let mut at = 0;
    while at < text.len() {
        let (c, n) = decode_one(&text[at..]);
        out.push(c);
        at += n;
    }
}

/// `text` with every invalid byte replaced by U+FFFD.
pub fn to_valid(text: &[u8]) -> std::borrow::Cow<'_, str> {
    if let Ok(s) = std::str::from_utf8(text) {
        return s.into();
    }
    let mut s = String::with_capacity(text.len() + 16);
    for chunk in text.utf8_chunks() {
        s.push_str(chunk.valid());
        s.extend(chunk.invalid().iter().map(|_| char::REPLACEMENT_CHARACTER));
    }
    s.into()
}

/// What matters about a character when text is divided into grapheme clusters.
#[derive(Clone, Copy, PartialEq)]
enum Cluster {
    Other,
    Extend,
    Spacing,
    Pictograph,
    Prepend,
    Control,
    Joiner,
    Flag,
    /// Hangul: leading consonant, vowel or syllable without a final consonant,
    /// final consonant or syllable with one.
    L,
    V { syllable: bool },
    T { syllable: bool },
}

impl Cluster {
    fn of(c: u32) -> Cluster {
        use Cluster::*;
        match c {
            0..32 | 127 => Control,
            0x200D => Joiner,
            0x1F1E6..=0x1F1FF => Flag,
            0x1100..=0x115F | 0xA960..=0xA97C => L,
            0x1160..=0x11A7 | 0xD7B0..=0xD7C6 => V { syllable: false },
            0x11A8..=0x11FF | 0xD7CB..=0xD7FB => T { syllable: false },
            0xAC00..=0xD7A3 if (c - 0xAC00).is_multiple_of(28) => V { syllable: true },
            0xAC00..=0xD7A3 => T { syllable: true },
            _ => match info(c) >> 5 {
                1 => Extend,
                2 => Spacing,
                3 => Pictograph,
                4 => Prepend,
                5 => Control,
                _ => Other,
            },
        }
    }
}

/// How many characters are drawn together with the first one of `text`, itself
/// included: the length of the first extended grapheme cluster.
pub fn cluster_len(text: &[u32]) -> usize {
    use Cluster::*;
    let mut last = Cluster::of(text[0]);
    // Whether a pictograph after a joiner continues the emoji before it.
    let mut emoji = false;
    for (n, &c) in text.iter().enumerate().skip(1) {
        let this = Cluster::of(c);
        let joined = match (last, this) {
            (Control, _) | (_, Control) => text[n - 1] == 13 && c == 10,
            (_, Extend | Joiner | Spacing) | (Prepend, _) => true,
            (Joiner, Pictograph) => emoji,
            (Flag, Flag) => true,
            (L, L | V { .. } | T { syllable: true }) => true,
            (V { .. }, V { syllable: false } | T { syllable: false }) => true,
            (T { .. }, T { syllable: false }) => true,
            _ => false,
        };
        if !joined {
            return n;
        }
        emoji = this == Joiner && last == Pictograph;
        last = match (last, this) {
            (Pictograph, Extend) => Pictograph,
            (Flag, Flag) => Other,
            _ => this,
        };
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_bytes_decode_one_by_one() {
        let mut out = Vec::new();
        for (text, want) in [
            (&b"a\xE2\x82b"[..], &[0x61, 0xFFFD, 0xFFFD, 0x62][..]),
            (b"\xE2\x82\xAC", &[0x20AC]),
            (b"\xED\xA0\x80", &[0xFFFD; 3]),
            (b"\xC0\xAF", &[0xFFFD; 2]),
            (b"\xF0\x9F\x98\x80\xF0\x9F\x98", &[0x1F600, 0xFFFD, 0xFFFD, 0xFFFD]),
            (b"\xF4\x90\x80\x80", &[0xFFFD; 4]),
            (b"\xE0\x80\x80", &[0xFFFD; 3]),
        ] {
            decode(text, &mut out);
            assert_eq!(out, want, "{text:x?}");
            assert_eq!(to_valid(text).chars().map(|c| c as u32).collect::<Vec<_>>(), want);
        }
    }

    #[test]
    fn case_and_normalisation() {
        let low = |c: char| char::from_u32(to_lower(c as u32)).unwrap();
        assert_eq!(['A', 'É', 'Ж', 'İ', '\u{212A}', 'ß', 'Ɓ', '𐐀', 'ẞ', '日'].map(low),
                   ['a', 'é', 'ж', 'i', 'k', 'ß', 'ɓ', '𐐨', 'ß', '日']);
        let norm = |c: char| char::from_u32(normalize(c as u32)).unwrap();
        assert_eq!(['é', 'É', 'ự', '！', '｡', 'ж', 'z'].map(norm), ['e', 'E', 'u', '!', '.', 'ж', 'z']);
    }

    /// Narrowing a search relies on this: a letter that normalises to a
    /// character without a lowercase form still does so once lowercased. And
    /// lowercasing anything but capitals makes no difference to what is ASCII
    /// in the end.
    #[test]
    fn lowercasing_keeps_normalised_lowercase() {
        for c in 128..0x110000 {
            let n = normalize(c);
            if n < 128 && to_lower(n) == n {
                assert_eq!(normalize(to_lower(c)), n, "{c:x}");
            }
            assert_eq!(may_become_ascii(c), n < 128 || normalize(to_lower(c)) < 128, "{c:x}");
            if class(c) != UPPER && normalize(to_lower(c)) < 128 {
                assert_eq!(normalize(to_lower(c)), n, "{c:x}");
            }
        }
    }

    #[test]
    fn lowercase_of() {
        let only = |c: char| is_only_lowercase_of_itself(c as u32);
        assert!(only('日') && only('\u{301}') && !only('ß') && !only('é') && !only('ж'));
        let capitals = |c: char| is_lowercase_of_capitals(c as u32);
        assert!(capitals('日') && capitals('é') && capitals('ж') && !capitals('ⅳ') && !capitals('ⓐ'));
    }

    #[test]
    fn clusters() {
        let len = |s: &str| cluster_len(&s.chars().map(|c| c as u32).collect::<Vec<_>>());
        for (s, n) in [("ab", 1), ("e\u{301}x", 2), ("한글", 1), ("\u{1112}\u{1161}\u{11ab}\u{1100}", 3),
                       ("👨\u{200D}👩\u{200D}👧x", 5), ("🇫🇷🇩🇪", 2), ("👍🏽 ", 2), ("\u{200D}👩", 1),
                       ("日\u{200D}👩", 2), ("👍🏽\u{200D}👩", 4), ("กำ", 2), ("가\u{11a8}가", 2),
                       ("\u{600}12", 2), ("\t\u{301}", 1), ("\r\n", 2)] {
            assert_eq!(len(s), n, "{s}");
        }
    }
}
