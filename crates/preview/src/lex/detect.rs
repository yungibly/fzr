//! Which language a file is in.
use super::langs::{LANGS, Lang, named};
use memchr::{memchr, memmem};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Goes by the file's name, then its first line, then a few tell-tale
/// signs in `head`, the start of its contents.
pub(crate) fn detect(path: &Path, head: &[u8]) -> Option<&'static Lang> {
    let head = &head[..head.len().min(4096)];
    let name = path.file_name().map_or(&b""[..], |n| n.as_bytes());
    let lang = by_name(name);
    let first = head.split(|&b| b == b'\n').next().unwrap_or(b"");
    match lang {
        Some(lang) => Some(settle(lang, name, head, first)),
        None => by_shebang(first).or_else(|| by_content(head, first)),
    }
}

fn by_name(name: &[u8]) -> Option<&'static Lang> {
    let mut name = name;
    for _ in 0..3 {
        let whole = |l: &&Lang| listed(l.names, name);
        if let Some(lang) = LANGS.iter().find(whole) {
            return Some(lang);
        }
        let dot = memchr::memrchr(b'.', name)?;
        let (stem, ext) = (&name[..dot], &name[dot + 1..]);
        // `config.h.in` is a header and `.bashrc.bak` a shell script.
        let wrapped = ["in", "bak", "orig", "old", "dist", "example", "sample", "tmpl", "tpl", "template", "j2", "erb", "local", "new", "default"]
            .iter()
            .any(|w| ext.eq_ignore_ascii_case(w.as_bytes()));
        if wrapped && (ext != b"erb" || memchr(b'.', stem).is_some()) && !stem.is_empty() {
            name = stem;
            continue;
        }
        if let Some(lang) = by_extension(ext) {
            return Some(lang);
        }
        // `Dockerfile.dev`, `Makefile.am`, `Kconfig.debug`, not `profile.txt`.
        let first = &name[..memchr(b'.', name)?];
        let variant = first.first().is_some_and(u8::is_ascii_uppercase) && !matches!(ext, b"txt" | b"TXT");
        return LANGS.iter().find(|l| variant && listed(l.names, first));
    }
    None
}

fn by_extension(ext: &[u8]) -> Option<&'static Lang> {
    let mut lower = [0; 16];
    let lower = lower.get_mut(..ext.len())?;
    // Case tells C from C++ and a few others.
    if let Some(lang) = LANGS.iter().find(|l| listed(l.exts, ext)) {
        return Some(lang);
    }
    lower.copy_from_slice(ext);
    lower.make_ascii_lowercase();
    LANGS.iter().find(|l| listed(l.exts, lower))
}

/// Whether the blank-separated `list` has `word`.
fn listed(list: &str, word: &[u8]) -> bool {
    !word.is_empty() && list.split(' ').any(|w| w.as_bytes() == word)
}

/// The language that a Markdown code block or an interpreter's name means.
pub(super) fn by_word(word: &[u8]) -> Option<&'static Lang> {
    let word = word.to_ascii_lowercase();
    LANGS
        .iter()
        .find(|l| l.name.as_bytes().eq_ignore_ascii_case(&word) || listed(l.words, &word))
        .or_else(|| by_extension(&word))
}

fn by_shebang(line: &[u8]) -> Option<&'static Lang> {
    let line = line.strip_prefix(b"#!")?;
    let mut words = line.split(|b| b.is_ascii_whitespace()).filter(|w| !w.is_empty());
    let base = |w: &'_ [u8]| w.rsplit(|&b| b == b'/').next().unwrap_or(b"").to_vec();
    let mut program = base(words.next()?);
    if program == b"env" {
        // `env -S name -x` and `env VAR=1 name`.
        program = base(words.find(|w| w[0] != b'-' && !w.contains(&b'='))?);
    }
    // `python3.12` is Python.
    let end = program.iter().rposition(|b| !b.is_ascii_digit() && *b != b'.' && *b != b'-');
    by_word(&program[..end? + 1])
}

fn by_content(head: &[u8], first: &[u8]) -> Option<&'static Lang> {
    let text = head.trim_ascii_start();
    let starts = |prefix: &str| {
        text.get(..prefix.len()).is_some_and(|t| t.eq_ignore_ascii_case(prefix.as_bytes()))
    };
    if starts("<?xml") {
        return named("XML");
    }
    if starts("<!doctype html") || starts("<html") {
        return named("HTML");
    }
    if starts("<?php") {
        return named("PHP");
    }
    if starts("diff --git ") || starts("--- a/") || starts("Index: ") || (starts("From ") && has(head, "\ndiff --git ")) {
        return named("Diff");
    }
    if starts("%YAML") || first == b"---" {
        return named("YAML");
    }
    // An editor's note: `-*- mode: python -*-` or `vim: ft=python`.
    for line in head.split(|&b| b == b'\n').take(3) {
        let between = memmem::find(line, b"-*-").and_then(|a| {
            let rest = &line[a + 3..];
            Some(&rest[..memmem::find(rest, b"-*-")?])
        });
        let note = match between {
            Some(note) => memmem::find(note, b"mode:").map_or(note, |n| &note[n + 5..]),
            None if has(line, "vim:") || has(line, "vi:") => {
                let at = memmem::find(line, b"ft=").map(|n| n + 3);
                let Some(at) = at.or_else(|| memmem::find(line, b"filetype=").map(|n| n + 9)) else { continue };
                &line[at..]
            }
            None => continue,
        };
        let note = note.trim_ascii();
        let end = note.iter().position(|b| matches!(b, b' ' | b';' | b':')).unwrap_or(note.len());
        if let Some(lang) = by_word(&note[..end]) {
            return Some(lang);
        }
    }
    let json = matches!(text.first(), Some(b'{' | b'['))
        && matches!(text[1..].trim_ascii_start().first(), Some(b'"' | b'{' | b'['))
        && has(head, "\":");
    if json { named("JSON") } else { None }
}

fn has(s: &[u8], needle: &str) -> bool {
    memmem::find(s, needle.as_bytes()).is_some()
}

/// Settles extensions that several languages share.
fn settle(lang: &'static Lang, name: &[u8], head: &[u8], first: &[u8]) -> &'static Lang {
    let any = |needles: &[&str]| needles.iter().any(|n| has(head, n));
    let other = match lang.name {
        "C" if name.ends_with(b".h") => {
            if any(&["@interface", "@protocol", "@class", "#import"]) {
                "Objective-C"
            } else if any(&["namespace ", "template <", "template<", "class ", "public:", "std::", "constexpr ", "-*- C++ -*-"]) {
                "C++"
            } else {
                return lang;
            }
        }
        "Objective-C" if name.ends_with(b".m") && !any(&["#import", "#include", "@interface", "@implementation", "//", "/*", "@import"]) => "MATLAB",
        // What compilers write for make: `foo.o: foo.c foo.h`.
        "D" if !any(&[";", "{"]) && has(head, ": ") => "Makefile",
        "TypeScript" if first.trim_ascii_start().starts_with(b"<") => "XML",
        "C++" if name.ends_with(b".inc") => {
            if any(&["<?php"]) {
                "PHP"
            } else if any(&["\n.macro", "\n\t.", "\n.text"]) {
                "Assembly"
            } else {
                return lang;
            }
        }
        "Perl" if name.ends_with(b".t") && !any(&["use ", "#!", "my "]) => return by_shebang(first).unwrap_or(lang),
        _ => return lang,
    };
    named(other).unwrap_or(lang)
}
