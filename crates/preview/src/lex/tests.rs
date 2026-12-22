//! `samples.txt` holds text as it should come out: `‹k:fn›` is a keyword.
//! Without the marks it is also what goes in. To add a sample, write it
//! without marks, run `UPDATE_SAMPLES=1 cargo test -p fzr-preview samples`,
//! and check the result by eye.
use super::langs::LANGS;
use super::*;
use fzr_core::Color;
use std::path::Path;

const MARKS: &[(Class, char)] = &[
    (Class::Comment, 'c'),
    (Class::String, 's'),
    (Class::Escape, 'e'),
    (Class::Number, 'n'),
    (Class::Constant, 'C'),
    (Class::Keyword, 'k'),
    (Class::Type, 't'),
    (Class::Function, 'f'),
    (Class::Preproc, 'p'),
    (Class::Variable, 'v'),
    (Class::Tag, 'T'),
    (Class::Attribute, 'a'),
    (Class::Key, 'K'),
    (Class::Heading, 'H'),
    (Class::Strong, 'S'),
    (Class::Emphasis, 'E'),
    (Class::Code, '`'),
    (Class::Link, 'L'),
    (Class::Marker, 'm'),
    (Class::Insert, '+'),
    (Class::Delete, '-'),
    (Class::Hunk, '@'),
];

fn theme() -> Theme {
    let mut theme = Theme::plain();
    for (class, mark) in MARKS {
        theme.set(*class, Style { fg: Color::Indexed(*mark as u8), ..Style::default() });
    }
    theme
}

fn marked(lang: &'static Lang, text: &str) -> String {
    let theme = theme();
    let mut state = lang.start();
    let mut out = String::new();
    for line in text.lines() {
        let mut p = Paint::new(&theme);
        lang.line(line.as_bytes(), &mut state, &mut p);
        let mut at = 0;
        for s in p.spans {
            let Color::Indexed(mark) = s.style.fg else { panic!("a class without a mark") };
            let (start, end) = (s.start as usize, s.end as usize);
            out += &line[at..start];
            out += &format!("‹{}:{}›", mark as char, &line[start..end]);
            at = end;
        }
        out += &line[at..];
        out.push('\n');
    }
    out
}

fn unmarked(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find(['‹', '›']) {
        out += &rest[..i];
        let mark = &rest[i..];
        let skip = if mark.starts_with('‹') { mark.find(':').unwrap() + 1 } else { '›'.len_utf8() };
        rest = &mark[skip..];
    }
    out + rest
}

#[test]
fn samples() {
    const HEAD: &str = "==> ";
    let samples = include_str!("samples.txt");
    let mut updated = String::new();
    let mut wrong = Vec::new();
    for sample in samples.split(HEAD).skip(1) {
        let (name, expected) = sample.split_once('\n').unwrap();
        let source = unmarked(expected);
        let lang = detect(Path::new(name), source.as_bytes()).unwrap_or_else(|| panic!("{name} is in no language"));
        let got = marked(lang, &source);
        for (got, expected) in got.lines().zip(expected.lines()).filter(|(a, b)| a != b) {
            wrong.push(format!("{name}\n   expected {expected}\n   got      {got}"));
        }
        updated += &format!("{HEAD}{name}\n{got}");
    }
    if std::env::var_os("UPDATE_SAMPLES").is_some() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lex/samples.txt");
        std::fs::write(path, updated).unwrap();
        return;
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn languages_are_recognised() {
    let cases: &[(&str, &str, &str)] = &[
        ("x.rs", "", "Rust"),
        ("X.RS", "", "Rust"),
        ("x.C", "", "C++"),
        ("x.c", "", "C"),
        ("x.h", "int f(void);", "C"),
        ("x.h", "namespace a {", "C++"),
        ("x.h", "@interface A", "Objective-C"),
        ("x.m", "#import <A/A.h>", "Objective-C"),
        ("x.m", "function y = f(x)", "MATLAB"),
        ("x.d", "x.o: x.c x.h", "Makefile"),
        ("x.d", "import std.stdio;", "D"),
        ("x.ts", "<?xml version=\"1.0\"?>", "XML"),
        ("config.h.in", "", "C"),
        ("x.html.erb", "", "HTML"),
        ("x.yml.example", "", "YAML"),
        (".bashrc", "", "Shell"),
        ("Makefile", "", "Makefile"),
        ("Makefile.am", "", "Makefile"),
        ("Dockerfile.dev", "", "Dockerfile"),
        ("CMakeLists.txt", "", "CMake"),
        ("Cargo.lock", "", "TOML"),
        (".gitignore", "", "Ignore list"),
        ("run", "#!/usr/bin/env python3\n", "Python"),
        ("run", "#!/usr/bin/env -S deno run\n", "TypeScript"),
        ("run", "#!/usr/bin/env A=1 ruby\n", "Ruby"),
        ("run", "#! /bin/sh -e\n", "Shell"),
        ("run", "#!/usr/bin/python3.12\r\n", "Python"),
        ("run", "# -*- mode: perl -*-\n", "Perl"),
        ("run", "// vim: set ft=cpp:\n", "C++"),
        ("page", "<!DOCTYPE HTML>", "HTML"),
        ("data", "{\n  \"a\": 1}", "JSON"),
        ("fix", "diff --git a/x b/x", "Diff"),
        ("dir.rs/README", "", ""),
        ("README", "Hello, #!/bin/sh", ""),
        ("notes.txt", "", ""),
        ("profile.txt", "", ""),
        ("run", "#!", ""),
        ("", "", ""),
    ];
    for (name, head, expected) in cases {
        let got = detect(Path::new(name), head.as_bytes()).map_or("", |l| l.name);
        assert_eq!(got, *expected, "{name} {head:?}");
    }
}

#[test]
fn extensions_and_names_belong_to_one_language() {
    let mut seen = std::collections::HashMap::new();
    for lang in LANGS {
        for list in [lang.exts, lang.names] {
            for word in list.split(' ').filter(|w| !w.is_empty()) {
                if let Some(other) = seen.insert((list == lang.exts, word), lang.name) {
                    panic!("{word:?} is in both {other} and {}", lang.name);
                }
            }
        }
    }
}

/// Whatever the text, spans must be in order and inside the line, and
/// nothing may panic.
#[test]
fn any_text_will_do() {
    const PIECES: &[&str] = &[
        "\"", "'", "`", "\"\"\"", "'''", "\\", "\\\"", "\\x", "\\u{", "{", "}", "(", ")", "[", "]", "<", ">", "<<",
        "<<EOF", "EOF", "<<'a b'", "/*", "*/", "//", "#", "#!", "#[", "#\"", "r#\"", "\"#", "R\"x(", ")x\"", "--",
        "--[[", "]]", "[=[", "]=]", "=begin", "=end", "=cut", "$", "${", "$(", "$((", "))", "@", "%", "%w[", "%(",
        "~r/", "/", "?", "!", ":", "::", ":+", ";", ",", ".", "..", "=", "==", "+", "-", "*", "**", "_", "|", "&",
        "&&", "&amp;", "^", "~", " ", "  ", "\t", "0", "1.", "1e", "1e+", "0x", ".5", "8'h", "a", "x", "é", "你",
        "\u{301}", "\u{1F600}", "\u{0}", "\u{1b}", "fn", "function", "class", "def", "if", "in", "case", "s", "q",
        "tr", "y", "m", "b", "f", "R", "include", "define", "endef", "RUN", "---", "+++", "```", "~~~", "</script>",
        "<script", "<style>", "<?php", "?>", "<!--", "-->", "<![CDATA[", "]]>", "\\begin{verbatim}", "\\end{", "$$",
        "''", "''$", "{{", "}}", "{-", "-}", "(*", "*)", "@@", "\r", "x=(", "\\(",
    ];
    // SplitMix64: the same text every time.
    let mut seed = 1u64;
    let mut random = |n: usize| {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    };
    let rounds = std::env::var("FUZZ_ROUNDS").map_or(40, |n| n.parse().unwrap());
    let theme = Theme::default();
    let mut line = Vec::new();
    for _ in 0..rounds {
        for lang in LANGS {
            let mut state = if random(4) == 0 { lang.middle() } else { lang.start() };
            for _ in 0..12 {
                line.clear();
                for _ in 0..random(14) {
                    match random(40) {
                        0 => line.push(random(256) as u8),
                        _ => line.extend_from_slice(PIECES[random(PIECES.len())].as_bytes()),
                    }
                }
                let mut p = Paint::new(&theme);
                lang.line(&line, &mut state, &mut p);
                let mut at = 0;
                for s in &p.spans {
                    let text = String::from_utf8_lossy(&line);
                    assert!(at <= s.start && s.start < s.end, "{}: {text:?} {:?}", lang.name, p.spans);
                    at = s.end;
                }
                assert!(at as usize <= line.len(), "{}: {:?}", lang.name, String::from_utf8_lossy(&line));
            }
        }
    }
}

/// Looking ahead from every bracket for a partner that never comes must not
/// take time by the square of a line's length.
#[test]
fn long_lines_take_no_longer_per_byte() {
    let cases = [
        ("Rust", "", "#["), ("PHP code", "", "#["), ("Swift", "", "#"), ("JavaScript", "", "/["),
        ("Ruby", "", "/["), ("Kotlin", "\"", "$("), ("Swift", "\"", "\\("), ("Python", "f\"", "{a"),
        ("PowerShell", "", "-"), ("Shell", "", "a|"), ("Makefile", "\t", "a|"), ("YAML", "", " - "),
        ("Markdown", "", " **a"), ("Markdown", "", "*"), ("reStructuredText", "", ":"), ("TeX", "", "$"),
        ("INI", "", "\\\"key\\\":1,"), ("JavaScript", "", "'\\"), ("Perl", "", "y\\("),
    ];
    let theme = Theme::default();
    for (name, start, piece) in cases {
        let lang = langs::named(name).unwrap();
        let time = |len: usize| {
            let line = start.to_string() + &piece.repeat(len / piece.len());
            let begun = std::time::Instant::now();
            lang.line(line.as_bytes(), &mut lang.start(), &mut Paint::new(&theme));
            begun.elapsed()
        };
        // Ten times the length: a hundred times the time if it is squared.
        let (short, long) = (time(10_000), time(100_000));
        let limit = short * 40 + std::time::Duration::from_secs(1);
        assert!(long < limit, "{name} {piece:?}: {short:?}, then {long:?}");
    }
}
