//! Splits option strings into words the way fzf does for `FZF_DEFAULT_OPTS`:
//! shell quoting, backslash escapes and `#` comments, but no expansion.

/// Follows go-shellwords (MIT, Copyright (c) 2017 Yasuhiro Matsumoto).
pub fn split(line: &str, comments: bool) -> Result<Vec<String>, String> {
    const INVALID: &str = "invalid command line string";
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let (mut escaped, mut double, mut single) = (false, false, false);
    let (mut backquote, mut dollar, mut comment) = (false, false, false);
    for c in line.chars() {
        if comment {
            comment = c != '\n';
            continue;
        }
        if escaped {
            word.push(match c {
                't' => '\t',
                'n' => '\n',
                c => c,
            });
            escaped = false;
            started = true;
            continue;
        }
        if c == '\\' {
            if single {
                word.push(c);
            } else {
                escaped = true;
            }
            continue;
        }
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if single || double || backquote || dollar {
                word.push(c);
            } else if started {
                words.push(std::mem::take(&mut word));
                started = false;
            }
            continue;
        }
        match c {
            '`' if !single && !double && !dollar => backquote = !backquote,
            ')' if !single && !double && !backquote => dollar = !dollar,
            '(' if !single && !double && !backquote => {
                if !dollar && word.ends_with('$') {
                    dollar = true;
                    word.push('(');
                    continue;
                }
                return Err(INVALID.into());
            }
            '"' if !single && !dollar => {
                started |= double;
                double = !double;
                continue;
            }
            '\'' if !double && !dollar => {
                started |= single;
                single = !single;
                continue;
            }
            ';' | '&' | '|' | '<' | '>' if !(single || double || backquote || dollar) => {
                if c == '>' && word.starts_with(|c: char| c.is_ascii_digit()) {
                    started = false;
                }
                break;
            }
            '#' if comments && word.is_empty() && !single && !double => {
                comment = true;
                continue;
            }
            _ => {}
        }
        started = true;
        word.push(c);
    }
    if escaped || single || double || backquote || dollar {
        return Err(INVALID.into());
    }
    if started {
        words.push(word);
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str) -> Vec<String> {
        split(s, true).unwrap()
    }

    #[test]
    fn quoting_and_escapes() {
        assert_eq!(ok("--a --b 'c d' \"e f\"g h\\ i"), ["--a", "--b", "c d", "e fg", "h i"]);
        assert_eq!(ok("--prompt '' x"), ["--prompt", "", "x"]);
        assert_eq!(ok(r#"--preview "cat '{}'""#), ["--preview", "cat '{}'"]);
        assert_eq!(ok("--bind 'a:execute(ls {})'"), ["--bind", "a:execute(ls {})"]);
    }

    #[test]
    fn comments_and_lines() {
        assert_eq!(ok("--a # rest\n--b\n# all\n--c=#d"), ["--a", "--b", "--c=#d"]);
        assert_eq!(split("a #b", false).unwrap(), ["a", "#b"]);
    }

    #[test]
    fn unbalanced_is_an_error() {
        for s in ["'a", "\"a", "a\\", "a(b)", "`a"] {
            assert!(split(s, true).is_err(), "{s}");
        }
    }
}
