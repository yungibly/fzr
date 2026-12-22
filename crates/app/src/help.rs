//! `--help`, `--version` and the shell integration.
use crate::options::Script;
use std::path::Path;

/// Ported from the usage text in fzf's options.go.
const HELP: &str = include_str!("help.txt");

/// Whether we stand in for fzf, as a link of that name.
fn is_called_fzf() -> bool {
    std::env::args_os().next().is_some_and(|name| Path::new(&name).file_name() == Some("fzf".as_ref()))
}

pub fn text(script: Script) -> &'static str {
    macro_rules! shell {
        ($name:literal) => {
            concat!(include_str!(concat!("../shell/key-bindings.", $name)), "\n", include_str!(concat!("../shell/completion.", $name)))
        };
    }
    match script {
        Script::Help => HELP,
        // Editor plug-ins refuse to work with what looks like an old fzf.
        Script::Version if is_called_fzf() => concat!("0.76.0 (fzr ", env!("CARGO_PKG_VERSION"), ")\n"),
        Script::Version => concat!(env!("CARGO_PKG_VERSION"), "\n"),
        Script::Bash => shell!("bash"),
        Script::Zsh => shell!("zsh"),
        Script::Fish => shell!("fish"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options;

    /// Every option in the text exists, and takes a value where it says so.
    #[test]
    fn options_in_the_help_are_known() {
        let mut seen = 0;
        for line in HELP.lines().take_while(|l| !l.contains("ENVIRONMENT VARIABLES")) {
            let words = line.trim().split("  ").next().unwrap_or("").split(", ");
            for word in words.filter(|w| line.starts_with("    ") && w.starts_with(['-', '+']) && w.len() > 1) {
                let word = word.split(' ').next().unwrap();
                let name = word.split(['=', '[']).next().unwrap();
                if name.starts_with("--") || name.len() == 2 {
                    let e = options::parse(&[name.into()], false).err().unwrap_or_default();
                    assert!(!e.contains("unknown option") && !e.contains("not supported"), "{name}: {e}");
                    assert!(!word.contains("[=") || e.is_empty(), "{name}: {e}");
                    seen += 1;
                }
            }
        }
        assert!(seen > 120, "{seen}");
    }
}
