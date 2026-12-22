//! `--help`, `--version` and the shell integration.
use crate::options::Script;

pub fn text(script: Script) -> String {
    match script {
        Script::Version => format!("{}\n", env!("CARGO_PKG_VERSION")),
        _ => String::new(),
    }
}
