//! `--history`: the file of earlier queries and the cursor that walks it.
use std::collections::HashMap;
use std::io::ErrorKind;

pub const DEFAULT_MAX: usize = 1000;

/// Ported from fzf's history.go.
#[derive(Clone, Debug)]
pub struct History {
    path: String,
    /// Oldest first; the last entry is the query being typed.
    lines: Vec<String>,
    modified: HashMap<usize, String>,
    pub max_size: usize,
    cursor: usize,
}

impl History {
    pub fn open(path: &str, max_size: usize) -> Result<History, String> {
        let explain = |e: std::io::Error| match e.kind() {
            ErrorKind::PermissionDenied => format!("permission denied: {path}"),
            _ => format!("invalid history file: {e}"),
        };
        let data = match std::fs::read(path) {
            Ok(data) => data,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                write_private(path, b"").map_err(explain)?;
                Vec::new()
            }
            Err(e) => return Err(explain(e)),
        };
        let text = String::from_utf8_lossy(&data);
        let mut lines: Vec<String> = text.trim_matches('\n').split('\n').map(str::to_owned).collect();
        if lines.last().is_some_and(|l| !l.is_empty()) {
            lines.push(String::new());
        }
        Ok(History {
            path: path.to_owned(),
            cursor: lines.len() - 1,
            lines,
            modified: HashMap::new(),
            max_size,
        })
    }

    /// Adds `line` as the newest entry and rewrites the file.
    pub fn append(&mut self, line: &str) -> std::io::Result<()> {
        if line.is_empty() {
            return Ok(());
        }
        *self.lines.last_mut().unwrap() = line.to_owned();
        let extra = self.lines.len().saturating_sub(self.max_size);
        self.lines.drain(..extra);
        self.lines.push(String::new());
        write_private(&self.path, self.lines.join("\n").as_bytes())
    }

    /// Remembers edits to the entry under the cursor for this session only.
    pub fn edit(&mut self, line: String) {
        if self.cursor == self.lines.len() - 1 {
            self.lines[self.cursor] = line;
        } else {
            self.modified.insert(self.cursor, line);
        }
    }

    fn current(&self) -> &str {
        self.modified.get(&self.cursor).unwrap_or(&self.lines[self.cursor])
    }

    pub fn previous(&mut self) -> &str {
        self.cursor = self.cursor.saturating_sub(1);
        self.current()
    }

    pub fn next(&mut self) -> &str {
        self.cursor = (self.cursor + 1).min(self.lines.len() - 1);
        self.current()
    }
}

/// Queries can be private, so a new file is readable by its owner only.
fn write_private(path: &str, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?
        .write_all(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_edits_and_truncates() {
        let dir = crate::exec::tests::scratch("history");
        let path = dir.join("h").to_str().unwrap().to_owned();
        let mut h = History::open(&path, 3).unwrap();
        for q in ["one", "", "two", "three", "four"] {
            h.append(q).unwrap();
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two\nthree\nfour\n");

        let mut h = History::open(&path, 3).unwrap();
        h.edit("typed".into());
        assert_eq!(h.previous(), "four");
        assert_eq!(h.previous(), "three");
        h.edit("three!".into());
        assert_eq!(h.previous(), "two");
        assert_eq!(h.previous(), "two");
        assert_eq!(h.next(), "three!");
        assert_eq!(h.next(), "four");
        assert_eq!(h.next(), "typed");
        assert_eq!(h.next(), "typed");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unusable_file_is_reported() {
        assert!(History::open("/nonexistent/dir/file", 10).unwrap_err().contains("history file"));
    }
}
