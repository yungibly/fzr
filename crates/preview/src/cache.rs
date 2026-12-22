//! Recent documents, within a budget of bytes.
use crate::doc::{Doc, Request};
use crate::source::Ident;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) struct Cache {
    files: HashMap<PathBuf, File>,
    bytes: usize,
    budget: usize,
    clock: u64,
}

/// Documents of one version of a file: one per line asked for.
#[derive(Default)]
struct File {
    /// None if the version cannot be told, so it must always be read again.
    ident: Option<Ident>,
    docs: Vec<(Option<usize>, Arc<Doc>)>,
    bytes: usize,
    used: u64,
}

/// What fell out of the cache. Freeing it takes a while, so callers do that
/// after releasing their lock.
#[derive(Default)]
pub(crate) struct Garbage(Vec<Vec<(Option<usize>, Arc<Doc>)>>);

impl Garbage {
    pub fn add(&mut self, doc: Option<Arc<Doc>>) {
        self.0.extend(doc.map(|doc| vec![(None, doc)]));
    }
}

impl Cache {
    pub fn new(budget: usize) -> Self {
        Cache { files: HashMap::new(), bytes: 0, budget, clock: 0 }
    }

    pub fn get(&mut self, r: &Request) -> Option<Arc<Doc>> {
        self.clock += 1;
        let file = self.files.get_mut(&r.path)?;
        file.used = self.clock;
        file.docs.iter().find(|(line, _)| *line == r.line).map(|(_, doc)| doc.clone())
    }

    /// The version that the document for `r`, if there is one, shows.
    pub fn ident(&self, r: &Request) -> Option<Ident> {
        let file = self.files.get(&r.path)?;
        file.docs.iter().any(|(line, _)| *line == r.line).then_some(file.ident)?
    }

    /// Adds a document. Those of other versions of the file go.
    pub fn insert(&mut self, r: &Request, doc: Arc<Doc>, ident: Option<Ident>) -> Garbage {
        self.clock += 1;
        let mut garbage = Garbage::default();
        let size = doc.bytes() + r.path.as_os_str().len();
        if !self.files.contains_key(&r.path) {
            self.files.insert(r.path.clone(), File::default());
        }
        let Some(file) = self.files.get_mut(&r.path) else { return garbage };
        self.bytes -= file.bytes;
        if file.ident != ident || ident.is_none() {
            garbage.0.push(std::mem::take(&mut file.docs));
            file.bytes = 0;
        } else if let Some(i) = file.docs.iter().position(|(line, _)| *line == r.line) {
            let old = file.docs.swap_remove(i);
            file.bytes -= old.1.bytes() + r.path.as_os_str().len();
            garbage.0.push(vec![old]);
        }
        file.ident = ident;
        file.docs.push((r.line, doc));
        file.bytes += size;
        file.used = self.clock;
        self.bytes += file.bytes;
        if self.bytes > self.budget {
            self.evict(&r.path, &mut garbage);
        }
        garbage
    }

    /// Drops the files used longest ago until an eighth of the budget is
    /// free, so that this is not needed again at once. Spares `keep`.
    fn evict(&mut self, keep: &Path, garbage: &mut Garbage) {
        let mut order: Vec<(u64, PathBuf)> =
            self.files.iter().filter(|(p, _)| *p != keep).map(|(p, f)| (f.used, p.clone())).collect();
        order.sort_unstable();
        for (_, path) in order {
            if self.bytes <= self.budget - self.budget / 8 {
                break;
            }
            if let Some(file) = self.files.remove(&path) {
                self.bytes -= file.bytes;
                garbage.0.push(file.docs);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::Line;

    fn doc(bytes: usize) -> Arc<Doc> {
        Arc::new(Doc::new(vec![Line { text: "x".repeat(bytes), spans: Vec::new() }]))
    }

    fn request(name: &str) -> Request {
        Request { path: name.into(), line: None }
    }

    #[test]
    fn the_least_recently_used_goes_first() {
        let ident = Some(Ident::new(&std::fs::metadata("/").unwrap()));
        let mut cache = Cache::new(100_000);
        for name in ["a", "b", "c"] {
            drop(cache.insert(&request(name), doc(30_000), ident));
        }
        assert!(cache.get(&request("a")).is_some());
        drop(cache.insert(&request("d"), doc(30_000), ident));
        let left: Vec<bool> = ["a", "b", "c", "d"].map(|n| cache.get(&request(n)).is_some()).into();
        // Going below seven eighths takes two of them.
        assert_eq!(left, [true, false, false, true]);
        // Something larger than the budget is still kept until the next.
        drop(cache.insert(&request("e"), doc(200_000), ident));
        assert!(cache.get(&request("e")).is_some() && cache.get(&request("d")).is_none());
        drop(cache.insert(&request("f"), doc(10), ident));
        assert!(cache.get(&request("e")).is_none());
        assert_eq!(cache.bytes, cache.files.values().map(|f| f.bytes).sum::<usize>());
    }

    #[test]
    fn versions_do_not_mix() {
        let old = Some(Ident::new(&std::fs::metadata("/").unwrap()));
        let new = Some(Ident::new(&std::fs::metadata("/proc").unwrap()));
        let at = |line| Request { path: "a".into(), line };
        let mut cache = Cache::new(100_000);
        drop(cache.insert(&at(None), doc(1), old));
        drop(cache.insert(&at(Some(5)), doc(1), old));
        assert!(cache.ident(&at(None)) == old && cache.ident(&at(Some(5))) == old);
        assert!(cache.ident(&at(Some(6))).is_none());
        drop(cache.insert(&at(Some(5)), doc(1), new));
        assert!(cache.get(&at(None)).is_none() && cache.get(&at(Some(5))).is_some());
    }
}
