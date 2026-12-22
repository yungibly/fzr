//! The files to search, in slots: runs of consecutive files that are loaded
//! and checked for changes together.
use fzr_core::{Cancel, Chunk};
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};

use crate::text::{Budget, Loader, Paths, Source, Stamp, Unit};

/// What loading needs besides the file names.
pub struct Context {
    pub budget: Arc<Budget>,
    pub follow: bool,
    next_id: AtomicUsize,
    /// Slots note their last check as microseconds since then.
    start: Instant,
}

impl Context {
    pub fn new(budget: usize, follow: bool) -> Context {
        Context {
            budget: Arc::new(Budget::new(budget)),
            follow,
            next_id: AtomicUsize::new(0),
            start: Instant::now(),
        }
    }
    /// Units created so far; every unit's id is below that.
    pub fn units(&self) -> usize {
        self.next_id.load(Ordering::Relaxed)
    }
    pub fn now(&self) -> u64 {
        self.start.elapsed().as_micros() as u64 + 1
    }
}

/// Paths as they lie in the list's chunks.
pub struct Names {
    runs: Vec<(Arc<Chunk>, Range<u32>)>,
    len: usize,
}

impl Names {
    pub fn new() -> Names {
        Names { runs: Vec::new(), len: 0 }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn push(&mut self, chunk: &Arc<Chunk>, items: Range<u32>) {
        self.len += items.len();
        self.runs.push((chunk.clone(), items));
    }
    fn locate(&self, mut file: u32) -> (&Chunk, usize) {
        for (chunk, items) in &self.runs {
            if file < items.len() as u32 {
                return (chunk, (items.start + file) as usize);
            }
            file -= items.len() as u32;
        }
        unreachable!("file number out of range")
    }
    pub fn name(&self, file: u32) -> &[u8] {
        let (chunk, i) = self.locate(file);
        chunk.text(i)
    }
    /// Changes whenever a file is taken off the list.
    fn killed(&self) -> u32 {
        self.runs.iter().map(|(c, _)| c.dead_count() as u32).sum()
    }
}

impl Paths for Names {
    fn path(&self, file: u32) -> Option<&[u8]> {
        let (chunk, i) = self.locate(file);
        (!chunk.is_dead(i)).then(|| chunk.text(i))
    }
}

/// The contents of a slot's files at one time.
pub struct Loaded {
    pub units: Vec<Arc<Unit>>,
    pub stamps: Box<[Stamp]>,
}

impl Loaded {
    /// Number of files with text.
    pub fn files(&self) -> usize {
        self.units.iter().flat_map(|u| &u.parts).filter(|p| p.first_line == 1).count()
    }
}

pub struct Slot {
    pub names: Names,
    loaded: Mutex<Option<Arc<Loaded>>>,
    /// When the contents were last known to be current, or 0.
    checked: AtomicU64,
    /// `names.killed()` at that time.
    killed: AtomicU32,
}

impl Slot {
    pub fn new(names: Names) -> Arc<Slot> {
        Arc::new(Slot {
            names,
            loaded: Mutex::new(None),
            checked: AtomicU64::new(0),
            killed: AtomicU32::new(0),
        })
    }

    pub fn source<'a>(&'a self, ctx: &Context) -> Source<'a> {
        Source { paths: &self.names, follow: ctx.follow }
    }

    /// The contents if they are at hand.
    pub fn ready(&self) -> Option<Arc<Loaded>> {
        self.loaded.try_lock().ok()?.clone()
    }

    /// The contents, read now if nobody has yet. None if cancelled.
    pub fn load(&self, ctx: &Context, cancel: &Cancel) -> Option<Arc<Loaded>> {
        let mut slot = self.lock(cancel)?;
        if slot.is_none() {
            self.note_check(ctx);
            let all: Vec<u32> = (0..self.names.len as u32).collect();
            let mut stamps = vec![Stamp::NONE; all.len()].into_boxed_slice();
            let units = self.read(ctx, cancel, &all, &mut stamps)?;
            *slot = Some(Arc::new(Loaded { units, stamps }));
        }
        slot.clone()
    }

    /// Whether files may have changed since `time` without being noticed.
    pub fn unchecked_since(&self, time: u64) -> bool {
        self.checked.load(Ordering::Relaxed) < time
            || self.killed.load(Ordering::Relaxed) != self.names.killed()
    }

    pub fn distrust(&self) {
        self.checked.store(0, Ordering::Relaxed);
    }

    /// Looks for changed files, reads them again and returns the contents.
    /// Units without a changed file stay the same. None if cancelled.
    pub fn refresh(&self, ctx: &Context, cancel: &Cancel) -> Option<Arc<Loaded>> {
        let mut slot = self.lock(cancel)?;
        let old = slot.as_ref()?.clone();
        let source = self.source(ctx);
        let (time, killed) = (ctx.now(), self.names.killed());
        let mut dirty = vec![false; self.names.len];
        for (i, stamp) in old.stamps.iter().enumerate() {
            if i % 16 == 0 && cancel.is_cancelled() {
                return None;
            }
            dirty[i] = !stamp.still(&source.stamp(i as u32));
        }
        if dirty.contains(&true) {
            *slot = Some(Arc::new(self.reload(ctx, cancel, &old, &mut dirty)?));
        }
        self.checked.store(time, Ordering::Relaxed);
        self.killed.store(killed, Ordering::Relaxed);
        slot.clone()
    }

    /// Replaces every unit that holds a dirty file, or would have to.
    fn reload(
        &self,
        ctx: &Context,
        cancel: &Cancel,
        old: &Loaded,
        dirty: &mut [bool],
    ) -> Option<Loaded> {
        let span = |u: &Unit| u.parts[0].file as usize..=u.parts[u.parts.len() - 1].file as usize;
        // Units are in order of their files. Replacing one whole range of
        // files keeps it that way. A large file has several units, so its
        // other units become dirty with the first.
        let mut keep = vec![true; old.units.len()];
        loop {
            let mut grew = false;
            for (u, keep) in old.units.iter().zip(&mut keep) {
                if *keep && dirty[span(u)].contains(&true) {
                    dirty[span(u)].fill(true);
                    (*keep, grew) = (false, true);
                }
            }
            if !grew {
                break;
            }
        }
        let mut stamps = old.stamps.clone();
        let mut units = Vec::new();
        let mut kept = old.units.iter().zip(&keep).filter(|(_, keep)| **keep).peekable();
        let mut file = 0;
        while file < dirty.len() {
            if !dirty[file] {
                file += 1;
                continue;
            }
            while let Some((u, _)) = kept.next_if(|(u, _)| *span(u).start() < file) {
                units.push(u.clone());
            }
            let end = file + dirty[file..].iter().take_while(|d| **d).count();
            let run: Vec<u32> = (file as u32..end as u32).collect();
            // Often the contents turn out to be the same after all. Results
            // from the old unit then stay where they are.
            units.extend(
                self.read(ctx, cancel, &run, &mut stamps)?
                    .into_iter()
                    .map(|new| old.units.iter().find(|u| u.same(&new)).cloned().unwrap_or(new)),
            );
            file = end;
        }
        units.extend(kept.map(|(u, _)| u.clone()));
        Some(Loaded { units, stamps })
    }

    fn read(
        &self,
        ctx: &Context,
        cancel: &Cancel,
        files: &[u32],
        stamps: &mut [Stamp],
    ) -> Option<Vec<Arc<Unit>>> {
        let source = self.source(ctx);
        let mut loader = Loader::new(source, &ctx.budget, &ctx.next_id, cancel);
        for &f in files {
            if cancel.is_cancelled() {
                return None;
            }
            stamps[f as usize] = loader.add(f);
        }
        loader.finish()
    }

    fn note_check(&self, ctx: &Context) {
        self.killed.store(self.names.killed(), Ordering::Relaxed);
        self.checked.store(ctx.now(), Ordering::Relaxed);
    }

    /// Whoever holds the lock may be reading a large file, so waiting for it
    /// has to end when `cancel` does.
    fn lock(&self, cancel: &Cancel) -> Option<std::sync::MutexGuard<'_, Option<Arc<Loaded>>>> {
        loop {
            match self.loaded.try_lock() {
                Ok(g) => return Some(g),
                Err(TryLockError::Poisoned(e)) => return Some(e.into_inner()),
                Err(TryLockError::WouldBlock) if cancel.is_cancelled() => return None,
                Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_micros(100)),
            }
        }
    }
}
