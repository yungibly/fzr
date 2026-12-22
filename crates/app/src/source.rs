//! Where items come from: standard input, a command, the directory walker or
//! a content search. Each load fills a store of its own on its own thread.
use crate::exec::{Shell, TempFile, kill_group, wait};
use crate::options::{self, Options};
use fzr_core::ingest::{IngestOptions, read_fd};
use fzr_core::{Cancel, Pool, Store};
use fzr_grep::{GrepOptions, GrepSession};
use fzr_walk::WalkOptions;
use std::ffi::OsString;
use std::io;
use std::os::fd::AsFd;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

/// Called from any thread when a load has more items, or is done.
pub type Notify = Arc<dyn Fn() + Send + Sync>;

pub enum Input {
    Stdin,
    Command(Job),
    Walk(WalkOptions),
    Grep(Arc<GrepSession>, String, GrepOptions),
}

/// A command line with everything it needs.
pub struct Job {
    pub line: Vec<u8>,
    pub env: Vec<(OsString, OsString)>,
    /// Kept until the command is done.
    pub files: Vec<TempFile>,
}

impl Job {
    pub fn new(line: Vec<u8>) -> Job {
        Job { line, env: Vec::new(), files: Vec::new() }
    }
}

#[derive(Clone)]
pub struct Load {
    /// Distinguishes loads; later ones have greater numbers.
    pub id: u64,
    /// Show nothing of it before it is complete, for `reload-sync`.
    pub sync: bool,
    /// Reading waits if it is too far ahead, see [`Load::taken`].
    pub paced: bool,
    pub store: Arc<Store>,
    state: Arc<State>,
}

#[derive(Default)]
struct State {
    cancel: Cancel,
    done: AtomicBool,
    /// There was more, but a limit was reached.
    limited: AtomicBool,
    error: OnceLock<String>,
    /// The command, as long as it has not been waited for.
    child: Mutex<Option<Child>>,
    lead: Lead,
}

/// How far reading is ahead of whoever takes the items, in bytes.
#[derive(Default)]
struct Lead {
    bytes: Mutex<usize>,
    less: Condvar,
}

/// The most that [`Lead`] may be if there is a limit.
pub const MAX_LEAD: usize = if cfg!(test) { 4 << 20 } else { 64 << 20 };

impl Lead {
    fn wait(&self, read: usize, cancel: &Cancel) {
        let mut bytes = self.bytes.lock().unwrap();
        *bytes += read;
        while *bytes > MAX_LEAD && !cancel.is_cancelled() {
            bytes = self.less.wait_timeout(bytes, Duration::from_millis(50)).unwrap().0;
        }
    }
}

impl State {
    fn stop(&self) {
        self.cancel.cancel();
        if let Some(child) = &*self.child.lock().unwrap() {
            kill_group(child);
        }
    }
}

/// How to read lines, whatever they come from.
#[derive(Clone)]
pub struct Reading {
    pub delimiter: u8,
    pub ansi: bool,
    /// Items are taken one after the other, and only the last ones are kept.
    /// Without a limit, those that wait for that could fill the memory.
    pub paced: bool,
    pub shell: Shell,
    pub pool: Arc<Pool>,
}

impl Reading {
    /// `raw` leaves colours in, for a later step to interpret.
    pub fn new(o: &Options, raw: bool, pool: Arc<Pool>) -> Reading {
        Reading {
            delimiter: if o.read0 { 0 } else { b'\n' },
            ansi: o.ansi && !raw,
            paced: o.ansi && raw && o.tail > 0,
            shell: Shell::new(&o.with_shell),
            pool,
        }
    }

    fn ingest(&self, state: &Arc<State>) -> IngestOptions {
        let state = state.clone();
        IngestOptions {
            delimiter: self.delimiter,
            ansi: self.ansi,
            transform: None,
            pace: self.paced.then(|| Arc::new(move |n| state.lead.wait(n, &state.cancel)) as _),
        }
    }

    /// Reads all of `input` into `store`. An error is one to show to the user.
    fn run(&self, input: Input, store: &Store, state: &Arc<State>, notify: &Notify) -> Result<(), String> {
        let progress = || notify();
        match input {
            Input::Stdin => {
                read_fd(io::stdin().as_fd(), store, &self.ingest(state), &self.pool, &state.cancel, &progress)
                    .map_err(|e| format!("Cannot read standard input: {e}"))
            }
            Input::Command(job) => self.command(job, store, state, notify),
            Input::Walk(options) => fzr_walk::list(&options, store, &state.cancel, &progress)
                .map(drop)
                .map_err(|e| format!("Cannot list files: {e}")),
            Input::Grep(session, query, options) => {
                let stats = session.search(&query, &options, store, &state.cancel, &progress);
                let stats = stats.map_err(|e| e.to_string())?;
                state.limited.store(stats.limited, Ordering::Release);
                Ok(())
            }
        }
    }

    fn command(&self, job: Job, store: &Store, state: &Arc<State>, notify: &Notify) -> Result<(), String> {
        let Job { line, env, files } = job;
        let failed = || format!("Command failed: {}", String::from_utf8_lossy(&line));
        let mut command = self.shell.background(&line, env);
        command.stdin(Stdio::null()).stdout(Stdio::piped());
        let out = {
            // `stop` waits here: nobody would end the command after us.
            let mut slot = state.child.lock().unwrap();
            if state.cancel.is_cancelled() {
                return Ok(());
            }
            let child = slot.insert(command.spawn().map_err(|_| failed())?);
            child.stdout.take().expect("stdout is a pipe")
        };
        let read = read_fd(out.as_fd(), store, &self.ingest(state), &self.pool, &state.cancel, &|| notify());
        drop(out);
        // The process can still run after closing its output.
        let status = wait(&state.child);
        drop(files);
        match status {
            Some(s) if s.success() && read.is_ok() => Ok(()),
            _ => Err(failed()),
        }
    }
}

static NEXT: AtomicU64 = AtomicU64::new(1);

impl Load {
    pub fn start(input: Input, sync: bool, reading: &Reading, notify: Notify) -> Load {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        // If `sync` is set, nobody takes items before they are all there.
        let reading = Reading { paced: reading.paced && !sync, ..reading.clone() };
        let load = Load { id, sync, paced: reading.paced, store: Store::new(), state: Arc::default() };
        let (store, state) = (load.store.clone(), load.state.clone());
        let run = move || {
            if let Err(e) = reading.run(input, &store, &state, &notify) {
                let _ = state.error.set(e);
            }
            state.done.store(true, Ordering::Release);
            notify();
        };
        std::thread::Builder::new().name("load".into()).spawn(run).expect("cannot start a thread");
        load
    }

    /// Reads everything before returning.
    pub fn complete(input: Input, reading: &Reading) -> Load {
        let load = Load { id: 0, sync: true, paced: false, store: Store::new(), state: Arc::default() };
        let quiet: Notify = Arc::new(|| {});
        let reading = Reading { paced: false, ..reading.clone() };
        if let Err(e) = reading.run(input, &load.store, &load.state, &quiet) {
            let _ = load.state.error.set(e);
        }
        load.state.done.store(true, Ordering::Release);
        load
    }

    /// No more items will come. Read this before looking at the store.
    pub fn done(&self) -> bool {
        self.state.done.load(Ordering::Acquire)
    }
    pub fn error(&self) -> Option<&str> {
        self.state.error.get().map(String::as_str)
    }
    pub fn limited(&self) -> bool {
        self.state.limited.load(Ordering::Acquire)
    }
    /// Its items can replace those of the load before it.
    pub fn ready(&self) -> bool {
        self.done() || !self.sync && self.store.total() > 0
    }
    /// How far reading is ahead, to be told to [`Load::taken`] once all that
    /// is in the store by now has been taken.
    pub fn lead(&self) -> usize {
        *self.state.lead.bytes.lock().unwrap()
    }
    pub fn taken(&self, lead: usize) {
        *self.state.lead.bytes.lock().unwrap() -= lead;
        self.state.lead.less.notify_all();
    }
    /// Stops reading, and kills the command if there is one.
    pub fn stop(&self) {
        self.state.stop();
    }
}

/// `contents` is for searching in files. By default, that does not follow
/// symbolic links, to find each line once.
pub fn walk_options(o: &Options, contents: bool) -> WalkOptions {
    let options::Walker { files, dirs, hidden, follow } = o.walker.unwrap_or(options::Walker {
        files: true,
        dirs: false,
        hidden: true,
        follow: !contents,
    });
    WalkOptions {
        roots: o.walker_root.clone(),
        files,
        dirs,
        hidden,
        follow,
        ignore_files: o.ignore_files,
        skip: o.walker_skip.clone(),
        cache: o.cache,
        threads: o.threads,
    }
}

/// `$FZR_DEFAULT_COMMAND`, or fzf's variable if that is unset.
pub fn default_command() -> Option<OsString> {
    let var = |name| std::env::var_os(name);
    var("FZR_DEFAULT_COMMAND").or_else(|| var("FZF_DEFAULT_COMMAND")).filter(|c| !c.is_empty())
}

/// What the finder lists if it is not told otherwise.
pub fn default_input(stdin_is_tty: bool, o: &Options) -> Input {
    use std::os::unix::ffi::OsStringExt;
    if !stdin_is_tty {
        return Input::Stdin;
    }
    match default_command() {
        Some(command) => Input::Command(Job::new(command.into_vec())),
        None => Input::Walk(walk_options(o, false)),
    }
}

/// The most memory for file contents with `--grep`, and for the output of a
/// preview command: an eighth of what the machine has, and no more than 2 GB.
pub fn budget() -> usize {
    // SAFETY: sysconf has no preconditions.
    let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    let total = (pages.max(0) as usize).saturating_mul(size.max(0) as usize);
    (total / 8).clamp(256 << 20, 2 << 30)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn reading() -> Reading {
        Reading { delimiter: b'\n', ansi: false, paced: false, shell: Shell::new("sh -c"), pool: Pool::new(2) }
    }

    fn load(line: &str) -> Load {
        Load::start(Input::Command(Job::new(line.into())), false, &reading(), Arc::new(|| {}))
    }

    fn wait(what: impl Fn() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !what() {
            assert!(Instant::now() < end, "timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn commands_fill_a_store() {
        let l = load("printf 'a\\nb\\n'; echo err >&2; exit 3");
        wait(|| l.done());
        assert_eq!(l.store.total(), 2);
        assert!(l.error().unwrap().starts_with("Command failed: printf"));
        let l = load("echo x");
        wait(|| l.done());
        assert_eq!((l.store.snapshot().text(0), l.error()), (&b"x"[..], None));
    }

    #[test]
    fn stopping_ends_the_command_and_its_children() {
        let file = TempFile::with(b"").unwrap();
        let path = String::from_utf8(file.path().to_vec()).unwrap();
        let l = load(&format!("echo ready; (sleep 1; echo late > {path}) & sleep 30"));
        wait(|| l.store.total() == 1);
        assert!(!l.done() && l.ready());
        l.stop();
        wait(|| l.done());
        std::thread::sleep(Duration::from_millis(1300));
        assert_eq!(std::fs::read(&path).unwrap(), b"");
    }

    #[test]
    fn a_synchronous_load_is_ready_only_when_done() {
        let job = Job::new(b"echo x; sleep 0.3".to_vec());
        let l = Load::start(Input::Command(job), true, &reading(), Arc::new(|| {}));
        wait(|| l.store.total() == 1);
        assert!(!l.ready());
        wait(|| l.ready());
        assert!(l.done());
    }
}
