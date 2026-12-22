# fzr design

fzr is a fuzzy finder with fzf's behaviour and a faster engine. It matches,
ranks and prints exactly as fzf 0.76 does for every option it accepts. An
option it does not support is an error, never silently ignored.

Speed comes from five places: SIMD matching over contiguous text, parallel
ingestion, a walker that knows `.gitignore` and the git index, saved file
lists shown before the walk finishes, and content search and previews that
run in-process.

## Baseline (fzf 0.76.0, 4 cores, 1,630,801 paths, 127 MB)

| step | time |
| --- | --- |
| read the list from stdin | 400 ms |
| query `a` (93% match) | 185 ms |
| query `src` (75% match) | 523 ms |
| query `chrbrowsui` (5% match) | 126 ms |
| query `webkitlayouttest` (20% match) | 899 ms |

## Deliberate differences from fzf

- Output keeps the original bytes of items that are not valid UTF-8. fzf
  prints U+FFFD in their place, which breaks file names.
- With `--ansi`, text keeps its colour when a sequence without effect ends the
  line. fzf drops the colour. Matching and output are the same.
- `fzf-tmux` has no counterpart. The shell integration honours `FZF_TMUX` and
  `FZF_TMUX_OPTS`, but `-d`, `-u`, `-l` and `-r` open a popup at that side of
  the terminal and of that size, not a split pane. Popups are placed as asked.
  `__fzfcmd` prints `fzr --fzf-tmux LAYOUT --`; what stands between the two is
  read as fzf-tmux would read it.
- Previews show control characters, such as `^@` for NUL. fzf leaves them out.
- The list stays as it is until a `reload` has items to show, even if the query
  is edited in the meantime. fzf empties it then.

## Crates

Data flows left to right: a source (`core::ingest`, `walk`, `grep`) appends
chunks to a `Store`; `matcher` turns a `Snapshot` and a query into `Results`;
`app` draws them with `tui` and `preview`.

Signatures below are contracts. Owners may add to them but not change them.

### core
`Chunk`, `ChunkBuilder`, `Store`, `Snapshot`, `Pool`, `Cancel`, `Style`,
`ansi::strip`, `kernel` (scoring contract and scalar reference).

- `Chunk` is immutable once stored, apart from `kill`. Its text is followed by
  `PAD` readable bytes. Aim for about 256 KB of text per chunk.
- `Pool::run` hands out tasks in order; the caller takes part. Workers are
  parked between calls, so a call on an idle pool costs microseconds.
- Reading:

```rust
// core::ingest
pub struct IngestOptions {
    pub delimiter: u8,              // b'\n', or 0 for --read0
    pub ansi: bool,                 // strip colours into Chunk::colors
    pub transform: Option<Transform>, // --with-nth and friends
}
/// Appends display text for one line; returning false drops the line.
pub type Transform = Arc<dyn Fn(&[u8], &mut Vec<u8>) -> bool + Send + Sync>;
/// Reads `fd` to the end into `store`. Regular files are read in parallel.
/// A slow pipe's lines show up within about 10 ms of arriving. `progress` is
/// called after each append, from any thread.
pub fn read_fd(fd: BorrowedFd, store: &Store, opts: &IngestOptions, pool: &Pool,
               cancel: &Cancel, progress: &(dyn Fn() + Sync)) -> io::Result<()>;
```

A pipe that trickles for a long time gets a longer wait, up to 50 ms, so that
it does not fill the store with tiny chunks.

- For callers that poll or fan out: `Store::refresh` updates a snapshot for the
  cost of the new chunks, `Store::trim` frees what `--tail` has passed,
  `Pool::scope` runs tasks that turn up bit by bit, and `Cancel::fd` becomes
  readable on cancellation.

### matcher
```rust
pub struct Options { pub scheme: Scheme, pub exact: bool, pub extended: bool,
    pub case: Case /* Smart|Ignore|Respect */, pub literal: bool, pub algo_v1: bool,
    pub sort: bool, pub tac: bool, pub tiebreak: Vec<Criterion>,
    pub nth: Vec<Range>, pub delimiter: Delimiter }
pub struct Searcher;
impl Searcher {
    pub fn new(opts: Options, pool: Arc<Pool>) -> Self;
    /// None if cancelled. Repeated calls reuse earlier work: chunks already
    /// searched for this query, and the matches of any query this one narrows.
    pub fn search(&mut self, items: &Snapshot, query: &str, cancel: &Cancel) -> Option<Arc<Results>>;
    /// Byte ranges of `text` to highlight, sorted and disjoint.
    pub fn positions(&self, query: &str, text: &[u8]) -> Vec<(u32, u32)>;
}
impl Results {
    pub fn len(&self) -> usize;                 // number of matches
    pub fn get(&self, rank: usize) -> Option<u32>;  // global item index; sorts only what it must
    pub fn write_sorted(&self, f: &mut dyn FnMut(u32)); // all, best first
}
```
`matcher::fields` ports fzf's tokenizer: `Range`, `Delimiter`, field
extraction for `--nth`, `--with-nth`, `--accept-nth` and `{1}` placeholders.

### walk
```rust
pub struct WalkOptions { pub roots: Vec<PathBuf>, pub files: bool, pub dirs: bool,
    pub hidden: bool, pub follow: bool, pub ignore_files: bool /* .gitignore etc. */,
    pub skip: Vec<String> /* as fzf's --walker-skip */, pub cache: bool, pub threads: usize }
pub struct WalkStats { pub seeded: Option<SeedKind> /* Snapshot|GitIndex */, pub added: usize,
    pub removed: usize, pub dirs_read: usize, pub dirs_reused: usize }
/// Appends paths, relative as fzf prints them. A saved list or the git index
/// is appended first if available; the walk then adds what is missing and
/// kills what is gone, so the final set equals a fresh walk.
pub fn list(opts: &WalkOptions, store: &Store, cancel: &Cancel,
            progress: &(dyn Fn() + Sync)) -> io::Result<WalkStats>;
```

### grep
```rust
pub struct GrepOptions { pub regex: bool, pub case: Case, pub word: bool, pub max_per_file: Option<usize> }
pub struct GrepSession;  // keeps the file list and file contents (within a memory budget)
impl GrepSession {
    pub fn new(walk: WalkOptions, pool: Arc<Pool>, memory_budget: usize) -> Self;
    /// Appends items reading `path:line:column:text`, coloured through `Chunk::colors`.
    pub fn search(&self, query: &str, opts: &GrepOptions, store: &Store, cancel: &Cancel,
                  progress: &(dyn Fn() + Sync)) -> Result<GrepStats, GrepError /* e.g. bad regex */>;
}
```

### preview
```rust
pub struct Line { pub text: String, pub spans: Vec<Span> }   // no control characters, tabs expanded
pub struct Doc { pub lines: Vec<Line>, pub truncated: bool, pub focus: Option<usize> }
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Request { pub path: PathBuf, pub line: Option<usize> }
pub struct Previewer;
impl Previewer {
    pub fn new(opts: PreviewOptions, notify: Box<dyn Fn() + Send + Sync>) -> Self;
    /// What is ready now. Never blocks.
    pub fn get(&self, r: &Request) -> Option<Arc<Doc>>;
    /// Load `wanted` first, then `neighbours`. Replaces the previous call's
    /// unfinished work. `notify` runs when `wanted` becomes ready.
    pub fn want(&self, wanted: &Request, neighbours: &[Request]);
}
```
Commands from `--preview` are the app's business and are never run ahead of
time: they may have side effects.

### tui
```rust
pub enum Height { Full, Lines(u16), Percent(u8) /* with an "adaptive" flag for ~ */ }
pub struct TermOptions { pub height: Height, pub min_height: u16, pub mouse: bool, pub clear_on_exit: bool }
pub struct Terminal;   // owns /dev/tty; restores it on drop, panic and fatal signals
impl Terminal {
    pub fn open(opts: TermOptions) -> io::Result<Self>;
    pub fn size(&self) -> (u16, u16);           // columns, rows of the drawing area
    pub fn waker(&self) -> Waker;               // Clone + Send; wake() makes `events` return
    /// Waits for input, a resize, a wake or the deadline.
    pub fn events(&mut self, deadline: Option<Instant>, out: &mut Vec<Event>) -> io::Result<()>;
    pub fn draw(&mut self, f: impl FnOnce(&mut Frame)) -> io::Result<()>; // writes only what changed
    pub fn suspend(&mut self) -> io::Result<()>; pub fn resume(&mut self) -> io::Result<()>; // for execute()
}
impl Frame { pub fn size(&self) -> (u16, u16);
    pub fn put(&mut self, x: u16, y: u16, max_x: u16, text: &str, style: Style) -> u16; // next column
    pub fn fill(&mut self, x: u16, y: u16, w: u16, h: u16, style: Style);
    pub fn cursor(&mut self, at: Option<(u16, u16)>); }
pub enum Event { Key(Key), Mouse(Mouse), Paste(String), Resize, Wake }
```
`tui::line::LineEditor` is the query line with fzf's editing actions.

### app
The `fzr` binary: options, key bindings and actions, layout, the event loop,
`--filter`, and shell integration.

## Working rules

- Touch only the files you own. To get something changed elsewhere, work
  around it and say so in your report.
- The orchestrator commits. Do not run git commands that write.
- Run every build and test through `scripts/build-lock`, with your own
  `CARGO_TARGET_DIR` under the scratch directory you are given. Build
  benchmarks first, then run only the finished binary through
  `scripts/bench-lock`; keep each run under a minute.
- Keep any one process under 2 GB of memory. The machine has 16 GB for
  everyone and no swap, and running out can restart it.
- Support Linux and macOS, x86-64 and aarch64. Every SIMD path needs runtime
  detection or a baseline the target guarantees, and a scalar fallback.
  Check both: `cargo check --target aarch64-apple-darwin` and, for SIMD code,
  tests under `--target aarch64-unknown-linux-gnu` with
  `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc` and
  `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64-static -L /usr/aarch64-linux-gnu"`.
- `unsafe` needs a `// SAFETY:` comment that names the invariant relied on.
- Few dependencies: each must earn its start-up time and build time.
- Comments say what the code cannot. No history, no narration, no TODOs left
  behind. Nothing in the repository mentions the tools or models used.
- Code ported from fzf says so once per file; `NOTICE` carries its licence.
- Report measurements as measured, including the ones that disappoint.
