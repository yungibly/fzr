//! The finder at work. One thread owns all state: it handles input, takes
//! over what other threads have found, and draws. It waits for nothing but
//! the next event.
use crate::actions::{self, Action, Kind, Target};
use crate::env::{self, Env};
use crate::exec::{Shell, TempFile};
use crate::items::View;
use crate::jobs::{self, Finished, Jobs, Keep, Prepared, Running};
use crate::keymap::{Event, Gesture, Keymap, Trigger};
use crate::mouse::Mouse;
use crate::options::{Options, PreviewCommand};
use crate::placeholder::{Command, Context};
use crate::preview::locate;
use crate::render::SPINNER_PACE;
use crate::search::{Found, Request, Search};
use crate::source::{self, Input, Job, Load, Notify, Reading};
use crate::state::{Jump, PATIENCE, State, Track};
use crate::theme::Theme;
use fzr_core::Pool;
use fzr_grep::{GrepOptions, GrepSession};
use fzr_matcher::fields::{Delimiter, Template};
use fzr_tui::{self as tui, Key, MouseKind, Terminal, Waker};
use std::collections::VecDeque;
use std::io;
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// How long an adaptive height waits for the input to end, so that the first
/// frame has the right size.
const HEIGHT_PATIENCE: Duration = Duration::from_millis(30);
/// How long a command that everything waits for may take before the screen is
/// updated without its result.
const COMMAND_PATIENCE: Duration = Duration::from_millis(20);
/// How long a key that uses the current item waits for results of the query.
const SEARCH_PATIENCE: Duration = Duration::from_secs(1);
/// Rounds of events that cause events, in case they never end. As fzf.
const MAX_ROUNDS: usize = 10_000;
/// Files next to the cursor that the in-process previewer reads ahead.
const NEIGHBOURS: usize = 4;

pub const OK: i32 = 0;
pub const NO_MATCH: i32 = 1;
pub const ERROR: i32 = 2;
pub const INTERRUPTED: i32 = 130;

/// How the session ends.
#[derive(Debug, Default)]
pub struct Exit {
    pub code: i32,
    /// For standard output.
    pub output: Vec<u8>,
    pub message: Option<String>,
    /// The command to turn into.
    pub become_: Option<(Vec<u8>, Env)>,
}

impl Exit {
    pub fn with(code: i32) -> Exit {
        Exit { code, ..Exit::default() }
    }
}

/// What other threads have for this one.
#[derive(Default)]
pub struct Inbox {
    news: Mutex<News>,
    changed: Condvar,
}

#[derive(Default)]
struct News {
    any: bool,
    found: Option<Found>,
    finished: Vec<Finished>,
    info: Option<String>,
    waker: Option<Waker>,
}

impl Inbox {
    fn post(&self, add: impl FnOnce(&mut News)) {
        let mut news = self.news.lock().unwrap();
        add(&mut news);
        let first = !std::mem::replace(&mut news.any, true);
        let waker = news.waker.clone().filter(|_| first);
        drop(news);
        self.changed.notify_all();
        if let Some(w) = waker {
            w.wake();
        }
    }
    fn take(&self) -> News {
        let mut news = self.news.lock().unwrap();
        let waker = news.waker.clone();
        std::mem::replace(&mut *news, News { waker, ..News::default() })
    }
    fn has_news(&self) -> bool {
        self.news.lock().unwrap().any
    }
    /// Waits for news. Returns whether there are any.
    fn wait(&self, until: Option<Instant>) -> bool {
        let mut news = self.news.lock().unwrap();
        while !news.any {
            news = match until.map(|t| t.saturating_duration_since(Instant::now())) {
                Some(Duration::ZERO) => return false,
                Some(left) => self.changed.wait_timeout(news, left).unwrap().0,
                None => self.changed.wait(news).unwrap(),
            };
        }
        true
    }
}

/// `--grep`: searching contents, or filtering what that found.
pub struct Grep {
    session: Arc<GrepSession>,
    options: GrepOptions,
    /// Typing searches contents.
    pub live: bool,
    /// The query and the prompt of the other mode.
    other: (String, String),
    /// The query whose results are shown or on their way.
    searched: String,
}

/// Effects that wait for the end of the current turn, so that several
/// actions cause one search.
#[derive(Default)]
pub struct Turn {
    /// Search anew.
    pub changed: bool,
    pub reload: Option<(Job, bool)>,
    /// `backward-delete-char` found nothing to delete.
    pub at_eof: bool,
    /// The character that was typed, for `put`.
    pub typed: Option<char>,
    /// Running the result of a background command.
    pub from_job: bool,
    /// Triggers whose actions are being run, to stop recursion.
    pub triggering: Vec<Trigger>,
}

/// What a turn is about.
pub enum Cause {
    /// A key, a gesture or a timer.
    Trigger(Trigger),
    Mouse(tui::Mouse),
    Paste(String),
    /// Things that happened by themselves.
    Events(Vec<Trigger>),
    Finished(Vec<Finished>),
    /// What `wait` held back.
    Released,
}

#[derive(Clone)]
struct Focus {
    load: u64,
    index: u32,
    /// The fields of `--id-nth`.
    key: Option<Vec<u8>>,
}

struct Timer {
    trigger: Trigger,
    every: Duration,
    next: Instant,
}

pub struct App {
    pub s: State,
    pub term: Option<Terminal>,
    pub shell: Shell,
    inbox: Arc<Inbox>,
    search: Search,
    notify: Notify,
    reading: Reading,
    pub load: Load,
    /// Number of the last request to the search thread.
    submitted: u64,
    /// The query of that request.
    query: String,
    /// What the items of the previous load were searched for, if that differs.
    query_before: Option<String>,
    /// The first request with that query.
    query_since: u64,
    pub options: Arc<fzr_matcher::Options>,
    pub view: Option<Arc<View>>,
    /// Items taken out by `exclude`, and the load they are from.
    excluded: (u64, Arc<Vec<u32>>),
    pub keymap: Keymap,
    pub original: Keymap,
    pub default_nth: Vec<fzr_matcher::Range>,
    pub default_with_nth: String,
    pub jobs: Jobs,
    timers: Vec<Timer>,
    /// Events whose actions have not been run.
    queued: Vec<Trigger>,
    focus: Option<Focus>,
    /// The item and the version that the preview shows.
    previewed: Option<(Option<u32>, u64)>,
    pub turn: Turn,
    pub mouse: Mouse,
    pub grep: Option<Grep>,
    pub exit: Option<Exit>,
    /// The info command under way, and the text it was started for.
    info: Option<Running>,
    info_for: Option<(String, u64, Option<u32>)>,
    /// Input that arrived while a command was running.
    early: VecDeque<tui::Event>,
    /// Until all input has been read for the first time, an adaptive height
    /// follows the number of items.
    growing: bool,
    /// Number of items it has room for.
    room: usize,
    zoomed: bool,
}

pub fn matcher_options(o: &Options) -> fzr_matcher::Options {
    let scheme = o.scheme.unwrap_or(fzr_matcher::Scheme::Default);
    fzr_matcher::Options {
        scheme,
        exact: o.exact,
        extended: o.extended,
        case: o.case,
        literal: o.literal,
        algo_v1: o.algo_v1,
        sort: o.sort,
        tac: o.tac,
        tiebreak: o.tiebreak.clone().unwrap_or_else(|| crate::options::default_tiebreak(scheme)),
        nth: o.nth.clone(),
        delimiter: o.delimiter.clone(),
    }
}

pub fn grep_options(o: &Options, g: &crate::options::Grep) -> GrepOptions {
    GrepOptions {
        regex: g.regex,
        word: g.word,
        case: match o.case {
            fzr_matcher::Case::Smart => fzr_grep::Case::Smart,
            fzr_matcher::Case::Ignore => fzr_grep::Case::Ignore,
            fzr_matcher::Case::Respect => fzr_grep::Case::Respect,
        },
        max_per_file: g.max_per_file,
    }
}

pub fn view_of(o: &Options) -> Option<Arc<View>> {
    let (template, _) = o.with_nth.as_ref()?;
    Some(Arc::new(View { template: Some(template.clone()), delimiter: o.delimiter.clone(), ansi: o.ansi }))
}

/// How accepted items and other lines are printed.
pub struct Printer<'a> {
    accept_nth: Option<&'a Template>,
    delimiter: &'a Delimiter,
    end: u8,
}

impl Printer<'_> {
    pub fn new(o: &Options) -> Printer<'_> {
        Printer { accept_nth: o.accept_nth.as_ref(), delimiter: &o.delimiter, end: if o.print0 { 0 } else { b'\n' } }
    }
    pub fn item(&self, text: &[u8], index: u32, out: &mut Vec<u8>) {
        match self.accept_nth {
            Some(template) => template.accept(text, Some(index), self.delimiter, out),
            None => out.extend_from_slice(text),
        }
        out.push(self.end);
    }
    pub fn line(&self, text: &str, out: &mut Vec<u8>) {
        out.extend_from_slice(text.as_bytes());
        out.push(self.end);
    }
}

/// Takes the last `reload` out of the actions for `start`: its command then
/// replaces the usual input instead of the input being read in vain.
fn initial_reload(keymap: &mut Keymap) -> Option<String> {
    let start = Trigger::Event(Event::Start);
    let list = keymap.get(start)?;
    let is_reload = |a: &&Rc<Action>| matches!(a.kind, Kind::Reload | Kind::ReloadSync);
    let command = list.iter().rev().find(is_reload)?.arg.borrow().clone();
    let rest: actions::Actions = list.iter().filter(|a| !is_reload(a)).cloned().collect();
    keymap.0.insert(start, rest);
    Some(command)
}

impl App {
    /// Starts to read and to search. `input` replaces what the options and
    /// the environment say.
    pub fn new(mut o: Options, stdin_is_tty: bool, input: Option<Input>) -> App {
        let pool = Pool::new(o.threads);
        let inbox: Arc<Inbox> = Arc::default();
        let to = inbox.clone();
        let search = Search::start(pool.clone(), Box::new(move |f| to.post(|n| n.found = Some(f))));
        let notify: Notify = Arc::new(search.notify());
        let reading = Reading::new(&o, o.with_nth.is_some(), pool.clone());
        let shell = reading.shell.clone();
        let command = initial_reload(&mut o.keymap);

        let mut grep = None;
        let input = if let Some(input) = input {
            input
        } else if let Some(g) = &o.grep {
            // Reading files begins before anything is typed.
<<<<<<< HEAD
            let session = GrepSession::new(source::walk_options(&o), pool, source::budget());
=======
            let session = GrepSession::new(source::walk_options(&o, true), pool, source::budget());
>>>>>>> origin/docs
            let session = Arc::new(session);
            let options = grep_options(&o, g);
            let other = if o.prompt == "> " {
                o.prompt = "grep> ".into();
                "filter> ".to_owned()
            } else {
                o.prompt.clone()
            };
            let (input, searched) = (Input::Grep(session.clone(), o.query.clone(), options.clone()), o.query.clone());
            grep = Some(Grep { session, options, live: true, other: (String::new(), other), searched });
            input
        } else if let Some(template) = &command {
            let context = Context {
                query: &o.query,
                action: "",
                prompt: &o.prompt,
                delimiter: &o.delimiter,
                shell: &shell,
                separator: if o.print0 { 0 } else { b'\n' },
                current: Vec::new(),
                selected: Vec::new(),
                matched: Vec::new(),
            };
            let (line, files) = Command::parse(template).render(&context, false);
            let env = std::env::vars_os().chain([("FZF_QUERY".into(), o.query.clone().into())]).collect();
            Input::Command(Job { line, env, files })
        } else {
            source::default_input(stdin_is_tty, &o)
        };
        let load = Load::start(input, false, &reading, notify.clone());

        let (options, view) = (Arc::new(matcher_options(&o)), view_of(&o));
        let base = o.base_theme.clone().unwrap_or_else(Theme::for_terminal);
        let now = Instant::now();
        let timers = o.keymap.0.keys().filter_map(|&trigger| match trigger {
            Trigger::Every(ms) => {
                let every = Duration::from_millis(ms.into());
                Some(Timer { trigger, every, next: now + every })
            }
            _ => None,
        });
        let timers = timers.collect();
        let mut app = App {
            keymap: o.keymap.clone(),
            original: o.keymap.clone(),
            default_nth: o.nth.clone(),
            default_with_nth: o.with_nth.as_ref().map_or(String::new(), |t| t.1.clone()),
            growing: o.height.adaptive,
            room: 0,
            zoomed: false,
            s: State::new(o, base, (80, 24)),
            term: None,
            shell,
            inbox,
            search,
            notify,
            reading,
            load,
            submitted: 0,
            query: String::new(),
            query_before: None,
            query_since: 0,
            options,
            view,
            excluded: Default::default(),
            jobs: Jobs::default(),
            timers,
            queued: Vec::new(),
            focus: None,
            previewed: None,
            turn: Turn::default(),
            mouse: Mouse::default(),
            grep,
            exit: None,
            info: None,
            info_for: None,
            early: VecDeque::new(),
        };
        app.s.calm = app.grep.is_some();
        app.submit();
        app
    }

    // Searching.

    /// Asks for new results.
    pub fn submit(&mut self) {
        let s = &self.s;
        let query = match &s.query_override {
            Some(query) => query,
            None if s.paused => &self.query,
            None => s.line.as_str(),
        };
        let changed = *query != self.query;
        if changed {
            self.query = query.to_owned();
            self.query_before = None;
        }
        let live = self.grep.as_ref().is_some_and(|g| g.live);
        let query = if live { String::new() } else { self.query.clone() };
        self.submitted = self.search.submit(Request {
            load: self.load.clone(),
            query_before: self.query_before.clone().filter(|_| !live).unwrap_or_else(|| query.clone()),
            query,
            options: self.options.clone(),
            view: self.view.clone(),
            header_lines: s.o.header_lines.min(u32::MAX as usize) as u32,
            tail: s.o.tail,
            excluded: self.excluded.clone(),
            rows: s.offset + s.rows() + 1,
        });
        if changed {
            self.query_since = self.submitted;
        }
    }

    /// Enter right after the last letter means the results for all that was
    /// typed, not those that happen to be on the screen.
    fn catch_up(&mut self, key: Trigger) {
        use Kind::{Accept, AcceptNonEmpty, AcceptOrPrintQuery, Become, Execute, ExecuteSilent};
        // What `transform` prints may well be `accept`.
        let uses_item = |a: &Rc<Action>| {
            let runs = matches!(a.kind, Become | Execute | ExecuteSilent | Kind::Transform(Target::Actions));
            runs || matches!(a.kind, Accept | AcceptNonEmpty | AcceptOrPrintQuery)
        };
        let expected = self.s.o.expect.iter().any(|e| e.0 == key);
        if !expected && !self.keymap.get(key).is_some_and(|list| list.iter().any(uses_item)) {
            return;
        }
        let until = Instant::now() + SEARCH_PATIENCE;
        while self.exit.is_none() && !self.has_caught_up() && self.inbox.wait(Some(until)) {
            self.read_inbox();
            self.settle();
        }
    }

    fn has_caught_up(&self) -> bool {
        // Until a content search finds something, the list is that of the
        // search before it.
        let live = self.grep.as_ref().is_some_and(|g| g.live);
        self.s.found.as_ref().is_some_and(|f| f.request >= self.query_since && (!live || f.load == self.load.id))
    }

    fn start_load(&mut self, input: Input, sync: bool) {
        self.load.stop();
        self.load = Load::start(input, sync, &self.reading, self.notify.clone());
        self.s.begin_reading();
        if self.s.paused {
            let query = std::mem::take(&mut self.query);
            self.query_before.get_or_insert(query);
        }
    }

    pub fn exclude(&mut self, items: &[u32]) {
        let Some(load) = self.s.found.as_ref().map(|f| f.load) else { return };
        if self.excluded.0 != load {
            self.excluded = (load, Arc::default());
        }
        Arc::make_mut(&mut self.excluded.1).extend_from_slice(items);
        self.turn.changed = true;
    }

    /// `ctrl-g` in `--grep`: switches between searching contents and
    /// filtering the results.
    pub fn toggle_grep(&mut self) {
        let Some(g) = &mut self.grep else { return };
        g.live = !g.live;
        let query = std::mem::replace(&mut g.other.0, self.s.line.as_str().to_owned());
        self.s.line.set(&query);
        std::mem::swap(&mut g.other.1, &mut self.s.o.prompt);
        self.turn.changed = true;
    }

    /// Takes over new results.
    fn apply(&mut self, found: Found) {
        if found.load == self.load.id {
            self.query_before = None;
        }
        let (old, applied) = self.s.apply(found, self.submitted, &self.load);
        // The actions below find the cursor on an item if there is one.
        self.arrange();
        if let Some(old) = old {
            self.search.discard(old);
        }
        if applied.loaded {
            self.queue(Event::Load);
            self.growing = false;
        }
        if applied.released {
            self.turn(Cause::Released);
        }
        if !self.s.reading {
            match self.s.matched() {
                0 => self.queue(Event::Zero),
                1 => self.queue(Event::One),
                _ => {}
            }
        }
        self.queue(Event::Result);
        if !self.s.reading {
            self.queue(Event::ResultFinal);
        }
    }

    fn queue(&mut self, e: Event) {
        if self.keymap.has(e) {
            self.queued.push(Trigger::Event(e));
        }
    }

    // Commands.

    /// Row of the terminal where the area begins, if it is at the bottom.
    fn top(&self) -> i32 {
        self.term.as_ref().map_or(0, |t| t.terminal_size().1 as i32 - t.size().1 as i32)
    }

    pub fn environ(&self, for_preview: bool) -> Env {
        self.s.environ(for_preview, self.top())
    }

    /// The command line for a template, or `None` if it needs an item and
    /// there is none.
    pub fn render(&self, template: &str, all_selected: bool) -> Option<(Vec<u8>, Vec<TempFile>)> {
        let command = Command::parse(template);
        let [current, selected, matched] = self.s.arguments(&command, all_selected)?;
        Some(command.render(&self.context(current, selected, matched), all_selected))
    }

    fn context<'a>(
        &'a self,
        current: Vec<crate::placeholder::Item<'a>>,
        selected: Vec<crate::placeholder::Item<'a>>,
        matched: Vec<crate::placeholder::Item<'a>>,
    ) -> Context<'a> {
        // Only commands print the name of the last action.
        Context {
            query: self.s.line.as_str(),
            action: &self.s.action_name,
            prompt: &self.s.o.prompt,
            delimiter: &self.s.o.delimiter,
            shell: &self.shell,
            separator: if self.s.o.print0 { 0 } else { b'\n' },
            current,
            selected,
            matched,
        }
    }

    /// As `render`, but for commands that run in any case: without an item,
    /// placeholders vanish.
    pub fn prepare(&self, template: &str) -> Prepared {
        let (line, files) = self.render(template, false).unwrap_or_else(|| {
            Command::parse(template).render(&self.context(Vec::new(), Vec::new(), Vec::new()), false)
        });
        Prepared { line, env: self.environ(false), files }
    }

    /// Runs a command and returns what it prints. Input that arrives in the
    /// meantime is kept, except that ctrl-c ends the command.
    pub fn capture(&mut self, job: Prepared, keep: Keep) -> String {
        // Nobody looks at this any more if the command has been given up.
        let captured: Arc<Mutex<Option<String>>> = Arc::default();
        let (to, slot) = (self.inbox.clone(), captured.clone());
        let done = move |output| to.post(|_| *slot.lock().unwrap() = Some(output));
        let running = jobs::run(&self.shell, job, keep, false, done);
        let patience = Instant::now() + COMMAND_PATIENCE;
        let mut drawn = false;
        loop {
            {
                // Everything else stays there for later.
                let mut news = self.inbox.news.lock().unwrap();
                if let Some(output) = captured.lock().unwrap().take() {
                    return output;
                }
                news.any = false;
            }
            let until = (!drawn).then_some(patience);
            if !drawn && Instant::now() >= patience {
                drawn = true;
                self.arrange();
                let _ = self.draw();
            }
            let Some(term) = &mut self.term else {
                self.inbox.wait(until);
                continue;
            };
            let mut events = Vec::new();
            if let Err(e) = term.events(until, &mut events) {
                running.stop();
                self.fail(&e);
                return String::new();
            }
            let mut stopped = false;
            for e in events {
                match e {
                    tui::Event::Wake => {}
                    tui::Event::Key(k) if k == Key::ctrl('c') => stopped = true,
                    tui::Event::Resize => {
                        self.resized();
                        drawn = false;
                    }
                    e => self.early.push_back(e),
                }
            }
            if stopped {
                // What the command has started can go on, and keep its output open.
                running.stop();
                self.inbox.post(|_| {});
                return String::new();
            }
        }
    }

    /// `execute`: gives the terminal to a command until it is done.
    pub fn execute(&mut self, line: &[u8]) {
        let mut command = self.shell.command(line);
        command.env_clear().envs(self.environ(false));
        if let Some(term) = &mut self.term
            && let Err(e) = term.suspend()
        {
            return self.fail(&e);
        }
        use io::IsTerminal;
        if let Ok(tty) = tui::open_tty(false) {
            command.stdin(tty);
        }
        if !io::stdout().is_terminal()
            && let Ok(tty) = tui::open_tty(true)
        {
            command.stdout(tty);
        }
        if !io::stderr().is_terminal()
            && let Ok(tty) = tui::open_tty(true)
        {
            command.stderr(tty);
        }
        if let Ok(mut child) = command.spawn() {
            let _ = child.wait();
        }
        if let Some(term) = &mut self.term
            && let Err(e) = term.resume()
        {
            return self.fail(&e);
        }
        self.resized();
    }

    /// ctrl-z.
    pub fn stop(&mut self) {
        if let Some(term) = &mut self.term
            && let Err(e) = term.stop()
        {
            self.fail(&e);
        }
    }

    pub fn toggle_zoom(&mut self) {
        self.zoomed = !self.zoomed;
        if let Some(term) = &mut self.term
            && !self.s.fullscreen
            && term.zoom(self.zoomed).is_ok()
        {
            self.resized();
            self.arrange();
            self.queue(Event::Resize);
        }
    }

    fn fail(&mut self, e: &io::Error) {
        self.exit = Some(match e.kind() {
            io::ErrorKind::Interrupted => Exit::with(INTERRUPTED),
            _ => Exit { message: Some(e.to_string()), ..Exit::with(ERROR) },
        });
    }

    // Previews.

    /// Shows what the command says about the current item.
    pub fn refresh_preview(&mut self, command: &PreviewCommand) {
        if *command == PreviewCommand::None || !self.s.previews() {
            return;
        }
        let inbox = self.inbox.clone();
        let wake = Arc::new(move || inbox.post(|_| {}));
        let template = match command {
            PreviewCommand::Shell(template) => template,
            _ => {
                let Some(wanted) = self.request_at(self.s.cursor) else { return self.s.preview.clear() };
                let near = (1..=NEIGHBOURS).flat_map(|d| [self.s.cursor.checked_add(d), self.s.cursor.checked_sub(d)]);
                let near: Vec<_> = near.flatten().filter_map(|p| self.request_at(p)).collect();
                let offset = (!self.s.window().scroll.is_empty()).then(|| self.scroll_offset());
                let rows = self.s.areas.preview.map_or(0, |p| p.inner.h.max(0) as usize);
                return self.s.preview.show(wanted, &near, offset, rows, wake);
            }
        };
        let Some((line, files)) = self.render(template, false) else { return self.s.preview.clear() };
        let (env, offset) = (self.environ(true), self.scroll_offset());
        self.s.preview.run(&self.shell, &line, env, files, offset, wake);
    }

    fn request_at(&self, position: usize) -> Option<fzr_preview::Request> {
        let index = self.s.at(position)?;
        Some(locate(&self.s.output(index), self.grep.is_some()))
    }

    /// Where `+SCROLL` in `--preview-window` says to begin.
    pub fn scroll_offset(&self) -> usize {
        let Some(area) = &self.s.areas.preview else { return 0 };
        let window = self.s.window();
        let current: Vec<_> = self.s.current().into_iter().collect();
        let item = |i: u32| crate::placeholder::Item { index: Some(i), text: self.s.output(i) };
        let context = self.context(current.into_iter().map(item).collect(), Vec::new(), Vec::new());
        let (text, _files) = Command::parse(&window.scroll).render(&context, false);
        crate::preview::scroll_offset(&text, (area.inner.h.max(0) as usize).saturating_sub(window.header_lines))
    }

    // Turns.

    /// Handles one thing that has happened, and everything it leads to.
    pub fn turn(&mut self, cause: Cause) {
        let was_blocked = self.s.waiting.since.is_some();
        let typed_query = self.s.line.as_str().to_owned();
        let version = self.s.version;
        let outer = std::mem::take(&mut self.turn);
        let trigger = match &cause {
            Cause::Trigger(t) => Some(*t),
            Cause::Mouse(tui::Mouse { kind: MouseKind::Up { double: true, .. }, .. }) => {
                Some(Trigger::Mouse(Gesture::DoubleClick))
            }
            _ => None,
        };
        if let Some(Trigger::Key(k)) = trigger {
            self.s.last_active = Instant::now();
            self.s.last_key = k.to_string();
            self.turn.typed = k.typed();
        }
        let expected = trigger.and_then(|t| self.s.o.expect.iter().find(|e| e.0 == t));
        if let Some(name) = expected.map(|e| e.1.clone()).filter(|_| !was_blocked) {
            self.s.pressed = name;
            return self.accept();
        }
        let by_itself = matches!(cause, Cause::Events(_) | Cause::Finished(_) | Cause::Released);
        if self.s.jump != Jump::Off && !matches!(cause, Cause::Released) {
            let mode = std::mem::take(&mut self.s.jump);
            let label = self.turn.typed.filter(|_| !by_itself);
            let chosen = label.and_then(|c| self.s.o.jump_labels.chars().position(|l| l == c));
            let chosen = chosen.filter(|n| *n < self.s.rows() && n + self.s.offset < self.s.len());
            if let Some(n) = chosen {
                self.s.cursor = self.s.offset + n;
            }
            self.run_event(if chosen.is_some() { Event::Jump } else { Event::JumpCancel });
            if chosen.is_some() && mode == Jump::Accept && self.exit.is_none() {
                self.accept();
            }
            if by_itself {
                self.run_cause(cause);
            }
        } else {
            self.run_cause(cause);
        }

        // Actions have already undone what they did to a hidden query.
        let edited = typed_query != self.s.line.as_str();
        self.turn.changed |= edited;
        if edited {
            self.run_event(Event::Change);
        }
        if self.turn.at_eof {
            self.run_event(Event::BackwardEof);
        }
        if version != self.s.version {
            self.run_event(Event::Multi);
        }
        if edited
            && self.s.previews()
            && let PreviewCommand::Shell(c) = &self.s.preview.command
            && Command::parse(c).needs().query
        {
            self.s.version += 1;
        }
        self.dispatch();
        self.turn = outer;
    }

    fn run_cause(&mut self, cause: Cause) {
        match cause {
            Cause::Trigger(t) => match (self.keymap.get(t).cloned(), self.turn.typed) {
                (Some(list), _) => self.run(&list),
                (None, Some(c)) => self.run(&[Action::new(Kind::Insert(c))]),
                _ => {}
            },
            Cause::Mouse(m) => self.on_mouse(m),
            Cause::Paste(text) => {
                self.s.last_active = Instant::now();
                if !self.s.o.no_input && !self.s.following.blocked && self.s.waiting.since.is_none() {
                    self.s.line.paste(&text);
                    self.s.query_override = None;
                }
            }
            Cause::Events(list) => {
                let list: Vec<_> = list.iter().filter_map(|t| self.keymap.get(*t)).flat_map(|a| a.to_vec()).collect();
                self.run(&list);
            }
            Cause::Finished(list) => {
                self.turn.from_job = true;
                for f in list {
                    if let Some(((Kind::BgTransform(target), _), typed)) = self.jobs.finish(f.id) {
                        self.turn.typed = typed;
                        self.guarded(|app| app.assign(target, f.output, None));
                    }
                }
                self.turn.from_job = false;
                self.turn.typed = None;
            }
            Cause::Released => {
                let pending = std::mem::take(&mut self.s.waiting.pending);
                self.run(&pending);
            }
        }
    }

    fn run_event(&mut self, e: Event) {
        if self.exit.is_none()
            && let Some(list) = self.keymap.get(Trigger::Event(e)).cloned()
        {
            self.run(&list);
        }
    }

    /// Runs a list of actions, and those for `focus` if they move the cursor.
    pub fn run(&mut self, list: &[Rc<Action>]) {
        let query = self.s.line.as_str().to_owned();
        let mut list = list.to_vec();
        for _ in 0..MAX_ROUNDS {
            let before = self.s.current();
            for (i, action) in list.iter().enumerate() {
                let blocked = self.s.waiting.since.is_some();
                let rest = &list[i + 1..];
                if action.kind == Kind::Wait {
                    if blocked {
                        if self.turn.from_job {
                            self.s.waiting.pending.extend_from_slice(rest);
                        }
                        return;
                    }
                    let edited = query != self.s.line.as_str();
                    if self.turn.changed || self.turn.reload.is_some() || self.s.searching || edited {
                        self.s.waiting.since = Some(Instant::now());
                        self.s.waiting.pending = rest.to_vec();
                        return;
                    }
                    continue;
                }
                self.act(action);
                if !blocked && self.s.waiting.since.is_some() {
                    // A nested list has begun to wait.
                    self.s.waiting.pending.extend_from_slice(rest);
                    return;
                }
                if self.exit.is_some() {
                    return;
                }
            }
            if self.s.following.blocked || self.s.current() == before {
                return;
            }
            let Some(on_focus) = self.keymap.get(Trigger::Event(Event::Focus)) else { return };
            list = on_focus.to_vec();
            self.focus = self.current_focus();
        }
    }

    /// Starts what the turn asked for.
    fn dispatch(&mut self) {
        let mut anew = self.turn.changed;
        if let Some((job, sync)) = self.turn.reload.take() {
            self.start_load(Input::Command(job), sync);
            anew = true;
        } else if anew
            && !self.s.paused
            && let Some(g) = &mut self.grep
            && g.live
            && g.searched != self.s.line.as_str()
        {
            g.searched = self.s.line.as_str().to_owned();
            let input = Input::Grep(g.session.clone(), g.searched.clone(), g.options.clone());
            self.start_load(input, false);
        }
        if anew && self.exit.is_none() {
            self.submit();
            self.s.searching = true;
        }
        self.start_jobs();
    }

    fn start_jobs(&mut self) {
        let to = self.inbox.clone();
        let keep = |key: &jobs::Key| match key.0 {
            Kind::BgTransform(t) => output_of(t),
            _ => Keep::Nothing,
        };
        self.jobs.start(&self.shell, keep, move |f| to.post(|n| n.finished.push(f)));
    }

    fn current_focus(&self) -> Option<Focus> {
        let (load, index) = self.s.focus()?;
        let key = (!self.s.o.id_nth.is_empty()).then(|| self.s.key(index));
        Some(Focus { load, index, key })
    }

    /// Records what is under the cursor. Returns whether that is new.
    fn update_focus(&mut self) -> bool {
        let new = self.current_focus();
        let old = std::mem::replace(&mut self.focus, new.clone());
        match (old, new) {
            (Some(a), Some(b)) if a.load == b.load => a.index != b.index,
            // Indexes start over with each load.
            (Some(a), Some(b)) => a.key.is_none() || a.key != b.key,
            (a, b) => a.is_some() != b.is_some(),
        }
    }

    fn arrange(&mut self) {
        self.s.relayout();
        self.s.constrain();
    }

    /// Runs the actions for everything that has happened by itself, until
    /// nothing is left to do.
    pub fn settle(&mut self) {
        for _ in 0..MAX_ROUNDS {
            while !self.queued.is_empty() && self.exit.is_none() {
                let events = std::mem::take(&mut self.queued);
                self.turn(Cause::Events(events));
            }
            if self.exit.is_some() {
                return;
            }
            self.arrange();
            if let Track::Current(index) = self.s.track
                && Some(index) != self.s.current()
            {
                self.s.track = Track::Off;
            }
            if !self.s.following.blocked && self.keymap.has(Event::Focus) && self.update_focus() {
                self.queue(Event::Focus);
            } else {
                break;
            }
        }
        let now = (self.s.current(), self.s.version);
        if self.previewed != Some(now) && !self.s.following.blocked {
            self.previewed = Some(now);
            self.refresh_preview(&self.s.preview.command.clone());
        }
        self.refresh_info();
    }

    fn refresh_info(&mut self) {
        if self.s.o.info_command.is_empty() || !self.s.shows_info() {
            return;
        }
        let now = (self.s.info_text(), self.s.version, self.s.current());
        if self.info.is_some() || self.info_for.as_ref() == Some(&now) {
            return;
        }
        let mut job = self.prepare(&self.s.o.info_command.clone());
        job.env = env::with(job.env, "FZF_INFO", now.0.clone());
        self.info_for = Some(now);
        let to = self.inbox.clone();
        self.info = Some(jobs::run(&self.shell, job, Keep::FirstLine, true, move |s| to.post(|n| n.info = Some(s))));
    }
    /// The info command has changed.
    pub fn forget_info(&mut self) {
        self.info_for = None;
        self.s.info_output = None;
    }

    // Ending.

    /// Ends the session with the selected items or the current one.
    pub fn accept(&mut self) {
        let (s, o) = (&self.s, &self.s.o);
        let (print, mut out) = (Printer::new(o), Vec::new());
        if o.print_query {
            print.line(s.line.as_str(), &mut out);
        }
        if !o.expect.is_empty() {
            print.line(&s.pressed, &mut out);
        }
        s.printed.iter().for_each(|line| print.line(line, &mut out));
        let mut found = false;
        let current = s.current().filter(|_| s.selected.is_empty());
        for i in s.selected.iter().chain(current) {
            print.item(&s.output(i), i, &mut out);
            found = true;
        }
        self.exit = Some(Exit { output: out, ..Exit::with(if found { OK } else { NO_MATCH }) });
    }

    pub fn print_query(&mut self) {
        let mut output = Vec::new();
        Printer::new(&self.s.o).line(self.s.line.as_str(), &mut output);
        self.exit = Some(Exit { output, ..Exit::with(OK) });
    }

    pub fn quit(&mut self) {
        self.exit = Some(Exit::with(INTERRUPTED));
    }

    /// Stops everything that would go on after us.
    fn clean_up(&mut self) {
        self.load.stop();
        self.s.preview.stop();
        self.jobs.cancel();
        if let Some(info) = &self.info {
            info.stop();
        }
    }

    // The loop.

    /// Waits as long as `--select-1`, `--exit-0` and `--sync` ask for before
    /// anything is shown. Returns how to end if nothing has to be.
    fn wait_quietly(&mut self) -> Option<Exit> {
        let (one, zero, sync) = (self.s.o.select_1, self.s.o.exit_0, self.s.o.sync);
        let mut hidden = one || zero || sync;
        let until = Instant::now() + HEIGHT_PATIENCE;
        while hidden || self.growing {
            if !self.inbox.wait((!hidden).then_some(until)) {
                break;
            }
            let Some(found) = self.inbox.take().found else { continue };
            let (count, complete) = (found.matches.len(), found.complete);
            if hidden && complete && (zero && count == 0 || one && count == 1) {
                let o = &self.s.o;
                let (print, mut out) = (Printer::new(o), Vec::new());
                if o.print_query {
                    print.line(&o.query, &mut out);
                }
                if !o.expect.is_empty() {
                    print.line("", &mut out);
                }
                if let Some(i) = found.matches.get(0) {
                    print.item(&found.items.output(i), i, &mut out);
                }
                return Some(Exit { output: out, ..Exit::with(if count == 0 { NO_MATCH } else { OK }) });
            }
            let enough = !sync && (one && count > 1 || zero && !one && count > 0);
            hidden &= !(complete || enough);
            self.growing &= !complete;
            let many = found.count > u16::MAX as usize;
            self.first_found(found);
            if many {
                break;
            }
        }
        None
    }

    /// Results from before the start: their events come after `start`.
    fn first_found(&mut self, found: Found) {
        self.queued.clear();
        self.apply(found);
    }

    fn open(&mut self) -> io::Result<()> {
        let o = &self.s.o;
        let rows = o.height.size.value.clamp(0.0, u16::MAX as f64);
        let least = self.s.min_height();
        let height = match o.height {
            _ if self.s.fullscreen => tui::Height::Full,
            h if h.size.percent && h.inverse => tui::Height::Percent((100.0 - rows).clamp(1.0, 100.0) as u8),
            h if h.size.percent => tui::Height::Percent(rows.min(100.0) as u8),
            h if h.inverse => tui::Height::AllBut(rows as u16),
            _ => tui::Height::Lines(rows.max(least as f64) as u16),
        };
        let mut term = Terminal::open(tui::TermOptions {
            height,
            adaptive: o.height.adaptive,
            min_height: least.max(if o.height.size.percent { o.min_height } else { 0 }).clamp(0, u16::MAX as i32) as u16,
            mouse: o.mouse,
            clear_on_exit: o.clear,
        })?;
        // A named colour scheme counts as asking for colours.
        if self.s.palette.colored && term.colors() == tui::Colors::None {
            term.set_colors(tui::Colors::of_terminal());
        }
        self.inbox.news.lock().unwrap().waker = Some(term.waker());
        self.term = Some(term);
        self.resized();
        Ok(())
    }

    fn resized(&mut self) {
        let Some(term) = &mut self.term else { return };
        if self.s.o.height.adaptive {
            if self.growing || self.room == 0 {
                self.room = self.room.max(self.s.count);
            }
            let rows = self.s.content_height(self.room);
            term.set_content_height(rows.clamp(1, u16::MAX as i32) as u16);
        }
        let (w, h) = term.size();
        self.s.size = (w as i32, h as i32);
    }

    fn draw(&mut self) -> io::Result<()> {
        let sign = self.s.preview_sign().to_owned();
        self.s.preview.start_next();
        if let Some(p) = &self.s.areas.preview {
            let (window, area) = (self.s.window().clone(), p.inner);
            self.s.preview.poll(&window, area, &sign);
        }
        let Some(term) = &mut self.term else { return Ok(()) };
        term.draw(|frame| self.s.draw(frame))
    }

    /// When something will happen even if no event comes.
    fn deadline(&self) -> Option<Instant> {
        let s = &self.s;
        let now = Instant::now();
        let spinner = s.animated().then(|| {
            let step = SPINNER_PACE.as_millis() as u64;
            let past = (now - s.started).as_millis() as u64;
            s.started + Duration::from_millis((past / step + 1) * step)
        });
        let waiting = s.waiting.since.map(|t| t + PATIENCE + Duration::from_millis(1)).filter(|t| *t > now);
        let timers = self.timers.iter().map(|t| t.next);
        timers.chain(spinner).chain(waiting).chain(s.preview.deadline()).min()
    }

    fn on_timers(&mut self) {
        let now = Instant::now();
        let mut due = Vec::new();
        for t in &mut self.timers {
            if t.next <= now {
                due.push(t.trigger);
                // Those that were missed do not count.
                t.next = (t.next + t.every).max(now);
            }
        }
        for t in due {
            if self.exit.is_none() {
                self.turn(Cause::Trigger(t));
            }
        }
    }

    /// Takes over what other threads have found.
    pub fn read_inbox(&mut self) {
        let news = self.inbox.take();
        if let Some(found) = news.found {
            let growing = self.growing;
            self.apply(found);
            if growing && self.s.count > self.room {
                self.room = self.s.count;
                self.resized();
            }
        }
        if let Some(info) = news.info {
            self.info = None;
            self.s.info_output = Some(info);
        }
        if !news.finished.is_empty() {
            self.turn(Cause::Finished(news.finished));
        }
    }

    pub fn on_event(&mut self, e: tui::Event) {
        match e {
            tui::Event::Key(k) => {
                self.catch_up(Trigger::Key(k));
                if self.exit.is_none() {
                    self.turn(Cause::Trigger(Trigger::Key(k)));
                }
            }
            tui::Event::Mouse(m) => {
                self.s.last_key = m.name();
                self.s.last_active = Instant::now();
                self.turn(Cause::Mouse(m));
            }
            tui::Event::Paste(text) => self.turn(Cause::Paste(text)),
            tui::Event::Resize => {
                self.resized();
                let shown = self.s.areas.preview.is_some();
                self.arrange();
                if !shown && self.s.areas.preview.is_some() {
                    self.previewed = None;
                }
                self.queue(Event::Resize);
            }
            tui::Event::Wake => {}
        }
    }

    /// Shows the finder until something ends it.
    pub fn run_to_end(mut self) -> (Exit, App) {
        let mut exit = self.wait_quietly();
        if exit.is_none() {
            exit = Some(match self.open() {
                Ok(()) => self.interact(),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => Exit::with(INTERRUPTED),
                Err(e) => Exit { message: Some(format!("cannot use the terminal: {e}")), ..Exit::with(ERROR) },
            });
        }
        self.clean_up();
        let exit = exit.unwrap_or_default();
        if (exit.code <= NO_MATCH || exit.become_.is_some())
            && self.term.is_some()
            && let Some(h) = &mut self.s.o.history
        {
            let _ = h.append(self.s.line.as_str());
        }
        // Restores the terminal.
        self.term = None;
        (exit, self)
    }

    fn interact(&mut self) -> Exit {
        // What the input has led to so far comes after `start`.
        let later = std::mem::take(&mut self.queued);
        self.queue(Event::Start);
        self.queued.extend(later);
        self.settle();
        let mut events = Vec::new();
        loop {
            if let Some(exit) = self.exit.take() {
                return exit;
            }
            let result = self.draw().and_then(|()| {
                if !self.early.is_empty() {
                    events.extend(self.early.drain(..));
                    return Ok(());
                }
                // `capture` leaves news here whose wake-up it has used up.
                let deadline = if self.inbox.has_news() { Some(Instant::now()) } else { self.deadline() };
                self.term.as_mut().expect("it is open").events(deadline, &mut events)
            });
            if let Err(e) = result {
                self.fail(&e);
                continue;
            }
            let mut waiting: VecDeque<_> = events.drain(..).collect();
            while let Some(e) = waiting.pop_front() {
                self.on_event(e);
                self.settle();
                if self.exit.is_some() {
                    break;
                }
                // A command that everything waited for has let input pile up.
                while let Some(e) = self.early.pop_back() {
                    waiting.push_front(e);
                }
            }
            if self.exit.is_none() {
                self.read_inbox();
                self.on_timers();
                self.settle();
            }
        }
    }
}

/// How much of its output a command for this target is about.
pub fn output_of(t: Target) -> Keep {
    match t {
        Target::Actions | Target::Header | Target::Footer => Keep::All,
        _ => Keep::FirstLine,
    }
}
