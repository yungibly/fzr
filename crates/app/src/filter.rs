//! `--filter`: prints what matches, without any interface.
use crate::app::{Exit, NO_MATCH, OK, Printer, matcher_options, view_of};
use crate::exec::Shell;
use crate::items::{Derived, Items};
use crate::options::Options;
use crate::source::{Input, Load, Reading, default_command, grep_budget, walk_options};
use fzr_core::{Cancel, Pool};
use fzr_grep::GrepSession;
use fzr_matcher::{Results, Searcher};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

/// Where `--filter` reads from.
fn input(o: &Options, query: &str, pool: &Arc<Pool>, stdin_is_tty: bool) -> Input {
    let Some(g) = &o.grep else {
        return match default_command().filter(|_| stdin_is_tty) {
            Some(command) => {
                use std::os::unix::ffi::OsStringExt;
                Input::Command(crate::source::Job::new(command.into_vec()))
            }
            None if stdin_is_tty => Input::Walk(walk_options(o)),
            None => Input::Stdin,
        };
    };
    let session = GrepSession::new(walk_options(o), pool.clone(), grep_budget());
    Input::Grep(Arc::new(session), query.to_owned(), crate::app::grep_options(o, g))
}

/// `write` gets all of the output in as few pieces as possible.
pub fn run(o: &Options, query: &str, stdin_is_tty: bool, write: &mut dyn FnMut(&[u8]) -> bool) -> Exit {
    let pool = Pool::new(o.threads);
    let reading = Reading { shell: Shell::new(&o.with_shell), ..Reading::new(o, o.with_nth.is_some(), pool.clone()) };
    let source = input(o, query, &pool, stdin_is_tty);
    let contents = matches!(source, Input::Grep(..));
    let load = Load::complete(source, &reading);
    let raw = load.store.snapshot();
    let items = match view_of(o) {
        None => Items { shown: raw, raw: None, ansi: false },
        Some(view) => {
            let mut derived = Derived::new((*view).clone());
            derived.follow(&raw, &pool);
            let shown = derived.snapshot();
            // The walker can take items back.
            for (from, to) in raw.chunks.iter().zip(&shown.chunks) {
                (0..from.len()).filter(|&i| from.is_dead(i)).for_each(|i| to.kill(i));
            }
            Items { shown, raw: Some(raw), ansi: o.ansi }
        }
    };
    let total = items.shown.total;
    let header = o.header_lines.min(total as usize) as u32;
    let first = if o.tail > 0 { header.max(total.saturating_sub(o.tail)) } else { header };
    for i in 0..first {
        let (chunk, n) = items.shown.locate(i);
        chunk.kill(n);
    }
    let mut searcher = Searcher::new(matcher_options(o), pool.clone());
    // The query has already been used to search contents.
    let query_left = if contents { "" } else { query };
    let found = searcher.search(&items.shown, query_left, &Cancel::new()).expect("nobody cancels it");

    let t0 = std::time::Instant::now(); found.sorted(); eprintln!("sorted {:?}", t0.elapsed());
    let mut exit = Exit::with(if found.is_empty() { NO_MATCH } else { OK });
    if let Some(e) = load.error().filter(|_| total == 0) {
        exit.message = Some(e.to_owned());
    }
    let (print, mut start) = (Printer::new(o), Vec::new());
    if o.print_query {
        print.line(query, &mut start);
    }
    if start.is_empty() || write(&start) {
        write_items(&print, &items, &found, &pool, write);
    }
    eprintln!("written {:?}", t0.elapsed());
    exit
}

/// Items per piece of output. Their text amounts to about a megabyte: large
/// enough that the number of system calls does not matter.
const PIECE: usize = 1 << 14;

/// Collects the output for all matches on all threads and writes it in order,
/// until `write` fails.
fn write_items(print: &Printer, items: &Items, found: &Results, pool: &Pool, write: &mut dyn FnMut(&[u8]) -> bool) {
    let unsorted: Vec<u32>;
    let order = match found.sorted() {
        Some(order) => order,
        None => {
            let mut all = Vec::with_capacity(found.len());
            found.write_sorted(&mut |i| all.push(i));
            unsorted = all;
            &unsorted
        }
    };
    let pieces: Vec<&[u32]> = order.chunks(PIECE).collect();
    let buffers: Vec<Mutex<Vec<u8>>> = (0..2 * pool.threads()).map(|_| Mutex::default()).collect();
    for round in pieces.chunks(buffers.len()) {
        pool.run(round.len(), |_, p| {
            let mut out = buffers[p].lock().unwrap();
            out.clear();
            // Sorted items are all over memory. Finding a few before copying
            // any lets the processor wait for several at once.
            for some in round[p].chunks(32) {
                let texts: [Cow<[u8]>; 32] = std::array::from_fn(|k| some.get(k).map_or(Cow::default(), |&i| items.output(i)));
                std::hint::black_box(texts.iter().fold(0, |n, t| n ^ t.first().copied().unwrap_or(0)));
                some.iter().zip(&texts).for_each(|(&i, text)| print.item(text, i, &mut out));
            }
        });
        if !buffers[..round.len()].iter().all(|b| write(&b.lock().unwrap())) {
            return;
        }
    }
}
