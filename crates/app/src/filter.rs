//! `--filter`: prints what matches, without any interface.
use crate::app::{Exit, NO_MATCH, OK, accepted, end_line, matcher_options, view_of};
use crate::exec::Shell;
use crate::items::{Derived, Items};
use crate::options::Options;
use crate::source::{Input, Load, Reading, default_command, grep_budget, walk_options};
use fzr_core::{Cancel, Pool};
use fzr_grep::GrepSession;
use fzr_matcher::Searcher;
use std::sync::Arc;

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
    let mut searcher = Searcher::new(matcher_options(o), pool);
    // The query has already been used to search contents.
    let query_left = if contents { "" } else { query };
    let found = searcher.search(&items.shown, query_left, &Cancel::new()).expect("nobody cancels it");

    let mut exit = Exit::with(if found.is_empty() { NO_MATCH } else { OK });
    if let Some(e) = load.error().filter(|_| total == 0) {
        exit.message = Some(e.to_owned());
    }
    // Bytes to collect before writing. Large enough that the number of system
    // calls does not matter, small enough to stay in the cache.
    const PIECE: usize = 1 << 20;
    let mut out = Vec::with_capacity(PIECE + (64 << 10));
    if o.print_query {
        out.extend_from_slice(query.as_bytes());
        end_line(o, &mut out);
    }
    let mut open = true;
    found.write_sorted(&mut |i| {
        if open {
            accepted(o, &items.output(i), i, &mut out);
            if out.len() >= PIECE {
                open = write(&out);
                out.clear();
            }
        }
    });
    if open && !out.is_empty() {
        write(&out);
    }
    exit
}
