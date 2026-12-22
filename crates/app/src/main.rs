//! A fuzzy finder with fzf's options and output.
mod act;
mod actions;
mod app;
mod border;
mod canvas;
mod env;
mod exec;
mod filter;
mod help;
mod history;
mod item;
mod items;
mod jobs;
mod keymap;
mod layout;
mod list;
mod mouse;
mod options;
mod placeholder;
mod popup;
mod preview;
mod render;
mod search;
mod shellwords;
mod source;
mod state;
mod text;
mod theme;

use app::{App, ERROR, Exit};
use exec::Shell;
use std::io::{self, IsTerminal, Write};

/// Ends the process at once. Handing gigabytes back to the system piece by
/// piece would take longer than most searches.
fn leave(code: i32) -> ! {
    // SAFETY: _exit has no preconditions. Everything has been written, and
    // the terminal has been restored.
    unsafe { libc::_exit(code) }
}

/// Writes everything to standard output. Returns whether that worked; that
/// the reader has gone is no reason to complain.
fn write_out(bytes: &[u8]) -> bool {
    use std::os::fd::FromRawFd;
    // SAFETY: the descriptor is not closed, because it is never dropped.
    let mut out = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(1) });
    out.write_all(bytes).is_ok()
}

fn complain(message: &str) {
    let _ = writeln!(io::stderr(), "{message}");
}

fn become_command(shell: &Shell, line: &[u8], env: env::Env) -> ! {
    use std::os::unix::process::CommandExt;
    let mut command = shell.command(line);
    command.env_clear().envs(env);
    if let Ok(tty) = fzr_tui::open_tty(false) {
        command.stdin(tty);
    }
    let e = command.exec();
    complain(&format!("fzr (become): {e}"));
    leave(127)
}

/// Ends with a message.
fn fail(message: &str) -> ! {
    complain(message);
    leave(ERROR)
}

fn main() {
    let inside = popup::Inside::detect().map(|r| r.unwrap_or_else(|e| fail(&format!("--popup: {e}"))));
    let mut args = match &inside {
        Some(inside) => inside.args.clone(),
        None => std::env::args_os().skip(1).collect(),
    };
    let stdin_is_tty = io::stdin().is_terminal();
    let popup = popup::like_fzf_tmux(&mut args).unwrap_or_else(|e| fail(&e));
    let mut options = options::parse(&args, stdin_is_tty).unwrap_or_else(|e| fail(&e));
    options.popup = popup.or(options.popup);
    if let Some(device) = options.tty.take() {
        fzr_tui::set_tty(device);
    }
    if let Some(script) = options.script {
        write_out(help::text(script).as_bytes());
        leave(0);
    }
    if let Some(query) = options.filter.clone() {
        let Exit { code, message, .. } = filter::run(&options, &query, stdin_is_tty, &mut write_out);
        if let Some(e) = message {
            complain(&e);
        }
        leave(code);
    }
    let shell = Shell::new(&options.with_shell);
    if popup::wanted(&options) {
        let outcome = popup::run(&options, &args, stdin_is_tty).unwrap_or_else(|e| fail(&format!("--popup: {e}")));
        let _ = io::stderr().write_all(&outcome.message);
        write_out(&outcome.output);
        match outcome.become_ {
            Some((line, env)) => become_command(&shell, &line, env),
            None => leave(outcome.code),
        }
    }

    let (exit, app) = App::new(options, stdin_is_tty, None).run_to_end();
    std::mem::forget(app);
    if !exit.output.is_empty() {
        write_out(&exit.output);
    }
    match (&inside, exit.message) {
        (_, None) => {}
        (Some(inside), Some(e)) => inside.leave_message(&(e + "\n")),
        (None, Some(e)) => complain(&e),
    }
    match (&inside, exit.become_) {
        (_, None) => leave(exit.code),
        (Some(inside), Some((line, env))) => match inside.leave_command(&line, &env) {
            Ok(()) => leave(popup::BECOME),
            Err(_) => leave(ERROR),
        },
        (None, Some((line, env))) => become_command(&shell, &line, env),
    }
}
