//! Commands whose output is used: `transform`, `bg-transform` and the info
//! command.
use crate::exec::{Shell, TempFile, kill_group, wait};
use std::collections::HashMap;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Most `bg-transform` commands at once, for one action and for all. As fzf.
const PER_ACTION: usize = 3;
const IN_ALL: usize = 30;

/// A command line, ready to run.
pub struct Prepared {
    pub line: Vec<u8>,
    pub env: Vec<(OsString, OsString)>,
    /// Removed when the command is done.
    pub files: Vec<TempFile>,
}

/// What to keep of a command's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Commands left behind in the background can then hold on to their
    /// output without holding us up.
    Nothing,
    FirstLine,
    All,
}

/// A command under way. It goes on when this is dropped.
#[derive(Clone)]
pub struct Running {
    child: Arc<Mutex<Option<Child>>>,
    stopped: Arc<AtomicBool>,
    /// It leads a process group of its own.
    group: bool,
}

impl Running {
    /// Ends the command without waiting for it.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
        if let Some(child) = &mut *self.child.lock().unwrap() {
            if self.group {
                kill_group(child);
            } else {
                let _ = child.kill();
            }
        }
    }
}

/// Runs a command on a thread of its own and hands over what it prints.
/// Outside of our process group, it cannot use the terminal, and all that it
/// has started ends when it is stopped.
pub fn run(shell: &Shell, job: Prepared, keep: Keep, group: bool, done: impl FnOnce(String) + Send + 'static) -> Running {
    let running = Running { child: Arc::default(), stopped: Arc::default(), group };
    let mut command = if group {
        shell.background(&job.line, job.env)
    } else {
        let mut c = shell.command(&job.line);
        c.env_clear().envs(job.env);
        c
    };
    command.stdin(Stdio::null()).stderr(Stdio::null());
    command.stdout(if keep == Keep::Nothing { Stdio::null() } else { Stdio::piped() });
    let (slot, stopped) = (running.child.clone(), running.stopped.clone());
    let files = job.files;
    let work = move || {
        let mut out = Vec::new();
        let mut child = slot.lock().unwrap();
        if !stopped.load(Ordering::Relaxed)
            && let Ok(mut new) = command.spawn()
        {
            let pipe = new.stdout.take();
            *child = Some(new);
            drop(child);
            if let Some(pipe) = pipe {
                let mut pipe = BufReader::new(pipe);
                let _ = match keep {
                    Keep::All => pipe.read_to_end(&mut out),
                    _ => pipe.read_until(b'\n', &mut out),
                };
            }
            wait(&slot);
        } else {
            drop(child);
        }
        drop(files);
        let text = String::from_utf8(out).unwrap_or_else(|e| crate::text::lossy(e.as_bytes()).into_owned());
        done(if keep == Keep::All { text } else { text.trim_end_matches(['\r', '\n']).to_owned() });
    };
    std::thread::Builder::new().name("command".into()).spawn(work).expect("cannot start a thread");
    running
}

/// Identifies what a job is for: commands of the same action replace each
/// other while they wait.
pub type Key = (crate::actions::Kind, String);

pub struct Finished {
    pub id: u64,
    pub output: String,
}

struct Active {
    id: u64,
    key: Key,
    typed: Option<char>,
    /// Dropped with `bg-cancel`: its result does not count any more.
    cancelled: bool,
    running: Running,
}

/// `bg-transform` commands: those that run and, for each action, the latest
/// that has to wait.
#[derive(Default)]
pub struct Jobs {
    active: Vec<Active>,
    /// With the character that was typed when they were asked for.
    waiting: HashMap<Key, (Prepared, Option<char>)>,
    ids: u64,
}

impl Jobs {
    pub fn add(&mut self, key: Key, job: Prepared, typed: Option<char>) {
        self.waiting.insert(key, (job, typed));
    }

    /// Starts what may run. `done` gets the output on another thread.
    pub fn start(&mut self, shell: &Shell, keep: impl Fn(&Key) -> Keep, done: impl Fn(Finished) + Clone + Send + 'static) {
        let may_run = |active: &[Active], key: &Key| {
            active.len() < IN_ALL && active.iter().filter(|a| a.key == *key).count() < PER_ACTION
        };
        let keys: Vec<Key> = self.waiting.keys().cloned().collect();
        for key in keys {
            if may_run(&self.active, &key) {
                let (job, typed) = self.waiting.remove(&key).expect("it is waiting");
                self.ids += 1;
                let (id, done) = (self.ids, done.clone());
                let running = run(shell, job, keep(&key), true, move |output| done(Finished { id, output }));
                self.active.push(Active { id, key, typed, cancelled: false, running });
            }
        }
    }

    /// The action a finished job was for and the character typed back then,
    /// unless it has been cancelled.
    pub fn finish(&mut self, id: u64) -> Option<(Key, Option<char>)> {
        let at = self.active.iter().position(|a| a.id == id)?;
        let job = self.active.swap_remove(at);
        (!job.cancelled).then_some((job.key, job.typed))
    }

    pub fn cancel(&mut self) {
        for job in &mut self.active {
            job.cancelled = true;
            job.running.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::{Kind, Target};
    use std::sync::mpsc::channel;
    use std::time::Duration;

    fn job(line: &str) -> Prepared {
        Prepared { line: line.into(), env: std::env::vars_os().collect(), files: Vec::new() }
    }

    fn output(line: &str, keep: Keep) -> String {
        let (send, receive) = channel();
        run(&Shell::new("sh -c"), job(line), keep, true, move |s| send.send(s).unwrap());
        receive.recv_timeout(Duration::from_secs(10)).unwrap()
    }

    #[test]
    fn output_of_commands() {
        assert_eq!(output("printf 'a\\r\\nb\\n'", Keep::FirstLine), "a");
        assert_eq!(output("printf 'a\\nb\\n'; echo no >&2", Keep::All), "a\nb\n");
        assert_eq!(output("exit 3", Keep::FirstLine), "");
        assert_eq!(output("yes", Keep::FirstLine), "y", "the rest is not read");
        let start = std::time::Instant::now();
        assert_eq!(output("sleep 5 & echo x", Keep::Nothing), "");
        assert!(start.elapsed() < Duration::from_secs(4), "must not wait for the background");
    }

    #[test]
    fn only_the_latest_waits() {
        let (send, receive) = channel();
        let shell = Shell::new("sh -c");
        let mut jobs = Jobs::default();
        let key: Key = (Kind::BgTransform(Target::Prompt), String::new());
        for n in 0..6 {
            jobs.add(key.clone(), job(&format!("sleep 0.2; echo {n}")), None);
            let send = send.clone();
            jobs.start(&shell, |_| Keep::FirstLine, move |f| send.send(f).unwrap());
        }
        let mut seen = Vec::new();
        while !jobs.active.is_empty() {
            let f = receive.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(jobs.finish(f.id), Some((key.clone(), None)));
            seen.push(f.output);
            let send = send.clone();
            jobs.start(&shell, |_| Keep::FirstLine, move |f| send.send(f).unwrap());
        }
        seen.sort();
        assert_eq!(seen, ["0", "1", "2", "5"]);

        jobs.add(key.clone(), job("sleep 30; echo late"), None);
        jobs.start(&shell, |_| Keep::FirstLine, move |f| send.send(f).unwrap());
        jobs.cancel();
        let f = receive.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(jobs.finish(f.id), None);
    }
}
