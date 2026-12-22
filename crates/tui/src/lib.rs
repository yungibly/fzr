//! Terminal input and output for the finder: keys, a drawing area that writes
//! only what changed, and the query line. See DESIGN.md.
mod color;
#[cfg(test)]
#[path = "../tests/support/emulator.rs"]
mod emulator;
mod guard;
mod input;
mod key;
pub mod line;
mod screen;
mod term;
pub mod text;
mod tty;

pub use color::Colors;
pub use input::{Button, Event, Mouse, MouseKind};
pub use key::{Code, Key, Mods};
pub use line::LineEditor;
pub use screen::Frame;
pub use term::{Height, TermOptions, Terminal, Waker};
pub use tty::{open_tty, set_tty};
