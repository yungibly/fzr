//! File previews without running a command: reads what can be shown of a file,
//! highlights it, and keeps recent results ready.
//!
//! # Use
//!
//! ```no_run
//! # use fzr_preview::*;
//! # let wake = || {};
//! let previewer = Previewer::new(PreviewOptions::default(), Box::new(wake));
//! let request = Request { path: "src/main.rs".into(), line: None };
//! // When the selection moves:
//! previewer.want(&request, &[/* the requests the user is likely to move to */]);
//! // On every draw:
//! let (top, height) = (0, 50);
//! if let Some(doc) = previewer.get(&request) {
//!     for n in top..top + height {
//!         let line = doc.line(n); // None: past the end, or not loaded yet
//!     }
//! }
//! // When the user scrolls:
//! previewer.scroll(&request, 480..530);
//! ```
//!
//! # Windows
//!
//! A [`Doc`] holds a window of the file, not the whole of it, so that files of
//! any size open at once. Lines are numbered from 0 throughout the file:
//! `doc.lines[0]` is line `doc.first`, and [`Doc::line`] looks a line up by
//! its number. The first window starts at the top, or lies around
//! `Request::line`. [`Previewer::scroll`] says which lines are on show; the
//! window follows, usually before the user reaches its edge, and `notify` runs
//! when it has moved. A caller that never scrolls can ignore all of this and
//! draw `doc.lines`.
//!
//! # Safety of output
//!
//! `Line::text` never contains control characters or characters that reorder
//! text. They are replaced by something visible, so printing a line cannot
//! change the terminal's state.
mod cache;
mod doc;
mod lex;
mod load;
mod plain;
mod previewer;
mod source;
mod text;
mod theme;

pub use doc::{Doc, Kind, Line, Request};
pub use previewer::{PreviewOptions, Previewer};
pub use text::ansi_lines;
pub use theme::{Class, Theme};
