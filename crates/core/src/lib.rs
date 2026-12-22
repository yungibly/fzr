//! Shared vocabulary for every other crate: items, storage, threads, styles.
//! See DESIGN.md for the contracts that hold between crates.
pub mod ansi;
pub mod buf;
pub mod chunk;
pub mod ingest;
pub mod kernel;
#[doc(hidden)]
pub mod kernel_harness;
pub mod pool;
mod scan;
pub mod store;
pub mod style;
#[cfg(test)]
mod testing;

pub use buf::Buf;
pub use chunk::{Chunk, ChunkBuilder, ItemSpan, PAD};
pub use pool::{Cancel, Pool, Scope};
pub use store::{Snapshot, Store};
pub use style::{Attr, Color, Span, Style};
