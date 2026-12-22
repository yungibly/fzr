//! Shared vocabulary for every other crate: items, storage, threads, styles.
//! See DESIGN.md for the contracts that hold between crates.
pub mod ansi;
pub mod chunk;
pub mod kernel;
#[doc(hidden)]
pub mod kernel_harness;
pub mod pool;
pub mod store;
pub mod style;

pub use chunk::{Chunk, ChunkBuilder, ItemSpan, PAD};
pub use pool::{Cancel, Pool};
pub use store::{Snapshot, Store};
pub use style::{Attr, Color, Span, Style};
