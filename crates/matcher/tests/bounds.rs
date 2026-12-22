//! Runs the kernel with memory protected right behind, or right before, every
//! large allocation. Reads and writes out of bounds crash.
#![cfg(unix)]
use fzr_core::chunk::ItemSpan;
use fzr_core::kernel::*;
use fzr_core::{ChunkBuilder, PAD, Store};
use kernel::{Isa, Kernel, Scratch};
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_long, c_void};
use std::sync::atomic::{AtomicBool, Ordering};

#[path = "../src/kernel/mod.rs"]
#[allow(dead_code)]
mod kernel;

unsafe extern "C" {
    fn mmap(
        at: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: c_long,
    ) -> *mut c_void;
    fn mprotect(at: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(at: *mut c_void, len: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}
const READ_WRITE: c_int = 3;
const PRIVATE_ANONYMOUS: c_int = if cfg!(target_os = "macos") { 0x1002 } else { 0x22 };
const PAGE_SIZE: c_int = if cfg!(target_os = "macos") { 29 } else { 30 };
fn page() -> usize {
    // SAFETY: has no preconditions.
    unsafe { sysconf(PAGE_SIZE) as usize }
}
/// Smaller allocations are not guarded.
const LARGE: usize = 256;

/// Puts large allocations next to a protected page: behind it if `FRONT` is
/// set, else before it.
struct Guarded;
static FRONT: AtomicBool = AtomicBool::new(false);

impl Guarded {
    /// Bytes to map: pages for the allocation and one on each side.
    fn mapped(l: Layout) -> usize {
        l.size().next_multiple_of(page()) + 2 * page()
    }
}

// SAFETY: every large allocation has a mapping of its own.
unsafe impl GlobalAlloc for Guarded {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() < LARGE || l.align() > 4096 {
            // SAFETY: passed on.
            return unsafe { System.alloc(l) };
        }
        let (len, page) = (Guarded::mapped(l), page());
        // SAFETY: a new mapping, of which only parts are protected.
        unsafe {
            let map = mmap(std::ptr::null_mut(), len, READ_WRITE, PRIVATE_ANONYMOUS, -1, 0);
            assert!(map as isize != -1);
            let map = map.cast::<u8>();
            assert_eq!(mprotect(map.cast(), page, 0), 0);
            assert_eq!(mprotect(map.add(len - page).cast(), page, 0), 0);
            if FRONT.load(Ordering::Relaxed) {
                return map.add(page);
            }
            let end = map.add(len - page);
            end.sub(l.size()).map_addr(|a| a & !(l.align() - 1))
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if l.size() < LARGE || l.align() > 4096 {
            // SAFETY: passed on.
            return unsafe { System.dealloc(p, l) };
        }
        // Either way the allocation starts in the second page.
        let second = p.map_addr(|a| a & !(page() - 1));
        // SAFETY: the mapping made by `alloc`.
        unsafe { munmap(second.sub(page()).cast(), Guarded::mapped(l)) };
    }
}
#[global_allocator]
static ALLOCATOR: Guarded = Guarded;

#[test]
fn nothing_is_touched_out_of_bounds() {
    let mut seed = 1u64;
    let mut below = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for front in [false, true] {
        FRONT.store(front, Ordering::Relaxed);
        for round in 0..if cfg!(debug_assertions) { 40 } else { 300 } {
            // Now and then enough matches for buffers to grow while in use.
            let many = round % 20 == 1;
            let most = if many { 250 } else { [3, 70, 200, 600, 3000][below(5)] };
            let count = if many { 900 } else { 1 + below(60_000 / (most + 300)) };
            let lens: Vec<usize> = (0..count).map(|_| below(most)).collect();
            // From all to few characters that the pattern has.
            let from = if many { 0 } else { below(3) };
            let from = [&b"ab/B"[..], b"ab/Bxyz.0_-, ", b"xyzwuv01234567/a"][from];
            // Exactly as large as it must be.
            let size: usize = lens.iter().sum();
            let mut text = Vec::with_capacity(size + PAD);
            let mut items = Vec::with_capacity(count);
            for len in lens {
                items.push(ItemSpan { off: text.len() as u32, len: len as u32 });
                text.extend((0..len).map(|_| from[below(from.len())]));
            }
            let c = Store::new().push(ChunkBuilder::from_block(text, items));
            assert_eq!(c.raw().len(), size + PAD);
            let m = [below(4), below(20)][below(2)] + 1;
            let mut bytes: Vec<u8> = (0..m).map(|_| b"ab/"[below(3)]).collect();
            if many {
                bytes = b"/ab".to_vec();
            }
            let tables = Tables::new(Scheme::Default);
            let p = FuzzyPattern { bytes, case_sensitive: false, tables };
            // Few or all items, as they take different ways.
            let few: Vec<u64> = (0..count.div_ceil(64)).map(|_| 1 << below(64)).collect();
            let candidates = (round % 2 == 0).then_some(&few[..]);
            for isa in Isa::ALL.into_iter().filter(|i| i.available()) {
                let (mut scratch, mut out) = (Scratch::default(), Vec::new());
                Kernel::with_isa(&p, isa).run(&c, candidates, &mut scratch, &mut out);
                if candidates.is_none() {
                    let hits = (0..count).filter_map(|i| reference_score(&p, c.text(i)));
                    assert!(hits.eq(out.iter().map(|h| h.score)), "{isa:?}");
                }
            }
        }
    }
}
