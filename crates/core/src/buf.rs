//! Memory for chunks: large mapped regions, and slices that keep them alive.
use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous, munmap};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Arc;

/// Size and alignment at which x86-64 and most aarch64 kernels can back
/// memory with a single huge page.
pub(crate) const HUGE: usize = 2 << 20;

/// Zeroed memory straight from the kernel, untouched until written. Only
/// [`Part`]s and [`Buf`]s made from them reach into it.
struct Region {
    map: *mut u8,
    map_len: usize,
    ptr: *mut u8,
    cap: usize,
}
// SAFETY: a `Region` is plain memory with no thread affinity, and it gives out
// nothing but raw pointers.
unsafe impl Send for Region {}
// SAFETY: as above.
unsafe impl Sync for Region {}

impl Region {
    /// At least `cap` bytes. From `HUGE` on, huge pages are asked for: one
    /// page fault per 2 MB instead of 512.
    fn new(cap: usize) -> Arc<Region> {
        let huge = cap >= HUGE;
        let cap = cap.max(1).next_multiple_of(if huge { HUGE } else { 64 << 10 });
        let map_len = if huge { cap + HUGE } else { cap };
        // SAFETY: a new private mapping at an address the kernel picks.
        let map = unsafe {
            mmap_anonymous(
                std::ptr::null_mut(),
                map_len,
                ProtFlags::READ | ProtFlags::WRITE,
                MapFlags::PRIVATE,
            )
        };
        let map = map.unwrap_or_else(|_| {
            let layout = std::alloc::Layout::array::<u8>(map_len);
            std::alloc::handle_alloc_error(layout.unwrap_or(std::alloc::Layout::new::<u8>()))
        }) as *mut u8;
        let skip = if huge { map.align_offset(HUGE) } else { 0 };
        // SAFETY: `skip < HUGE`, which is how much longer the mapping is.
        let ptr = unsafe { map.add(skip) };
        #[cfg(target_os = "linux")]
        if huge {
            // SAFETY: the range is ours; the advice does not change contents.
            // Failure means ordinary pages, which work as well.
            let _ = unsafe {
                rustix::mm::madvise(ptr.cast(), cap, rustix::mm::Advice::LinuxHugepage)
            };
        }
        Arc::new(Region { map, map_len, ptr, cap })
    }
}
impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: the mapping was made by `new`, and every user of its memory
        // holds the `Arc` that is now gone.
        let _ = unsafe { munmap(self.map.cast(), self.map_len) };
    }
}

/// Exclusive use of some bytes of a region.
///
/// Invariant: no other `Part` or `Buf` covers any of `off..off + len`, and
/// that range lies within the region.
pub(crate) struct Part {
    region: Arc<Region>,
    off: usize,
    len: usize,
}

/// Types that any bytes make a valid value of.
///
/// # Safety
/// Must have no padding and no invalid bit patterns, and align to 64 at most.
pub(crate) unsafe trait Plain: Copy {}
// SAFETY: integers.
unsafe impl Plain for u8 {}
// SAFETY: integers.
unsafe impl Plain for u16 {}
// SAFETY: integers.
unsafe impl Plain for u64 {}
// SAFETY: two `u32`s, `repr(C)`.
unsafe impl Plain for crate::chunk::ItemSpan {}

impl Part {
    /// The contents: zero, or whatever was written here before.
    pub(crate) fn get<T: Plain>(&mut self) -> &mut [T] {
        // SAFETY: the part is within the region and exclusive (see `Part`),
        // `ptr` makes sure of the alignment, and `T` accepts any bytes; the
        // kernel has initialized them all to zero.
        unsafe { std::slice::from_raw_parts_mut(self.ptr::<T>(), self.len / size_of::<T>()) }
    }
    fn ptr<T: Plain>(&self) -> *mut T {
        // SAFETY: `off` is within the region.
        let p = unsafe { self.region.ptr.add(self.off) }.cast::<T>();
        assert!(p.is_aligned());
        p
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    /// Ends the writing.
    pub(crate) fn freeze<T: Plain>(self) -> Buf<T> {
        let (ptr, len) = (self.ptr::<T>(), self.len / size_of::<T>());
        // SAFETY: a region's address is not zero.
        let ptr = unsafe { NonNull::new_unchecked(ptr) };
        // As the part is gone, nobody can write to the memory any more.
        Buf { ptr, len, owner: Owner::Region(self.region) }
    }
    /// Keeps only the bytes in `range`.
    pub(crate) fn narrow(mut self, range: std::ops::Range<usize>) -> Part {
        assert!(range.start <= range.end && range.end <= self.len);
        self.off += range.start;
        self.len = range.end - range.start;
        self
    }
}

/// Hands out parts of regions, which grow as more is needed.
pub(crate) struct Arena {
    region: Option<Arc<Region>>,
    /// Everything from here on belongs to no part.
    used: usize,
    /// Size of the next region.
    next: usize,
}

/// Parts start at multiples of a cache line.
const ALIGN: usize = 64;

impl Arena {
    const MAX: usize = 16 << 20;

    pub(crate) fn new(first: usize) -> Arena {
        Arena { region: None, used: 0, next: first }
    }
    pub(crate) fn part(&mut self, len: usize) -> Part {
        let region = match &self.region {
            Some(r) if r.cap - self.used >= len => r,
            _ => {
                let r = Region::new(self.next.max(len));
                self.next = (self.next * 4).clamp(HUGE, Self::MAX);
                self.used = 0;
                self.region.insert(r)
            }
        };
        let off = self.used;
        self.used = (off + len).next_multiple_of(ALIGN).min(region.cap);
        Part { region: region.clone(), off, len }
    }
    /// A part with room for `n` values.
    pub(crate) fn table<T: Plain>(&mut self, n: usize) -> Part {
        self.part(n * size_of::<T>())
    }
    /// Shortens `part`, reusing the rest if it is the latest one.
    pub(crate) fn shorten(&mut self, part: Part, len: usize) -> Part {
        let end = (part.off + part.len).next_multiple_of(ALIGN);
        if self.region.as_ref().is_some_and(|r| {
            Arc::ptr_eq(r, &part.region) && self.used == end.min(r.cap)
        }) {
            assert!(len <= part.len);
            self.used = (part.off + len).next_multiple_of(ALIGN).min(part.region.cap);
        }
        part.narrow(0..len)
    }
}

/// An immutable slice that owns its memory or a share of it.
pub struct Buf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    owner: Owner,
}
enum Owner {
    /// A `Vec` of this capacity.
    Vec(usize),
    Region(#[allow(dead_code)] Arc<Region>),
}
// SAFETY: a `Buf` is an owned, immutable `[T]`; its region is `Send + Sync`.
unsafe impl<T: Copy + Send> Send for Buf<T> {}
// SAFETY: as above.
unsafe impl<T: Copy + Sync> Sync for Buf<T> {}

impl<T: Copy> From<Vec<T>> for Buf<T> {
    /// Takes the memory over as it is, spare capacity included.
    fn from(v: Vec<T>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        // SAFETY: a `Vec`'s pointer is never null.
        let ptr = unsafe { NonNull::new_unchecked(v.as_mut_ptr()) };
        Buf { ptr, len: v.len(), owner: Owner::Vec(v.capacity()) }
    }
}
impl<T: Copy> Deref for Buf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` and `len` describe initialized values that `owner`
        // keeps alive and nobody writes to.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}
impl<T: Copy> Drop for Buf<T> {
    fn drop(&mut self) {
        if let Owner::Vec(cap) = self.owner {
            // SAFETY: the parts come from the `Vec` in `From<Vec<T>>`.
            drop(unsafe { Vec::from_raw_parts(self.ptr.as_ptr(), self.len, cap) });
        }
    }
}
impl<T: Copy + std::fmt::Debug> std::fmt::Debug for Buf<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_are_zeroed_and_outlive_their_makers() {
        for cap in [1, 100, 70_000, HUGE - 1, HUGE, 3 * HUGE + 5] {
            let mut p = Arena::new(cap).part(cap);
            if cap >= HUGE {
                assert_eq!(p.ptr::<u8>() as usize % HUGE, 0);
            }
            assert!(p.get::<u8>().iter().all(|&b| b == 0));
            p.get::<u8>()[cap - 1] = 7;
            let b: Buf<u8> = p.narrow(cap - 1..cap).freeze();
            assert_eq!(*b, [7]);
        }
    }

    #[test]
    fn parts_are_disjoint() {
        let mut r = crate::testing::Rng::new(3);
        let mut arena = Arena::new(1000);
        let mut parts = Vec::new();
        for i in 0..3000usize {
            let len = [0, 1, 63, 64, 65, 5000, 300_000][r.below(if i % 100 == 0 { 7 } else { 6 })];
            let mut p = arena.part(len);
            if r.below(3) == 0 {
                p.get::<u8>().fill(0xEE);
                p = arena.shorten(p, len / 2);
            }
            p.get::<u8>().fill(i as u8);
            parts.push(p);
        }
        for (i, p) in parts.into_iter().enumerate() {
            assert!(p.freeze::<u8>().iter().all(|&b| b == i as u8), "part {i}");
        }
    }

    #[test]
    fn shortening_an_older_part_frees_nothing() {
        let mut arena = Arena::new(10_000);
        let a = arena.part(200);
        let mut b = arena.part(200);
        b.get::<u8>().fill(1);
        let _a = arena.shorten(a, 10);
        arena.part(200).get::<u8>().fill(2);
        assert_eq!(*b.freeze::<u8>(), [1; 200]);
    }

    #[test]
    fn tables_hold_whole_values() {
        let mut arena = Arena::new(100);
        arena.part(3);
        let mut t = arena.table::<u64>(5);
        t.get::<u64>().copy_from_slice(&[1, 2, 3, 4, u64::MAX]);
        assert_eq!(*t.freeze::<u64>(), [1, 2, 3, 4, u64::MAX]);
    }

    #[test]
    fn vectors_are_taken_over_in_place() {
        let mut v = Vec::with_capacity(100);
        v.extend([1u16, 2, 3]);
        let p = v.as_ptr();
        let b = Buf::from(v);
        assert_eq!((b.as_ptr(), &*b), (p, &[1, 2, 3][..]));
        assert!(Buf::from(Vec::<u64>::new()).is_empty());
    }
}
