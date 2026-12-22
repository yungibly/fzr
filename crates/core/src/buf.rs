//! Memory for chunks: large mapped regions, and slices that keep them alive.
use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous, munmap};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::Arc;

/// Size and alignment at which x86-64 and most aarch64 kernels can back
/// memory with a single huge page.
pub(crate) const HUGE: usize = 2 << 20;

/// Zeroed memory straight from the kernel, untouched until written. It hands
/// out raw pointers only; whoever carves it up keeps the parts disjoint.
pub(crate) struct Region {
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
    pub(crate) fn new(cap: usize) -> Arc<Region> {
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
            std::alloc::handle_alloc_error(std::alloc::Layout::new::<[u8; HUGE]>())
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
    pub(crate) fn cap(&self) -> usize {
        self.cap
    }
    /// Pointer to byte `off`, valid for the `cap() - off` bytes from there.
    pub(crate) fn at(&self, off: usize) -> *mut u8 {
        assert!(off <= self.cap);
        // SAFETY: within the mapping or one past its end.
        unsafe { self.ptr.add(off) }
    }
}
impl Drop for Region {
    fn drop(&mut self) {
        // SAFETY: the mapping was made by `new`, and every user of its memory
        // holds the `Arc` that is now gone.
        let _ = unsafe { munmap(self.map.cast(), self.map_len) };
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

impl<T: Copy> Buf<T> {
    /// # Safety
    /// `ptr` must be aligned and point to `len` initialized values inside
    /// `region`, which nobody writes to for as long as the region exists.
    pub(crate) unsafe fn from_region(region: Arc<Region>, ptr: *mut T, len: usize) -> Self {
        Buf { ptr: NonNull::new(ptr).unwrap(), len, owner: Owner::Region(region) }
    }
}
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
            let r = Region::new(cap);
            assert!(r.cap() >= cap);
            if cap >= HUGE {
                assert_eq!(r.at(0) as usize % HUGE, 0);
            }
            let last = r.at(cap - 1);
            // SAFETY: inside the region, which nobody else uses.
            let b = unsafe {
                assert_eq!((*r.at(0), *last), (0, 0));
                *last = 7;
                Buf::from_region(r, last, 1)
            };
            assert_eq!(*b, [7]);
        }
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
