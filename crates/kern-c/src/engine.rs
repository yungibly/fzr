//! The vector code built once for each instruction set.
use crate::front::{self, Engine, Front, Group, Job, List, Scratch, Stream};
use crate::lanes::*;
use crate::plan::Plan;
use fzr_core::Chunk;
use fzr_core::kernel::Hit;

macro_rules! engine {
    ($name:ident, $features:literal, $lanes:ty, $codes:ty, $new:expr, $with_signature:path, $hits:path, $hits_of:path) => {
        pub struct $name {
            codes: $codes,
            order: Order,
            sieve: Sieve,
            pub rows: usize,
        }

        impl $name {
            /// None if this cannot handle the pattern.
            ///
            /// # Safety
            /// The CPU must have the features.
            #[target_feature(enable = $features)]
            pub unsafe fn new(p: &Plan) -> Option<$name> {
                let rows = p.pattern.len();
                if rows == 0 || rows > MAX_ROWS {
                    return None;
                }
                // SAFETY: passed on.
                let codes: $codes = unsafe { $new(p) }?;
                Some($name {
                    codes,
                    order: Order::new::<$lanes, _>(&codes, rows),
                    sieve: Sieve::new(&p.pattern, p.case_sensitive),
                    rows,
                })
            }
            /// `FuzzyKernel::run`, except that `s.rows` must be prepared.
            ///
            /// # Safety
            /// The CPU must have the features.
            #[target_feature(enable = $features)]
            pub unsafe fn run(
                &self,
                p: &Plan,
                chunk: &Chunk,
                candidates: Option<&[u64]>,
                s: &mut Scratch,
                out: &mut Vec<Hit>,
            ) {
                // SAFETY: passed on.
                unsafe { front::run(self, p, chunk, candidates, s, out) }
            }
            #[target_feature(enable = $features)]
            unsafe fn single(&self, x: Text, b: Batch, out: &mut [u8; 64]) {
                unsafe { score_single::<$lanes, _>(&self.codes, x, b, out) }
            }
            #[target_feature(enable = $features)]
            unsafe fn short<const M: usize>(&self, x: Text, b: Batch, out: &mut [u8; 64]) {
                unsafe { score_short::<$lanes, _, M>(&self.codes, x, b, out) }
            }
            #[target_feature(enable = $features)]
            unsafe fn sift_batch(&self, text: *const u8, b: Batch) -> u64 {
                unsafe { sift::<$lanes>(&self.sieve, text, b) }
            }
            #[target_feature(enable = $features)]
            unsafe fn match_long(&self, x: Text, b: Batch, t: &mut Columns) -> u64 {
                unsafe { match_long::<$lanes, _>(&self.codes, &self.order, x, b, t) }
            }
            #[target_feature(enable = $features)]
            unsafe fn long(&self, x: Text, b: Batch, t: &mut Columns, out: &mut [u8; 64]) {
                unsafe { score_long::<$lanes, _>(&self.codes, &self.order, x, b, t, out) }
            }
        }

        impl $name {
            #[target_feature(enable = $features)]
            unsafe fn finish_batch(&self, job: &Job<Self>, s: &mut Scratch, batch: usize) {
                unsafe { s.finish(job, batch) }
            }
            #[target_feature(enable = $features)]
            unsafe fn score_list(&self, job: &Job<Self>, s: &mut Scratch, at: usize, n: usize) {
                unsafe { s.finish_list(job, at, n) }
            }
        }

        impl Front for $name {
            #[inline(always)]
            unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
                unsafe { self.codes.blocks(text, from, count, s) }
            }
            #[inline(always)]
            unsafe fn item(
                &self,
                text: *const u8,
                from: usize,
                len: usize,
                blocks: usize,
                s: &mut Stream,
            ) {
                unsafe { self.codes.item(text, from, len, blocks, s) }
            }
            #[inline(always)]
            unsafe fn list(&self, g: &Group, s: &Stream, list: &mut List) -> u64 {
                unsafe { self.codes.list(g, s, list) }
            }
        }

        impl Engine for $name {
            const N: usize = <$lanes>::N;
            #[inline(always)]
            unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64 {
                #[allow(unused_unsafe)]
                unsafe { $with_signature(sigs, sig) }
            }
            #[inline(always)]
            unsafe fn hits(&self, scores: &[u16], base: usize, to: *mut Hit) -> usize {
                unsafe { $hits(scores, base, to) }
            }
            #[inline(always)]
            unsafe fn hits_of(
                &self,
                scores: &[u8; 64],
                ids: &[u32; 64],
                n: usize,
                to: *mut Hit,
            ) -> usize {
                unsafe { $hits_of(scores, ids, n, to) }
            }
            #[inline(always)]
            unsafe fn finish_list(&self, job: &Job<Self>, s: &mut Scratch, at: usize, n: usize) {
                unsafe { self.score_list(job, s, at, n) }
            }
            #[inline(always)]
            unsafe fn finish(&self, job: &Job<Self>, s: &mut Scratch, batch: usize) {
                unsafe { self.finish_batch(job, s, batch) }
            }
            #[inline(always)]
            unsafe fn sift(&self, text: *const u8, b: Batch) -> u64 {
                unsafe { self.sift_batch(text, b) }
            }
            #[inline(always)]
            unsafe fn matching(&self, x: Text, b: Batch, t: &mut Columns) -> u64 {
                unsafe { self.match_long(x, b, t) }
            }
            #[inline(always)]
            unsafe fn score(&self, x: Text, b: Batch, t: &mut Columns, out: &mut [u8; 64]) {
                unsafe {
                    match self.rows {
                        1 => self.single(x, b, out),
                        2 => self.short::<2>(x, b, out),
                        3 => self.short::<3>(x, b, out),
                        4 => self.short::<4>(x, b, out),
                        5 => self.short::<5>(x, b, out),
                        6 => self.short::<6>(x, b, out),
                        7 => self.short::<7>(x, b, out),
                        8 => self.short::<8>(x, b, out),
                        _ => self.long(x, b, t, out),
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
engine!(
    Avx512,
    "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vpopcntdq,avx2,popcnt,lzcnt,bmi1,bmi2",
    crate::avx512::L64,
    crate::avx512::Codes,
    crate::avx512::Codes::new,
    crate::avx512::with_signature,
    crate::avx512::hits,
    crate::avx512::hits_of
);
#[cfg(target_arch = "x86_64")]
engine!(
    Avx2,
    "avx2,popcnt,lzcnt,bmi1,bmi2",
    crate::avx2::L32,
    crate::nibble::Codes<crate::avx2::L32>,
    crate::nibble::Codes::<crate::avx2::L32>::new,
    crate::avx2::with_signature,
    front::hits,
    front::hits_of
);
#[cfg(target_arch = "aarch64")]
engine!(
    Neon,
    "neon",
    crate::neon::L16,
    crate::nibble::Codes<crate::neon::L16>,
    crate::nibble::Codes::<crate::neon::L16>::new,
    crate::neon::with_signature,
    front::hits,
    front::hits_of
);
