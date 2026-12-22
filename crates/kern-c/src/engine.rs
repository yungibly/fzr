//! The vector code built once for each instruction set.
// See `lanes`: a caller vouches for the CPU and the pointers, and there is
// nothing to add in each function.
#![allow(unsafe_op_in_unsafe_fn)]
#[cfg(target_arch = "x86_64")]
use crate::avx2;
#[cfg(target_arch = "x86_64")]
use crate::avx512;
use crate::front::{self, Engine, Front, Group, Job, List, Scratch, Stream};
use crate::lanes::*;
#[cfg(target_arch = "aarch64")]
use crate::neon;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::nibble;
use crate::plan::Plan;
use crate::single::Single;
use fzr_core::Chunk;
use fzr_core::kernel::Hit;

macro_rules! engine {
    (
        $name:ident: $features:literal,
        ordered_rows: $ordered:literal,
        sift_rows: $sift:literal,
        always_single: $always:literal,
        lanes: $lanes:ty,
        codes: $codes:ty,
        functions: $functions:ident,
    ) => {
        pub struct $name {
            codes: $codes,
            order: Order,
            sieve: Sieve,
            single: Option<Single<$lanes>>,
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
                let codes = <$codes>::new(p)?;
                Some($name {
                    codes,
                    order: Order::new::<$lanes, _>(&codes, rows),
                    sieve: Sieve::new(&p.pattern, p.case_sensitive),
                    single: Single::new(p).filter(|s| $always || s.all_strong),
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
                match &self.single {
                    Some(x) => x.run(self, p, chunk, candidates, &mut s.blocks, &mut s.rows, out),
                    None => front::run(self, p, chunk, candidates, s, out),
                }
            }
            #[target_feature(enable = $features)]
            unsafe fn one(&self, x: Text, b: Batch, out: &mut [u8; 64]) {
                score_single::<$lanes, _>(&self.codes, x, b, out)
            }
            #[target_feature(enable = $features)]
            unsafe fn short<const M: usize>(&self, x: Text, b: Batch, out: &mut [u8; 64]) {
                score_short::<$lanes, _, M>(&self.codes, x, b, out)
            }
            #[target_feature(enable = $features)]
            unsafe fn sift_batch(&self, text: *const u8, b: Batch) -> u64 {
                sift::<$lanes>(&self.sieve, text, b)
            }
            #[target_feature(enable = $features)]
            unsafe fn match_long(&self, x: Text, b: Batch, t: &mut Columns) -> u64 {
                match_long::<$lanes, _>(&self.codes, &self.order, x, b, t)
            }
            #[target_feature(enable = $features)]
            unsafe fn long(&self, x: Text, b: Batch, t: &mut Columns, out: &mut [u8; 64]) {
                score_long::<$lanes, _>(&self.codes, &self.order, x, b, t, out)
            }
        }

        impl $name {
            #[target_feature(enable = $features)]
            unsafe fn finish_batch(&self, job: &Job<Self>, s: &mut Scratch, batch: usize) {
                s.finish(job, batch)
            }
            #[target_feature(enable = $features)]
            unsafe fn score_list(&self, job: &Job<Self>, s: &mut Scratch, at: usize, n: usize) {
                s.finish_list(job, at, n)
            }
        }

        impl Front for $name {
            #[inline(always)]
            unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
                self.codes.blocks(text, from, count, s)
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
                self.codes.item(text, from, len, blocks, s)
            }
            #[inline(always)]
            unsafe fn list(&self, g: &Group, s: &Stream, list: &mut List) -> bool {
                self.codes.list(g, s, list)
            }
        }

        impl Engine for $name {
            const N: usize = <$lanes>::N;
            const ORDERED_ROWS: usize = $ordered;
            const SIFT_ROWS: usize = $sift;
            #[inline(always)]
            unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64 {
                $functions::with_signature(sigs, sig)
            }
            #[inline(always)]
            unsafe fn hits(&self, scores: &[u16], base: usize, to: *mut Hit) -> usize {
                $functions::hits(scores, base, to)
            }
            #[inline(always)]
            unsafe fn hits_of(
                &self,
                scores: &[u8; 64],
                ids: &[u32; 64],
                n: usize,
                to: *mut Hit,
            ) -> usize {
                $functions::hits_of(scores, ids, n, to)
            }
            #[inline(always)]
            unsafe fn finish_list(&self, job: &Job<Self>, s: &mut Scratch, at: usize, n: usize) {
                self.score_list(job, s, at, n)
            }
            #[inline(always)]
            unsafe fn finish(&self, job: &Job<Self>, s: &mut Scratch, batch: usize) {
                self.finish_batch(job, s, batch)
            }
            #[inline(always)]
            unsafe fn prefetch(&self, text: *const u8) {
                // Most items take two cache lines.
                <$lanes>::prefetch(text);
                <$lanes>::prefetch(text.wrapping_add(64));
            }
            #[inline(always)]
            unsafe fn sift(&self, text: *const u8, b: Batch) -> u64 {
                self.sift_batch(text, b)
            }
            #[inline(always)]
            unsafe fn matching(&self, x: Text, b: Batch, t: &mut Columns) -> u64 {
                self.match_long(x, b, t)
            }
            #[inline(always)]
            unsafe fn score(&self, x: Text, b: Batch, t: &mut Columns, out: &mut [u8; 64]) {
                match self.rows {
                    1 => self.one(x, b, out),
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
    };
}

#[cfg(target_arch = "x86_64")]
engine!(
    Avx512: "avx512f,avx512bw,avx512vbmi,avx512vbmi2,avx512vpopcntdq,avx2,popcnt,lzcnt,bmi1,bmi2",
    ordered_rows: 3,
    sift_rows: 9,
    always_single: false,
    lanes: avx512::L64,
    codes: avx512::Codes,
    functions: avx512,
);
#[cfg(target_arch = "x86_64")]
engine!(
    Avx2: "avx2,popcnt,lzcnt,bmi1,bmi2",
    ordered_rows: 1,
    sift_rows: 5,
    always_single: true,
    lanes: avx2::L32,
    codes: nibble::Codes<avx2::L32>,
    functions: avx2,
);
#[cfg(target_arch = "aarch64")]
engine!(
    Neon: "neon",
    ordered_rows: 1,
    sift_rows: 5,
    always_single: true,
    lanes: neon::L16,
    codes: nibble::Codes<neon::L16>,
    functions: neon,
);
