//! See DESIGN.md.
#[cfg(target_arch = "x86_64")]
mod avx512;
mod front;
mod lanes;
mod plan;
mod sparse;

use front::{Scratch as Work, Stream};
use fzr_core::Chunk;
use fzr_core::kernel::*;
use lanes::*;
use plan::Plan;

pub struct Kernel {
    plan: Plan,
    t: Option<E512>,
}

struct E512 { c: avx512::Codes, o: Order, rows: usize }

impl front::Front for E512 {
    #[inline(always)]
    unsafe fn blocks(&self, text: *const u8, from: usize, count: usize, s: &mut Stream) {
        unsafe { self.c.blocks(text, from, count, s) }
    }
    #[inline(always)]
    unsafe fn block(&self, t: *const u8, at: usize, mask: u64, s: &mut Stream, n: usize) -> usize {
        unsafe { self.c.block(t, at, mask, s, n) }
    }
}
pub static SHORT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4);
impl front::Engine for E512 {
    const N: usize = 64;
    #[inline(always)]
    unsafe fn with_signature(&self, sigs: &[u64], sig: u64) -> u64 {
        unsafe { avx512::with_signature(sigs, sig) }
    }
    #[inline(always)]
    unsafe fn matching(&self, b: &Batch, t: &mut Columns) -> Option<u64> {
        if self.rows <= SHORT.load(std::sync::atomic::Ordering::Relaxed) { return None }
        Some(unsafe { matching(&self.c, &self.o, b, t) })
    }
    #[inline(always)]
    unsafe fn score(&self, b: &Batch, t: &mut Columns, out: &mut [u8; 64]) {
        unsafe {
            if self.rows > SHORT.load(std::sync::atomic::Ordering::Relaxed) { return long(&self.c, &self.o, b, t, out); }
            match self.rows {
                1 => single(&self.c, b, out),
                2 => multi::<2>(&self.c, b, out),
                3 => multi::<3>(&self.c, b, out),
                4 => multi::<4>(&self.c, b, out),
                5 => multi::<5>(&self.c, b, out),
                6 => multi::<6>(&self.c, b, out),
                _ => unreachable!(),
            }
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn single(d: &avx512::Codes, b: &lanes::Batch, out: &mut [u8; 64]) {
    unsafe { lanes::score_single::<avx512::L64, _>(d, b, out) }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn multi<const M: usize>(d: &avx512::Codes, b: &lanes::Batch, out: &mut [u8; 64]) {
    unsafe { lanes::score_short::<avx512::L64, _, M>(d, b, out) }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn matching(d: &avx512::Codes, o: &Order, b: &lanes::Batch, t: &mut Columns) -> u64 {
    unsafe { lanes::match_long::<avx512::L64, _>(d, o, b, t) }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn long(d: &avx512::Codes, o: &Order, b: &lanes::Batch, t: &mut Columns, out: &mut [u8; 64]) {
    unsafe { lanes::score_long::<avx512::L64, _>(d, o, b, t, out) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn run512(k: &E512, p: &Plan, c: &Chunk, cand: Option<&[u64]>, s: &mut Work, out: &mut Vec<Hit>) {
    unsafe { front::run(k, p, c, cand, s, out) }
}

#[derive(Default)]
pub struct Scratch(Work);

impl FuzzyKernel for Kernel {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        let plan = Plan::new(p);
        let ok = plan.distinct.len() <= plan::MAX_CODES && plan.pattern.len() <= lanes::MAX_ROWS;
        let t = ok.then(|| unsafe { let c = avx512::codes(&plan); E512 { o: Order::new::<avx512::L64, _>(&c, plan.pattern.len()), c, rows: plan.pattern.len() }});
        Kernel { plan, t }
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        s.0.rows.prepare(&self.plan);
        if let Some(t) = &self.t {
            unsafe { run512(t, &self.plan, c, cand, &mut s.0, out) };
            return;
        }
        for i in 0..c.len() {
            let has = |b: &[u64]| b[i / 64] >> (i % 64) & 1 == 1;
            if has(&c.meta().non_ascii) || c.is_dead(i) || cand.is_some_and(|b| !has(b)) {
                continue;
            }
            if let Some(score) = s.0.rows.score(&self.plan, c.text(i)) {
                out.push(Hit { item: i as u32, score });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn verify() {
        for s in [4, 1] {
            super::SHORT.store(s, std::sync::atomic::Ordering::Relaxed);
            for seed in 1..8 {
                fzr_core::kernel_harness::verify::<super::Kernel>(seed, 1000);
            }
        }
    }
}
