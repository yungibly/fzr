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
use plan::Plan;

pub struct Kernel {
    plan: Plan,
    t: Option<avx512::Codes>,
}

impl front::Front for (avx512::Codes, usize) {
    #[inline(always)]
    unsafe fn block(&self, t: *const u8, at: usize, mask: u64, s: &mut Stream, n: usize) -> u64 {
        unsafe { self.0.block(t, at, mask, s, n) }
    }
}
impl front::Kernel for (avx512::Codes, usize) {
    const N: usize = 64;
    #[inline(always)]
    fn with_signature(&self, sigs: &[u64], sig: u64) -> u64 {
        unsafe { avx512::with_signature(sigs, sig) }
    }
    #[inline(always)]
    unsafe fn score(&self, b: &lanes::Batch, out: &mut [u8; 64]) -> u64 {
        unsafe {
            match self.1 {
                1 => single(&self.0, b, out),
                2 => multi::<2>(&self.0, 2, b, out),
                3 => multi::<3>(&self.0, 3, b, out),
                4 => multi::<4>(&self.0, 4, b, out),
                5 => multi::<5>(&self.0, 5, b, out),
                6 => multi::<6>(&self.0, 6, b, out),
                m => multi::<0>(&self.0, m, b, out),
            }
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn single(d: &avx512::Codes, b: &lanes::Batch, out: &mut [u8; 64]) -> u64 {
    unsafe { lanes::score_single::<avx512::L64, _>(d, b, out) }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn multi<const M: usize>(
    d: &avx512::Codes,
    m: usize,
    b: &lanes::Batch,
    out: &mut [u8; 64],
) -> u64 {
    unsafe { lanes::score::<avx512::L64, _, M>(d, m, b, out) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn run512(
    k: &(avx512::Codes, usize),
    p: &Plan,
    c: &Chunk,
    cand: Option<&[u64]>,
    s: &mut Work,
    out: &mut Vec<Hit>,
) {
    unsafe { front::run(k, p, c, cand, s, out) }
}

#[derive(Default)]
pub struct Scratch(Work);

impl FuzzyKernel for Kernel {
    type Scratch = Scratch;
    fn new(p: &FuzzyPattern) -> Self {
        let plan = Plan::new(p);
        let ok = plan.distinct.len() <= plan::MAX_CODES && plan.pattern.len() <= lanes::MAX_ROWS;
        let t = ok.then(|| unsafe { avx512::tables(&plan) });
        Kernel { plan, t }
    }
    fn run(&self, c: &Chunk, cand: Option<&[u64]>, s: &mut Scratch, out: &mut Vec<Hit>) {
        s.0.rows.prepare(&self.plan);
        if let Some(t) = &self.t {
            unsafe { run512(&(*t, self.plan.pattern.len()), &self.plan, c, cand, &mut s.0, out) };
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
        for seed in 1..8 {
            fzr_core::kernel_harness::verify::<super::Kernel>(seed, 1000);
        }
    }
}
