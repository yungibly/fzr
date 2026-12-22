//! 16 lanes. Truth values are bytes of all ones or all zeros.
use crate::lanes::Lanes;
use crate::nibble::Bytes;
use std::arch::aarch64::*;

#[derive(Clone, Copy)]
pub struct L16;

impl Lanes for L16 {
    type V = uint8x16_t;
    type M = uint8x16_t;
    const N: usize = 16;
    #[inline(always)]
    unsafe fn splat(b: u8) -> uint8x16_t {
        unsafe { vdupq_n_u8(b) }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> uint8x16_t {
        unsafe { vld1q_u8(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: uint8x16_t) {
        unsafe { vst1q_u8(p, v) }
    }
    #[inline(always)]
    unsafe fn load_parts<const SCALE: usize>(base: *const u8, at: *const u32) -> uint8x16_t {
        unsafe { vld1q_u8(base.add(SCALE * *at as usize)) }
    }
    #[inline(always)]
    unsafe fn add(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vaddq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vsubq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn subs(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vqsubq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vmaxq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn and_v(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn or_v(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vorrq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn lookup(table: uint8x16_t, i: uint8x16_t) -> uint8x16_t {
        unsafe { vqtbl1q_u8(table, i) }
    }
    #[inline(always)]
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: uint8x16_t) -> uint8x16_t {
        unsafe {
            if n <= 16 {
                vqtbl1q_u8(vld1q_u8(table.as_ptr()), i)
            } else if n <= 32 {
                vqtbl2q_u8(vld1q_u8_x2(table.as_ptr()), i)
            } else {
                vqtbl4q_u8(vld1q_u8_x4(table.as_ptr()), i)
            }
        }
    }
    #[inline(always)]
    unsafe fn none() -> uint8x16_t {
        unsafe { vdupq_n_u8(0) }
    }
    #[inline(always)]
    unsafe fn eq(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vceqq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn ge(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vcgeq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn gt(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vcgtq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn and(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vorrq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn and_not(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vbicq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vceqq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vcgeq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn gt_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vcgtq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn keep(m: uint8x16_t, a: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, a) }
    }
    #[inline(always)]
    unsafe fn select(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, a, b) }
    }
    #[inline(always)]
    unsafe fn sub_or(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, vsubq_u8(a, b), c) }
    }
    #[inline(always)]
    unsafe fn max_or(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, vmaxq_u8(a, b), c) }
    }
    #[inline(always)]
    unsafe fn count(a: uint8x16_t, x: uint8x16_t, y: uint8x16_t) -> uint8x16_t {
        unsafe { vsubq_u8(a, vceqq_u8(x, y)) }
    }
    #[inline(always)]
    unsafe fn any(m: uint8x16_t) -> bool {
        unsafe { vmaxvq_u8(m) != 0 }
    }
    #[inline(always)]
    unsafe fn bits(m: uint8x16_t) -> u64 {
        unsafe { bits([m, vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0)]) }
    }
    #[inline(always)]
    unsafe fn zip(a: uint8x16_t, b: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
        unsafe { (vzip1q_u8(a, b), vzip2q_u8(a, b)) }
    }
}

/// One bit for each of 64 truth values.
#[inline(always)]
unsafe fn bits(m: [uint8x16_t; 4]) -> u64 {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    unsafe {
        let bit = vld1q_u8(BITS.as_ptr());
        let low = vpaddq_u8(vandq_u8(m[0], bit), vandq_u8(m[1], bit));
        let high = vpaddq_u8(vandq_u8(m[2], bit), vandq_u8(m[3], bit));
        let all = vpaddq_u8(low, high);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(all, all)))
    }
}

impl Bytes for L16 {
    #[inline(always)]
    unsafe fn high(v: uint8x16_t) -> uint8x16_t {
        unsafe { vshrq_n_u8::<4>(v) }
    }
    #[inline(always)]
    unsafe fn low(v: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(v, vdupq_n_u8(15)) }
    }
    #[inline(always)]
    unsafe fn find(pairs: &[[uint8x16_t; 2]; 2], both: bool, text: *const u8) -> u64 {
        unsafe {
            bits([
                find_16(pairs, both, text),
                find_16(pairs, both, text.add(16)),
                find_16(pairs, both, text.add(32)),
                find_16(pairs, both, text.add(48)),
            ])
        }
    }
    #[inline(always)]
    unsafe fn prefetch(p: *const u8) {
        // SAFETY: a prefetch never faults.
        unsafe { std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, readonly)) }
    }
    #[inline(always)]
    unsafe fn shuffle(from: *const u8, order: &[u8; 16], to: *mut u8) {
        unsafe { vst1q_u8(to, vqtbl1q_u8(vld1q_u8(from), vld1q_u8(order.as_ptr()))) }
    }
}

/// A quarter of `Bytes::find`.
#[inline(always)]
unsafe fn find_16(pairs: &[[uint8x16_t; 2]; 2], both: bool, text: *const u8) -> uint8x16_t {
    unsafe {
        let v = vld1q_u8(text);
        let (low, high) = (L16::low(v), L16::high(v));
        let [l, h] = pairs[0];
        let found = vtstq_u8(vqtbl1q_u8(l, low), vqtbl1q_u8(h, high));
        if !both {
            return found;
        }
        let [l, h] = pairs[1];
        vorrq_u8(found, vtstq_u8(vqtbl1q_u8(l, low), vqtbl1q_u8(h, high)))
    }
}

/// The items of a group of 64 whose signature has all of `sig`.
#[inline(always)]
pub fn with_signature(sigs: &[u64], sig: u64) -> u64 {
    let mut all = 0;
    let (eights, rest) = sigs.as_chunks::<8>();
    // SAFETY: NEON is part of the aarch64 baseline, and all loads stay within
    // `sigs` and `BITS`.
    unsafe {
        const BITS: [u64; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
        let want = vdupq_n_u64(sig);
        for (i, s) in eights.iter().enumerate() {
            let mut sum = vdupq_n_u64(0);
            for k in [0, 2, 4, 6] {
                let s = vld1q_u64(s.as_ptr().add(k));
                let has = vceqq_u64(vandq_u64(s, want), want);
                sum = vaddq_u64(sum, vandq_u64(has, vld1q_u64(BITS.as_ptr().add(k))));
            }
            all |= vaddvq_u64(sum) << (8 * i);
        }
    }
    for (i, s) in rest.iter().enumerate() {
        all |= ((s & sig == sig) as u64) << (8 * eights.len() + i);
    }
    all
}
