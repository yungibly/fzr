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
    unsafe fn count(a: uint8x16_t, m: uint8x16_t) -> uint8x16_t {
        unsafe { vsubq_u8(a, m) }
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
        let m = m.map(|m| vandq_u8(m, bit));
        let all = vpaddq_u8(vpaddq_u8(m[0], m[1]), vpaddq_u8(m[2], m[3]));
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
            let part = |i: usize| {
                let v = vld1q_u8(text.add(16 * i));
                let (low, high) = (Self::low(v), Self::high(v));
                let look = |[l, h]: [uint8x16_t; 2]| {
                    vtstq_u8(vqtbl1q_u8(l, low), vqtbl1q_u8(h, high))
                };
                let found = look(pairs[0]);
                if both { vorrq_u8(found, look(pairs[1])) } else { found }
            };
            bits([part(0), part(1), part(2), part(3)])
        }
    }
    #[inline(always)]
    unsafe fn shuffle(from: *const u8, order: u64, to: *mut u8) {
        unsafe {
            let v = vcombine_u8(vld1_u8(from), vdup_n_u8(0));
            vst1_u8(to, vqtbl1_u8(v, vcreate_u8(order)));
        }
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
            let two = |k: usize| {
                let s = vld1q_u64(s.as_ptr().add(k));
                let has = vceqq_u64(vandq_u64(s, want), want);
                vandq_u64(has, vld1q_u64(BITS.as_ptr().add(k)))
            };
            let sum = vaddq_u64(vaddq_u64(two(0), two(2)), vaddq_u64(two(4), two(6)));
            all |= vaddvq_u64(sum) << (8 * i);
        }
    }
    for (i, s) in rest.iter().enumerate() {
        all |= ((s & sig == sig) as u64) << (8 * eights.len() + i);
    }
    all
}
