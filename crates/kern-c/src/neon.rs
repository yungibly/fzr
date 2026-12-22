//! 16 lanes. Truth values are bytes of all ones or all zeros.
// See `lanes`: a caller vouches for the CPU and the pointers, and there is
// nothing to add in each function.
#![allow(unsafe_op_in_unsafe_fn)]
pub use crate::front::{hits, hits_of};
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
        vdupq_n_u8(b)
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> uint8x16_t {
        vld1q_u8(p)
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: uint8x16_t) {
        vst1q_u8(p, v)
    }
    #[inline(always)]
    unsafe fn load_parts<const SCALE: usize>(base: *const u8, at: *const u32) -> uint8x16_t {
        vld1q_u8(base.add(SCALE * *at as usize))
    }
    #[inline(always)]
    unsafe fn prefetch(p: *const u8) {
        // SAFETY: a prefetch never faults.
        // Miri knows no assembly.
        if !cfg!(miri) {
            std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, readonly))
        }
    }
    #[inline(always)]
    unsafe fn add(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vaddq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn sub(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vsubq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn subs(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vqsubq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn max(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vmaxq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn and_v(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vandq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn or_v(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vorrq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn lookup(table: uint8x16_t, i: uint8x16_t) -> uint8x16_t {
        vqtbl1q_u8(table, i)
    }
    #[inline(always)]
    unsafe fn lookup64(table: &[u8; 64], n: usize, i: uint8x16_t) -> uint8x16_t {
        if n <= 16 {
            vqtbl1q_u8(vld1q_u8(table.as_ptr()), i)
        } else if n <= 32 {
            vqtbl2q_u8(vld1q_u8_x2(table.as_ptr()), i)
        } else {
            vqtbl4q_u8(vld1q_u8_x4(table.as_ptr()), i)
        }
    }
    #[inline(always)]
    unsafe fn sets<const K: usize>(
        pair: &[uint8x16_t; 2],
        sets: &[u8; K],
        text: *const u8,
    ) -> [u64; K] {
        let mut each = [vdupq_n_u8(0); 4];
        for i in 0..4 {
            let v = Self::load(text.add(16 * i));
            each[i] = vandq_u8(
                vqtbl1q_u8(pair[0], vandq_u8(v, vdupq_n_u8(15))),
                vqtbl1q_u8(pair[1], vshrq_n_u8::<4>(v)),
            );
        }
        let mut found = [0; K];
        for k in 0..K {
            let set = vdupq_n_u8(sets[k]);
            found[k] = bits([
                vtstq_u8(each[0], set),
                vtstq_u8(each[1], set),
                vtstq_u8(each[2], set),
                vtstq_u8(each[3], set),
            ]);
        }
        found
    }
    #[inline(always)]
    unsafe fn none() -> uint8x16_t {
        vdupq_n_u8(0)
    }
    #[inline(always)]
    unsafe fn eq(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vceqq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn ge(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vcgeq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn gt(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vcgtq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn and(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vandq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn or(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vorrq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn eq_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vandq_u8(m, vceqq_u8(a, b))
    }
    #[inline(always)]
    unsafe fn ge_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vandq_u8(m, vcgeq_u8(a, b))
    }
    #[inline(always)]
    unsafe fn gt_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vandq_u8(m, vcgtq_u8(a, b))
    }
    #[inline(always)]
    unsafe fn keep(m: uint8x16_t, a: uint8x16_t) -> uint8x16_t {
        vandq_u8(m, a)
    }
    #[inline(always)]
    unsafe fn select(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        vbslq_u8(m, a, b)
    }
    #[inline(always)]
    unsafe fn sub_or(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        vbslq_u8(m, vsubq_u8(a, b), c)
    }
    #[inline(always)]
    unsafe fn max_or(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        vbslq_u8(m, vmaxq_u8(a, b), c)
    }
    #[inline(always)]
    unsafe fn count(a: uint8x16_t, x: uint8x16_t, y: uint8x16_t) -> uint8x16_t {
        vsubq_u8(a, vceqq_u8(x, y))
    }
    #[inline(always)]
    unsafe fn any(m: uint8x16_t) -> bool {
        vmaxvq_u8(m) != 0
    }
    #[inline(always)]
    unsafe fn bits(m: uint8x16_t) -> u64 {
        bits([m, vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0)])
    }
    #[inline(always)]
    unsafe fn zip(a: uint8x16_t, b: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
        (vzip1q_u8(a, b), vzip2q_u8(a, b))
    }
}

/// One bit for each of 64 truth values.
#[inline(always)]
unsafe fn bits(m: [uint8x16_t; 4]) -> u64 {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bit = vld1q_u8(BITS.as_ptr());
    let low = vpaddq_u8(vandq_u8(m[0], bit), vandq_u8(m[1], bit));
    let high = vpaddq_u8(vandq_u8(m[2], bit), vandq_u8(m[3], bit));
    let all = vpaddq_u8(low, high);
    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(all, all)))
}

impl Bytes for L16 {
    #[inline(always)]
    unsafe fn high(v: uint8x16_t) -> uint8x16_t {
        vshrq_n_u8::<4>(v)
    }
    #[inline(always)]
    unsafe fn low(v: uint8x16_t) -> uint8x16_t {
        vandq_u8(v, vdupq_n_u8(15))
    }
    #[inline(always)]
    unsafe fn find(pairs: &[[uint8x16_t; 2]; 2], both: bool, text: *const u8) -> u64 {
        bits([
            find_16(pairs, both, text),
            find_16(pairs, both, text.add(16)),
            find_16(pairs, both, text.add(32)),
            find_16(pairs, both, text.add(48)),
        ])
    }
    #[inline(always)]
    unsafe fn shuffle(from: *const u8, order: &[u8; 16], to: *mut u8) {
        vst1q_u8(to, vqtbl1q_u8(vld1q_u8(from), vld1q_u8(order.as_ptr())))
    }
}

/// A quarter of `Bytes::find`.
#[inline(always)]
unsafe fn find_16(pairs: &[[uint8x16_t; 2]; 2], both: bool, text: *const u8) -> uint8x16_t {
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

/// The items of a group of 64 whose signature has all of `sig`.
#[inline(always)]
pub fn with_signature(sigs: &[u64], sig: u64) -> u64 {
    let mut all = 0;
    let (eights, rest) = sigs.as_chunks::<8>();
    const BITS: [u64; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    for (i, s) in eights.iter().enumerate() {
        // SAFETY: NEON is part of the aarch64 baseline, and all loads stay
        // within `sigs` and `BITS`.
        unsafe {
            let want = vdupq_n_u64(sig);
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
