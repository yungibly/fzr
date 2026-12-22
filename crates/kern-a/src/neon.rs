//! NEON, which every aarch64 target has.
use crate::simd::*;
use core::arch::aarch64::*;

#[derive(Clone, Copy)]
pub struct Neon;

// SAFETY (all blocks): NEON is part of the aarch64 baseline, and pointers are
// valid as each method's documentation demands.
impl Simd for Neon {
    const LANES: usize = 16;
    type V = uint8x16_t;
    type M = uint8x16_t;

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
    unsafe fn table(t: &[u8; 16]) -> uint8x16_t {
        unsafe { vld1q_u8(t.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn lut(t: uint8x16_t, i: uint8x16_t) -> uint8x16_t {
        unsafe { vqtbl1q_u8(t, i) }
    }
    #[inline(always)]
    unsafe fn lut_low(t: uint8x16_t, i: uint8x16_t) -> uint8x16_t {
        unsafe { vqtbl1q_u8(t, vandq_u8(i, vdupq_n_u8(15))) }
    }
    #[inline(always)]
    unsafe fn high_nibble(v: uint8x16_t) -> uint8x16_t {
        unsafe { vshrq_n_u8(v, 4) }
    }
    #[inline(always)]
    unsafe fn add(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vaddq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn adds(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vqaddq_u8(a, b) }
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
    unsafe fn or(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vorrq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn xor(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { veorq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn no_lanes() -> uint8x16_t {
        unsafe { vdupq_n_u8(0) }
    }
    #[inline(always)]
    unsafe fn eq(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vceqq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vceqq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn gt_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vcgtq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vcgeq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn mask_or(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vorrq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn select(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, a, b) }
    }
    #[inline(always)]
    unsafe fn keep(m: uint8x16_t, a: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, a) }
    }
    #[inline(always)]
    unsafe fn inc(m: uint8x16_t, a: uint8x16_t) -> uint8x16_t {
        unsafe { vsubq_u8(a, m) }
    }
    #[inline(always)]
    unsafe fn bits(m: uint8x16_t) -> u64 {
        const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let w = vandq_u8(m, vld1q_u8(WEIGHTS.as_ptr()));
            let w = vpaddq_u8(w, w);
            let w = vpaddq_u8(w, w);
            let w = vpaddq_u8(w, w);
            u64::from(vgetq_lane_u16(vreinterpretq_u16_u8(w), 0))
        }
    }
    #[inline(always)]
    unsafe fn largest(v: uint8x16_t) -> u8 {
        unsafe { vmaxvq_u8(v) }
    }
    #[inline(always)]
    unsafe fn transpose(rows: &[*const u8; MAX_LANES], at: usize, out: &mut [uint8x16_t; BLOCK]) {
        unsafe {
            let mut a = [vdupq_n_u8(0); 16];
            for i in 0..16 {
                a[i] = vld1q_u8(rows[i].add(at));
            }
            for _ in 0..4 {
                let mut b = [vdupq_n_u8(0); 16];
                for i in 0..8 {
                    b[2 * i] = vzip1q_u8(a[i], a[i + 8]);
                    b[2 * i + 1] = vzip2q_u8(a[i], a[i + 8]);
                }
                a = b;
            }
            *out = a;
        }
    }
}
