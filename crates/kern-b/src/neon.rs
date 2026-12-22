use crate::simd::{Aligned, HIGH, Sets, Simd};
use std::arch::aarch64::*;

#[derive(Clone, Copy)]
pub struct Neon;

type Block = [uint8x16_t; 4];

static WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

#[inline(always)]
unsafe fn block(p: *const u8) -> Block {
    unsafe { [vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)), vld1q_u8(p.add(48))] }
}

/// Bit `i` for byte `i`, of which all bits must be set, or none.
#[inline(always)]
unsafe fn bits(v: Block) -> u64 {
    unsafe {
        let w = vld1q_u8(WEIGHTS.as_ptr());
        let [a, b, c, d] = v.map(|v| vandq_u8(v, w));
        let sum = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sum, sum)))
    }
}

// SAFETY (all blocks): every aarch64 CPU this is built for has NEON, and the
// caller promises valid pointers for what is read and written.
impl Simd for Neon {
    #[inline(always)]
    unsafe fn find(p: *const u8, c: u8, letter: bool) -> u64 {
        unsafe {
            let (case, c) = (vdupq_n_u8(if letter { 0x20 } else { 0 }), vdupq_n_u8(c));
            bits(block(p).map(|v| vceqq_u8(vorrq_u8(v, case), c)))
        }
    }
    #[inline(always)]
    unsafe fn within<const K: usize>(p: *const u8, sets: &Sets<K>) -> [u64; K] {
        unsafe {
            let v = block(p);
            let low = v.map(|v| vandq_u8(v, vdupq_n_u8(15)));
            let high = v.map(|v| Self::look_up(&HIGH, vshrq_n_u8::<4>(v)));
            std::array::from_fn(|k| {
                let mut is = high;
                for (is, low) in is.iter_mut().zip(low) {
                    *is = vtstq_u8(*is, Self::look_up(&sets.low[k], low));
                }
                bits(is)
            })
        }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault and changes nothing.
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags, readonly));
        }
    }
    #[inline(always)]
    unsafe fn decode(sets: [u64; 3], table: &Aligned<64>, out: *mut u8) {
        unsafe {
            let bit = vld1q_u8(WEIGHTS.as_ptr());
            for part in 0..4 {
                let mut n = vdupq_n_u8(0);
                for k in 0..3 {
                    let set = (sets[k] >> (part * 16)) as u16;
                    let both = vcombine_u8(vdup_n_u8(set as u8), vdup_n_u8((set >> 8) as u8));
                    n = vorrq_u8(n, vandq_u8(vtstq_u8(both, bit), vdupq_n_u8(1 << k)));
                }
                vst1q_u8(out.add(part * 16), Self::look_up(table, n));
            }
        }
    }
    #[inline(always)]
    unsafe fn widen(from: *const u8, out: *mut u16) -> u64 {
        unsafe {
            let v = block(from);
            for (k, v) in v.into_iter().enumerate() {
                vst1q_u16(out.add(k * 16), vmovl_u8(vget_low_u8(v)));
                vst1q_u16(out.add(k * 16 + 8), vmovl_high_u8(v));
            }
            bits(v.map(|v| vtstq_u8(v, v)))
        }
    }

    #[inline(always)]
    unsafe fn copy(p: *const u8, fold: bool, out: *mut u8) {
        unsafe {
            let case = vdupq_n_u8(if fold { 0x20 } else { 0 });
            for (k, v) in block(p).into_iter().enumerate() {
                let upper = vcltq_u8(vsubq_u8(v, vdupq_n_u8(b'A')), vdupq_n_u8(26));
                vst1q_u8(out.add(k * 16), vorrq_u8(v, vandq_u8(upper, case)));
            }
        }
    }

    const N: usize = 16;
    type V = uint8x16_t;
    /// All bits of a byte are set, or none.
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
    unsafe fn add(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vaddq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vqsubq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vorrq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn and(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vmaxq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn high_nibble(a: uint8x16_t) -> uint8x16_t {
        unsafe { vshrq_n_u8::<4>(a) }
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
    unsafe fn has(a: uint8x16_t, bit: uint8x16_t) -> uint8x16_t {
        unsafe { vtstq_u8(a, bit) }
    }
    #[inline(always)]
    unsafe fn both(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn ge(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vandq_u8(m, vcgeq_u8(a, b)) }
    }
    #[inline(always)]
    unsafe fn unless(m: uint8x16_t, v: uint8x16_t) -> uint8x16_t {
        unsafe { vbicq_u8(v, m) }
    }
    #[inline(always)]
    unsafe fn count(m: uint8x16_t, v: uint8x16_t) -> uint8x16_t {
        unsafe { vsubq_u8(v, m) }
    }
    #[inline(always)]
    unsafe fn pick(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, a, b) }
    }
    #[inline(always)]
    unsafe fn pick_max(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, vmaxq_u8(a, b), c) }
    }
    #[inline(always)]
    unsafe fn look_up(table: &Aligned<64>, i: uint8x16_t) -> uint8x16_t {
        unsafe { vqtbl1q_u8(vld1q_u8(table.0.as_ptr()), i) }
    }
    #[inline(always)]
    unsafe fn nth(table: &Aligned<64>, i: uint8x16_t) -> uint8x16_t {
        unsafe { vqtbl2q_u8(vld1q_u8_x2(table.0.as_ptr()), i) }
    }
    const NTH: usize = 31;
    #[inline(always)]
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>) {
        // SAFETY: as above.
        unsafe {
            let mut a = [vdupq_n_u8(0); 16];
            for l in 0..16 {
                a[l] = vld1q_u8(p.add(from[l]));
            }
            // Interleaving the halves four times transposes 16 by 16.
            for _ in 0..4 {
                let last = a;
                for k in 0..8 {
                    a[2 * k] = vzip1q_u8(last[k], last[k + 8]);
                    a[2 * k + 1] = vzip2q_u8(last[k], last[k + 8]);
                }
            }
            for (c, v) in a.into_iter().enumerate() {
                vst1q_u8(out.0.as_mut_ptr().add(c * 16), v);
            }
        }
    }
    #[inline(always)]
    unsafe fn keep(m: uint8x16_t, out: *mut u8) {
        unsafe { vst1q_u8(out, m) }
    }
    const KEPT: usize = 16;
    #[inline(always)]
    unsafe fn kept(p: *const u8, l: usize) -> bool {
        unsafe { *p.add(l) != 0 }
    }
}
