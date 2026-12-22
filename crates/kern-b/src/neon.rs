//! NEON, which every aarch64 CPU this is built for has.
use crate::lanes::{Out, Tables};
use crate::simd::{Aligned, HIGH, PLACES, Sets, Simd};
use std::arch::aarch64::*;

#[derive(Clone, Copy)]
pub struct Neon;

type Block = [uint8x16_t; 4];

static WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

// SAFETY (both): there is NEON, and the caller promises a valid pointer.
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

// SAFETY (all blocks): there is NEON, and the caller promises valid pointers
// for what is read and written.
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
    unsafe fn positive(p: *const u16) -> u64 {
        unsafe {
            let part = |k: usize| {
                let v = vmovn_high_u16(
                    vmovn_u16(vld1q_u16(p.add(k * 16))),
                    vld1q_u16(p.add(k * 16 + 8)),
                );
                vtstq_u8(v, v)
            };
            bits([part(0), part(1), part(2), part(3)])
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
    unsafe fn lower(v: uint8x16_t) -> uint8x16_t {
        unsafe {
            let upper = vcltq_u8(vsubq_u8(v, vdupq_n_u8(b'A')), vdupq_n_u8(26));
            vorrq_u8(v, vandq_u8(upper, vdupq_n_u8(0x20)))
        }
    }
    #[inline(always)]
    unsafe fn columns(p: *const u8, from: *const u32) -> [uint8x16_t; 16] {
        unsafe {
            let mut a = [vdupq_n_u8(0); 16];
            for l in 0..16 {
                a[l] = vld1q_u8(p.add(*from.add(l) as usize));
            }
            // Interleaving the halves four times transposes 16 by 16.
            for _ in 0..4 {
                let last = a;
                for k in 0..8 {
                    a[2 * k] = vzip1q_u8(last[k], last[k + 8]);
                    a[2 * k + 1] = vzip2q_u8(last[k], last[k + 8]);
                }
            }
            a
        }
    }
    const WAYS: usize = 4;
    #[inline(always)]
    unsafe fn lanes(m: uint8x16_t) -> u64 {
        unsafe {
            let sum = vandq_u8(m, vld1q_u8(WEIGHTS.as_ptr()));
            let sum = vpaddq_u8(sum, sum);
            let sum = vpaddq_u8(sum, sum);
            vgetq_lane_u16::<0>(vreinterpretq_u16_u8(vpaddq_u8(sum, sum))) as u64
        }
    }
    #[inline(always)]
    unsafe fn gather(p: *const u8, set: u64, at: u8, out: Out, mut n: usize) -> usize {
        unsafe {
            for k in 0..4 {
                // Two halves of eight bytes, each with its own destination.
                let (low, high) = ((set >> (k * 16)) as u8, (set >> (k * 16 + 8)) as u8);
                let place = vcombine_u64(
                    vld1_u64(&PLACES.0[low as usize]),
                    vld1_u64(&PLACES.0[high as usize]),
                );
                let eight = vcombine_u8(vdup_n_u8(0), vdup_n_u8(8));
                let place = vorrq_u8(vreinterpretq_u8_u64(place), eight);
                let middle = n + PLACES.1[low as usize] as usize;
                let p = p.add(k * 16);
                let byte = vqtbl1q_u8(vld1q_u8(p), place);
                let before = vqtbl1q_u8(vld1q_u8(p.sub(1)), place);
                let place = vaddq_u8(place, vdupq_n_u8(at.wrapping_add(k as u8 * 16)));
                for (out, v) in [(out.byte, byte), (out.before, before), (out.place, place)] {
                    vst1_u8(out.add(n), vget_low_u8(v));
                    vst1_u8(out.add(middle), vget_high_u8(v));
                }
                n = middle + PLACES.1[high as usize] as usize;
            }
        }
        n
    }
    #[inline(always)]
    unsafe fn encode(t: &Tables, n: usize, out: Out) {
        unsafe {
            let part = |t: &[u8], k: usize| vld1q_u8_x4(t[k * 64..][..64].as_ptr());
            let look_up = |t: &[u8], i: uint8x16_t| {
                let low = vqtbl4q_u8(part(t, 0), i);
                vqtbx4q_u8(low, part(t, 1), veorq_u8(i, vdupq_n_u8(64)))
            };
            for e in (0..n).step_by(16) {
                let now = look_up(&t.now.0, vld1q_u8(out.byte.add(e)));
                let before = look_up(&t.before.0, vld1q_u8(out.before.add(e)));
                let pair = vorrq_u8(before, vandq_u8(now, vdupq_n_u8(7)));
                let rank = vqtbl4q_u8(part(&t.rank.0, 0), pair);
                let code = vorrq_u8(rank, vandq_u8(now, vdupq_n_u8(0xf0)));
                vst1q_u8(out.code.add(e), code);
            }
        }
    }
}
