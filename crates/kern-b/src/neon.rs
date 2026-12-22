use crate::lanes::{Aligned, Buffers, Lanes, Tables, events_by_bit};
use crate::plan::{Plan, Splat};
use crate::simd::{Levels, Simd, Words};
use std::arch::aarch64::*;

#[derive(Clone, Copy)]
pub struct Neon;

type Block = [uint8x16_t; 4];

#[inline(always)]
unsafe fn block(p: *const u8) -> Block {
    unsafe { [vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)), vld1q_u8(p.add(48))] }
}

/// Bit `i` for byte `i`, of which all bits must be set, or none.
#[inline(always)]
unsafe fn bits(v: Block) -> u64 {
    static WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    unsafe {
        let w = vld1q_u8(WEIGHTS.as_ptr());
        let [a, b, c, d] = v.map(|v| vandq_u8(v, w));
        let sum = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sum, sum)))
    }
}

/// Which bytes have a bit in common with what the tables say for both nibbles.
#[inline(always)]
unsafe fn members(t: Block, low: &[u8; 64], high: &[u8; 64], mask: u8) -> u64 {
    unsafe {
        let (low, high) = (vld1q_u8(low.as_ptr()), vandq_u8(vld1q_u8(high.as_ptr()), vdupq_n_u8(mask)));
        bits(t.map(|t| {
            // Bytes from 128 on find nothing in `high`.
            let l = vqtbl1q_u8(low, vandq_u8(t, vdupq_n_u8(15)));
            vtstq_u8(l, vqtbl1q_u8(high, vshrq_n_u8::<4>(t)))
        }))
    }
}

impl Simd for Neon {
    #[inline(always)]
    unsafe fn find(p: *const u8, chars: &[Splat], letters: usize, out: *mut u64, stride: usize) {
        // SAFETY: the caller promises 64 readable bytes at `p` and room at `out`.
        unsafe {
            let t = block(p);
            let folded = t.map(|t| vorrq_u8(t, vdupq_n_u8(0x20)));
            for (c, char) in chars.iter().enumerate() {
                let t = if c < letters { folded } else { t };
                let char = vld1q_u8(char.0.as_ptr());
                *out.add(c * stride) = bits(t.map(|t| vceqq_u8(t, char)));
            }
        }
    }
    #[inline(always)]
    unsafe fn levels(p: *const u8, plan: &Plan, first: bool) -> Levels {
        // SAFETY: the caller promises readable bytes.
        unsafe {
            let t = block(p);
            let white = members(t, &plan.kind_low.0, &plan.kind_high.0, Plan::WHITE);
            let delim = members(t, &plan.kind_low.0, &plan.kind_high.0, !Plan::WHITE);
            Levels::new(plan, Self::words(p), white, delim, if first { None } else { Some(*p.sub(1)) })
        }
    }
    #[inline(always)]
    unsafe fn words(p: *const u8) -> Words {
        // SAFETY: the caller promises 64 readable bytes.
        unsafe {
            let t = block(p);
            let within = |t, from, n| vcltq_u8(vsubq_u8(t, vdupq_n_u8(from)), vdupq_n_u8(n));
            let digit = t.map(|t| within(t, b'0', 10));
            let mut alnum = t.map(|t| within(vorrq_u8(t, vdupq_n_u8(0x20)), b'a', 26));
            for (a, d) in alnum.iter_mut().zip(digit) {
                *a = vorrq_u8(*a, d);
            }
            Words { alnum: bits(alnum), lower: bits(t.map(|t| within(t, b'a', 26))), digit: bits(digit) }
        }
    }
    #[inline(always)]
    fn prefetch(p: *const u8) {
        // SAFETY: a prefetch cannot fault and changes nothing.
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{}]", in(reg) p, options(nostack, preserves_flags, readonly));
        }
    }
}

// SAFETY (all of them): every aarch64 CPU this is built for has NEON, and the
// caller promises valid pointers where there are any.
impl Lanes for Neon {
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
    unsafe fn transpose(p: *const u8, from: &[usize; 64], out: &mut Aligned<4096>) {
        // SAFETY: as above.
        unsafe {
            let mut a: [uint8x16_t; 16] = std::array::from_fn(|l| vld1q_u8(p.add(from[l])));
            // Interleaving the halves four times transposes 16 by 16.
            for _ in 0..4 {
                a = std::array::from_fn(|k| match k % 2 {
                    0 => vzip1q_u8(a[k / 2], a[k / 2 + 8]),
                    _ => vzip2q_u8(a[k / 2], a[k / 2 + 8]),
                });
            }
            for (c, v) in a.into_iter().enumerate() {
                vst1q_u8(out.0.as_mut_ptr().add(c * 16), v);
            }
        }
    }
    #[inline(always)]
    unsafe fn events(t: &Tables, text: &[u8], buf: &mut Buffers) -> usize {
        // SAFETY: as above.
        unsafe { events_by_bit::<Self>(t, text, buf, |p| members(block(p), &t.low.0, &t.high.0, !0)) }
    }
}
