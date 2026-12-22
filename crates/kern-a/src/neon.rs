//! NEON, which every aarch64 target has.
use crate::simd::*;
use core::arch::aarch64::*;

#[derive(Clone, Copy)]
pub struct Neon;

type V = uint8x16_t;

#[inline(always)]
unsafe fn halves(v: V) -> [uint16x8_t; 2] {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { [vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v)] }
}
#[inline(always)]
unsafe fn wide(v: [V; 2]) -> [uint16x8_t; 2] {
    // SAFETY: as above.
    unsafe { [vreinterpretq_u16_u8(v[0]), vreinterpretq_u16_u8(v[1])] }
}
#[inline(always)]
unsafe fn bytes(v: [uint16x8_t; 2]) -> [V; 2] {
    // SAFETY: as above.
    unsafe { [vreinterpretq_u8_u16(v[0]), vreinterpretq_u8_u16(v[1])] }
}

// SAFETY (all blocks): NEON is part of the aarch64 baseline, and pointers are
// valid as each method's documentation demands.
impl Simd for Neon {
    const LANES: usize = 16;
    const ROWS: usize = 4;
    type V = V;
    type M = V;
    /// The bonus, 0 for none.
    type Run = V;
    const INDEX_BIAS: u8 = 0;

    #[inline(always)]
    fn run_columns(t: &RunTables) -> [&[u8; 16]; 2] {
        t.by_choice()
    }

    #[inline(never)]
    unsafe fn enter<T: Task>(t: T) -> T::Out {
        unsafe { t.run() }
    }
    #[inline(always)]
    unsafe fn splat(b: u8) -> V {
        unsafe { vdupq_n_u8(b) }
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> V {
        unsafe { vld1q_u8(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: V) {
        unsafe { vst1q_u8(p, v) }
    }
    #[inline(always)]
    unsafe fn table(t: &[u8; 16]) -> V {
        unsafe { vld1q_u8(t.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn lut(t: V, i: V) -> V {
        unsafe { vqtbl1q_u8(t, i) }
    }
    #[inline(always)]
    unsafe fn lut_low(t: V, i: V) -> V {
        unsafe { vqtbl1q_u8(t, vandq_u8(i, vdupq_n_u8(15))) }
    }
    #[inline(always)]
    unsafe fn lut_high(t: V, i: V) -> V {
        unsafe { vqtbl1q_u8(t, vshrq_n_u8(i, 3)) }
    }
    #[inline(always)]
    unsafe fn lowercase(v: V) -> V {
        unsafe {
            let upper = vcltq_u8(vsubq_u8(v, vdupq_n_u8(b'A')), vdupq_n_u8(26));
            vorrq_u8(v, vandq_u8(upper, vdupq_n_u8(32)))
        }
    }
    #[inline(always)]
    unsafe fn add(a: V, b: V) -> V {
        unsafe { vaddq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: V, b: V) -> V {
        unsafe { vsubq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn subs(a: V, b: V) -> V {
        unsafe { vqsubq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn max(a: V, b: V) -> V {
        unsafe { vmaxq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn and(a: V, b: V) -> V {
        unsafe { vandq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn or(a: V, b: V) -> V {
        unsafe { vorrq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn eq(a: V, b: V) -> V {
        unsafe { vceqq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_in(m: V, a: V, b: V) -> V {
        unsafe { Self::and(m, Self::eq(a, b)) }
    }
    #[inline(always)]
    unsafe fn either(a: V, b: V) -> V {
        unsafe { Self::or(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_and_gt(a: V, b: V, c: V, d: V) -> V {
        unsafe { vandq_u8(vceqq_u8(a, b), vcgtq_u8(c, d)) }
    }
    #[inline(always)]
    unsafe fn gt(a: V, b: V) -> V {
        unsafe { vcgtq_u8(a, b) }
    }
    #[inline(always)]
    unsafe fn select(m: V, a: V, b: V) -> V {
        unsafe { vbslq_u8(m, a, b) }
    }
    #[inline(always)]
    unsafe fn keep(m: V, a: V) -> V {
        unsafe { vandq_u8(m, a) }
    }
    #[inline(always)]
    unsafe fn inc(m: V, a: V, _: V) -> V {
        unsafe { vsubq_u8(a, m) }
    }
    #[inline(always)]
    unsafe fn bits(m: V) -> u64 {
        const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let w = vandq_u8(m, vld1q_u8(WEIGHTS.as_ptr()));
            let w = vpaddq_u8(w, w);
            let w = vpaddq_u8(w, w);
            let w = vpaddq_u8(w, w);
            u64::from(vgetq_lane_u16::<0>(vreinterpretq_u16_u8(w)))
        }
    }
    #[inline(always)]
    unsafe fn largest(v: V) -> u8 {
        unsafe { vmaxvq_u8(v) }
    }
    #[inline(always)]
    unsafe fn settle(eq: V, s: V, gap: V) -> (V, V, V) {
        unsafe {
            let won = vandq_u8(eq, vcgeq_u8(s, gap));
            let h = vbslq_u8(won, s, gap);
            (h, won, vqsubq_u8(h, vbslq_u8(won, vdupq_n_u8(3), vdupq_n_u8(1))))
        }
    }
    #[inline(always)]
    unsafe fn settle_wide(eq: V, s: [V; 2], gap: [V; 2]) -> ([V; 2], V, [V; 2]) {
        unsafe {
            let (s, gap) = (wide(s), wide(gap));
            let ge = vcombine_u8(
                vmovn_u16(vcgeq_u16(s[0], gap[0])),
                vmovn_u16(vcgeq_u16(s[1], gap[1])),
            );
            let won = vandq_u8(eq, ge);
            let pick = wide([vzip1q_u8(won, won), vzip2q_u8(won, won)]);
            let one = |pick, s, gap| {
                let h = vbslq_u16(pick, s, gap);
                (h, vqsubq_u16(h, vbslq_u16(pick, vdupq_n_u16(3), vdupq_n_u16(1))))
            };
            let a = one(pick[0], s[0], gap[0]);
            let b = one(pick[1], s[1], gap[1]);
            (bytes([a.0, b.0]), won, bytes([a.1, b.1]))
        }
    }
    #[inline(always)]
    unsafe fn add_wide(h: [V; 2], b: V) -> [V; 2] {
        unsafe {
            let (h, b) = (wide(h), halves(b));
            bytes([vaddq_u16(h[0], b[0]), vaddq_u16(h[1], b[1])])
        }
    }
    #[inline(always)]
    unsafe fn max_wide(a: [V; 2], b: [V; 2]) -> [V; 2] {
        unsafe {
            let (a, b) = (wide(a), wide(b));
            bytes([vmaxq_u16(a[0], b[0]), vmaxq_u16(a[1], b[1])])
        }
    }
    #[inline(always)]
    unsafe fn read_wide(h: [V; 2], out: &mut [u16; MAX_LANES]) {
        unsafe {
            let h = wide(h);
            vst1q_u16(out.as_mut_ptr(), h[0]);
            vst1q_u16(out.as_mut_ptr().add(8), h[1]);
        }
    }
    #[inline(always)]
    unsafe fn run_start(m: V, b: Bonus<V>) -> V {
        unsafe { vandq_u8(m, b.x) }
    }
    #[inline(always)]
    unsafe fn run_bonus(run: V, b: Bonus<V>) -> V {
        unsafe { vmaxq_u8(run, b.own) }
    }
    // A run is 20 to 26 and so is `b.x`: subtracting an existing run from
    // `b.x` leaves next to nothing, which `max` then ignores.
    #[inline(always)]
    unsafe fn run_extend(run: V, won: V, b: Bonus<V>) -> V {
        unsafe { vandq_u8(won, vmaxq_u8(vmaxq_u8(run, b.y), vqsubq_u8(b.x, run))) }
    }
    #[inline(always)]
    unsafe fn run_load(p: *const u8, _: *const u64) -> V {
        unsafe { vld1q_u8(p) }
    }
    #[inline(always)]
    unsafe fn run_store(p: *mut u8, _: *mut u64, r: V) {
        unsafe { vst1q_u8(p, r) }
    }
    #[inline(always)]
    unsafe fn prefetch(p: *const u8) {
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly));
        }
    }
    #[inline(always)]
    unsafe fn nonzero(v: &[u16; 64]) -> u64 {
        let mut r = 0;
        for (i, v) in v.chunks_exact(16).enumerate() {
            unsafe {
                let (a, b) = (vld1q_u16(v.as_ptr()), vld1q_u16(v.as_ptr().add(8)));
                let m = vcombine_u8(vmovn_u16(vtstq_u16(a, a)), vmovn_u16(vtstq_u16(b, b)));
                r |= Self::bits(m) << (16 * i);
            }
        }
        r
    }
    #[inline(always)]
    unsafe fn transpose(text: *const u8, rows: &[u32; MAX_LANES], out: &mut [V; BLOCK]) {
        unsafe {
            let mut a = [vdupq_n_u8(0); 16];
            for i in 0..16 {
                a[i] = vld1q_u8(text.add(rows[i] as usize));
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
