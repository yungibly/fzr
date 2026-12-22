//! Plain arrays, for CPUs without any of the instruction sets above.
use crate::simd::*;

const N: usize = 16;
type A = [u8; N];

#[derive(Clone, Copy)]
pub struct Portable;

#[inline(always)]
fn map(a: A, b: A, f: impl Fn(u8, u8) -> u8) -> A {
    let mut r = [0; N];
    for i in 0..N {
        r[i] = f(a[i], b[i]);
    }
    r
}
fn truth(b: bool) -> u8 {
    if b { 255 } else { 0 }
}

// SAFETY (all blocks): pointers are valid as each method's documentation
// demands. No instruction set is assumed.
impl Simd for Portable {
    const LANES: usize = N;
    type V = A;
    type M = A;

    #[inline(always)]
    unsafe fn splat(b: u8) -> A {
        [b; N]
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> A {
        unsafe { p.cast::<A>().read() }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: A) {
        unsafe { p.cast::<A>().write(v) }
    }
    #[inline(always)]
    unsafe fn table(t: &[u8; 16]) -> A {
        *t
    }
    #[inline(always)]
    unsafe fn lut(t: A, i: A) -> A {
        i.map(|i| t[usize::from(i & 15)] & truth(i < 128))
    }
    #[inline(always)]
    unsafe fn lut_low(t: A, i: A) -> A {
        i.map(|i| t[usize::from(i & 15)])
    }
    #[inline(always)]
    unsafe fn high_nibble(v: A) -> A {
        v.map(|b| b >> 4)
    }
    #[inline(always)]
    unsafe fn add(a: A, b: A) -> A {
        map(a, b, u8::wrapping_add)
    }
    #[inline(always)]
    unsafe fn adds(a: A, b: A) -> A {
        map(a, b, u8::saturating_add)
    }
    #[inline(always)]
    unsafe fn sub(a: A, b: A) -> A {
        map(a, b, u8::wrapping_sub)
    }
    #[inline(always)]
    unsafe fn subs(a: A, b: A) -> A {
        map(a, b, u8::saturating_sub)
    }
    #[inline(always)]
    unsafe fn max(a: A, b: A) -> A {
        map(a, b, Ord::max)
    }
    #[inline(always)]
    unsafe fn or(a: A, b: A) -> A {
        map(a, b, |a, b| a | b)
    }
    #[inline(always)]
    unsafe fn xor(a: A, b: A) -> A {
        map(a, b, |a, b| a ^ b)
    }
    #[inline(always)]
    unsafe fn no_lanes() -> A {
        [0; N]
    }
    #[inline(always)]
    unsafe fn eq(a: A, b: A) -> A {
        map(a, b, |a, b| truth(a == b))
    }
    #[inline(always)]
    unsafe fn eq_and(m: A, a: A, b: A) -> A {
        unsafe { Self::keep(m, Self::eq(a, b)) }
    }
    #[inline(always)]
    unsafe fn gt_and(m: A, a: A, b: A) -> A {
        unsafe { Self::keep(m, map(a, b, |a, b| truth(a > b))) }
    }
    #[inline(always)]
    unsafe fn ge_and(m: A, a: A, b: A) -> A {
        unsafe { Self::keep(m, map(a, b, |a, b| truth(a >= b))) }
    }
    #[inline(always)]
    unsafe fn mask_or(a: A, b: A) -> A {
        unsafe { Self::or(a, b) }
    }
    #[inline(always)]
    unsafe fn select(m: A, a: A, b: A) -> A {
        let mut r = [0; N];
        for i in 0..N {
            r[i] = (a[i] & m[i]) | (b[i] & !m[i]);
        }
        r
    }
    #[inline(always)]
    unsafe fn keep(m: A, a: A) -> A {
        map(m, a, |a, b| a & b)
    }
    #[inline(always)]
    unsafe fn inc(m: A, a: A) -> A {
        map(a, m, u8::wrapping_sub)
    }
    #[inline(always)]
    unsafe fn bits(m: A) -> u64 {
        m.iter().rev().fold(0, |r, &b| r << 1 | u64::from(b & 1))
    }
    #[inline(always)]
    unsafe fn largest(v: A) -> u8 {
        v.into_iter().fold(0, u8::max)
    }
    #[inline(always)]
    unsafe fn transpose(rows: &[*const u8; MAX_LANES], at: usize, out: &mut [A; BLOCK]) {
        for (i, row) in rows[..N].iter().enumerate() {
            let r = unsafe { row.add(at).cast::<A>().read() };
            for c in 0..BLOCK {
                out[c][i] = r[c];
            }
        }
    }
}
