//! Plain arrays, for CPUs without any of the instruction sets above, and as a
//! readable statement of what each operation means.
use crate::simd::*;

const N: usize = 16;

/// Aligned, because the engine's columns are.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct A([u8; N]);

#[derive(Clone, Copy)]
pub struct Portable;

#[inline(always)]
fn map(a: A, b: A, f: impl Fn(u8, u8) -> u8) -> A {
    A(std::array::from_fn(|i| f(a.0[i], b.0[i])))
}
#[inline(always)]
fn truth(b: bool) -> u8 {
    if b { 255 } else { 0 }
}
#[inline(always)]
fn split(v: [A; 2]) -> [u16; N] {
    std::array::from_fn(|i| u16::from_le_bytes([v[0].0[i], v[1].0[i]]))
}
#[inline(always)]
fn join(v: [u16; N]) -> [A; 2] {
    [A(v.map(|x| x as u8)), A(v.map(|x| (x >> 8) as u8))]
}

// SAFETY (all blocks): pointers are valid as each method's documentation
// demands. No instruction set is assumed.
impl Simd for Portable {
    const LANES: usize = N;
    // No faster than 1 here, but it lets every machine test that code.
    const WAYS: usize = 4;
    const ROWS: usize = 2;
    type V = A;
    type M = A;
    /// The bonus, 0 for none.
    type Run = A;
    const INDEX_BIAS: u8 = 0x70;

    #[inline(always)]
    fn run_columns(t: &RunTables) -> [&[u8; 16]; 2] {
        t.by_choice()
    }

    #[inline(never)]
    unsafe fn enter<T: Task>(t: T) -> T::Out {
        unsafe { t.run() }
    }
    #[inline(always)]
    unsafe fn splat(b: u8) -> A {
        A([b; N])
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
        A(*t)
    }
    #[inline(always)]
    unsafe fn lut(t: A, i: A) -> A {
        A(i.0.map(|i| t.0[usize::from(i & 15)] & truth(i < 128)))
    }
    #[inline(always)]
    unsafe fn lut_low(t: A, i: A) -> A {
        A(i.0.map(|i| t.0[usize::from(i & 15)]))
    }
    #[inline(always)]
    unsafe fn lut_high(t: A, i: A) -> A {
        A(i.0.map(|i| t.0[usize::from(i >> 3 & 15)]))
    }
    #[inline(always)]
    unsafe fn lowercase(v: A) -> A {
        A(v.0.map(|b| b.to_ascii_lowercase()))
    }
    #[inline(always)]
    unsafe fn add(a: A, b: A) -> A {
        map(a, b, u8::wrapping_add)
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
    unsafe fn and(a: A, b: A) -> A {
        map(a, b, |a, b| a & b)
    }
    #[inline(always)]
    unsafe fn or(a: A, b: A) -> A {
        map(a, b, |a, b| a | b)
    }
    #[inline(always)]
    unsafe fn eq(a: A, b: A) -> A {
        map(a, b, |a, b| truth(a == b))
    }
    #[inline(always)]
    unsafe fn eq_in(m: A, a: A, b: A) -> A {
        unsafe { Self::and(m, Self::eq(a, b)) }
    }
    #[inline(always)]
    unsafe fn either(a: A, b: A) -> A {
        unsafe { Self::or(a, b) }
    }
    #[inline(always)]
    unsafe fn eq_and_gt(a: A, b: A, c: A, d: A) -> A {
        unsafe { Self::and(Self::eq(a, b), Self::gt(c, d)) }
    }
    #[inline(always)]
    unsafe fn gt(a: A, b: A) -> A {
        map(a, b, |a, b| truth(a > b))
    }
    #[inline(always)]
    unsafe fn select(m: A, a: A, b: A) -> A {
        A(std::array::from_fn(|i| (a.0[i] & m.0[i]) | (b.0[i] & !m.0[i])))
    }
    #[inline(always)]
    unsafe fn keep(m: A, a: A) -> A {
        unsafe { Self::and(m, a) }
    }
    #[inline(always)]
    unsafe fn inc_equal(a: A, b: A, c: A, _: A) -> A {
        unsafe { Self::sub(a, Self::eq(b, c)) }
    }
    #[inline(always)]
    unsafe fn bits(m: A) -> u64 {
        m.0.iter().rev().fold(0, |r, &b| r << 1 | u64::from(b & 1))
    }
    #[inline(always)]
    unsafe fn largest(v: A) -> u8 {
        v.0.into_iter().fold(0, u8::max)
    }
    #[inline(always)]
    unsafe fn settle(eq: A, s: A, gap: A) -> (A, A, A) {
        let won = A(std::array::from_fn(|i| eq.0[i] & truth(s.0[i] >= gap.0[i])));
        unsafe {
            let h = Self::select(won, s, gap);
            (h, won, map(h, won, |h, w| h.saturating_sub(1 + (w & 2))))
        }
    }
    #[inline(always)]
    unsafe fn settle_wide(eq: A, s: [A; 2], gap: [A; 2]) -> ([A; 2], A, [A; 2]) {
        let (s, gap) = (split(s), split(gap));
        let won = A(std::array::from_fn(|i| eq.0[i] & truth(s[i] >= gap[i])));
        let h: [u16; N] = std::array::from_fn(|i| if won.0[i] != 0 { s[i] } else { gap[i] });
        let next = std::array::from_fn(|i| h[i].saturating_sub(1 + u16::from(won.0[i] & 2)));
        (join(h), won, join(next))
    }
    #[inline(always)]
    unsafe fn add_wide(h: [A; 2], b: A) -> [A; 2] {
        let h = split(h);
        join(std::array::from_fn(|i| h[i].wrapping_add(u16::from(b.0[i]))))
    }
    #[inline(always)]
    unsafe fn max_wide(a: [A; 2], b: [A; 2]) -> [A; 2] {
        let (a, b) = (split(a), split(b));
        join(std::array::from_fn(|i| a[i].max(b[i])))
    }
    #[inline(always)]
    unsafe fn read_wide(h: [A; 2], out: &mut [u16; MAX_LANES]) {
        out[..N].copy_from_slice(&split(h));
    }
    #[inline(always)]
    unsafe fn run_start(m: A, b: Bonus<A>) -> A {
        unsafe { Self::and(m, b.x) }
    }
    #[inline(always)]
    unsafe fn run_bonus(run: A, b: Bonus<A>) -> A {
        unsafe { Self::max(run, b.own) }
    }
    #[inline(always)]
    unsafe fn run_extend(run: A, won: A, b: Bonus<A>) -> A {
        A(std::array::from_fn(|i| {
            let extended = if run.0[i] == 0 { b.x.0[i] } else { run.0[i].max(b.y.0[i]) };
            won.0[i] & extended
        }))
    }
    #[inline(always)]
    unsafe fn run_load(p: *const u8, _: *const u64) -> A {
        unsafe { Self::load(p) }
    }
    #[inline(always)]
    unsafe fn run_store(p: *mut u8, _: *mut u64, r: A) {
        unsafe { Self::store(p, r) }
    }
    #[inline(always)]
    unsafe fn prefetch(_: *const u8) {}
    #[inline(always)]
    unsafe fn row(text: *const u8, rows: &[u32], i: usize) -> A {
        A(unsafe { text.add(rows[i] as usize).cast::<[u8; N]>().read() })
    }
    #[inline(always)]
    unsafe fn interleave(a: A, b: A) -> (A, A) {
        let pair = |i: usize| if i.is_multiple_of(2) { a.0[i / 2] } else { b.0[i / 2] };
        (A(std::array::from_fn(pair)), A(std::array::from_fn(|i| pair(i + N))))
    }
}
