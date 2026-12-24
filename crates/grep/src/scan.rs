//! Substring search in two flavours: exact, and with ASCII letters matching
//! either case. The second is what smart case needs for almost every query and
//! what general-purpose searchers are slow at.
use fzr_core::PAD;

/// Bytes of the needle compared with vectors; the rest is compared one by one.
const HEAD: usize = 32;

pub struct Needle {
    /// First bytes of the needle. Positions past its end hold 0xff in both
    /// arrays, so that `text | mask == bytes` is true there for any text.
    head: [u8; HEAD],
    head_mask: [u8; HEAD],
    bytes: Box<[u8]>,
    /// 0x20 where either case is accepted, otherwise 0. `bytes` is lower case
    /// there, so `text | mask == byte` holds for exactly the two cases.
    mask: Box<[u8]>,
    /// Offsets of the two bytes least likely to occur in text.
    rare: [usize; 2],
    isa: Isa,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Isa {
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), allow(dead_code))]
    Portable,
}

impl Isa {
    fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        return if is_x86_feature_detected!("avx2") { Isa::Avx2 } else { Isa::Sse2 };
        #[cfg(target_arch = "aarch64")]
        return Isa::Neon;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        Isa::Portable
    }
}

/// The most common bytes of source code and prose, most common first.
const COMMON: &[u8] =
    b" etsrinao\nlcdupfm_hg/.\t:b)(\",y-v=w0xk{}21;*#[]364'>z8!`5<&q9j7\\|+$%?@^\r~";

/// How unlikely `b` is to occur; higher is rarer.
fn rarity(b: u8, either_case: bool) -> usize {
    let rank = |b: u8| COMMON.iter().position(|&c| c == b).unwrap_or(COMMON.len());
    match b {
        b'A'..=b'Z' if !either_case => rank(b.to_ascii_lowercase()).max(40),
        _ => rank(b),
    }
}

impl Needle {
    /// `needle` must not be empty. With `ignore_case`, ASCII letters match
    /// either case; other bytes always match exactly.
    pub fn new(needle: &[u8], ignore_case: bool) -> Needle {
        Self::with_isa(needle, ignore_case, Isa::detect())
    }

    fn with_isa(needle: &[u8], ignore_case: bool, isa: Isa) -> Needle {
        assert!(!needle.is_empty());
        let either = |b: u8| ignore_case && b.is_ascii_alphabetic();
        let mask: Box<[u8]> = needle.iter().map(|&b| if either(b) { 0x20 } else { 0 }).collect();
        let bytes: Box<[u8]> = needle.iter().zip(&mask).map(|(&b, &m)| b | m).collect();
        let (mut head, mut head_mask) = ([0xff; HEAD], [0xff; HEAD]);
        let n = bytes.len().min(HEAD);
        head[..n].copy_from_slice(&bytes[..n]);
        head_mask[..n].copy_from_slice(&mask[..n]);
        let score = |i: usize| rarity(bytes[i], mask[i] != 0);
        let first = (0..bytes.len()).max_by_key(|&i| score(i)).unwrap();
        let second = (0..bytes.len()).filter(|&i| i != first).max_by_key(|&i| score(i));
        Needle { head, head_mask, bytes, mask, rare: [first, second.unwrap_or(first)], isa }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Start of the first match lying entirely in `start..end`. At least
    /// [`PAD`] bytes must follow `end` in `buf`; their value does not matter.
    #[inline]
    pub fn find(&self, buf: &[u8], start: usize, end: usize) -> Option<usize> {
        assert!(end <= buf.len() && buf.len() - end >= PAD);
        let last = end.checked_sub(self.bytes.len())?;
        if start > last {
            return None;
        }
        let hay = buf.as_ptr();
        // SAFETY: `start <= last`, and every byte before
        // `last + needle length + PAD` is inside `buf`, as `search` requires.
        // Each instruction set is baseline or was detected in `Isa::detect`.
        let at = unsafe {
            match self.isa {
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => self.search_avx2(hay, start, last),
                #[cfg(target_arch = "x86_64")]
                Isa::Sse2 => self.search::<std::arch::x86_64::__m128i>(hay, start, last),
                #[cfg(target_arch = "aarch64")]
                Isa::Neon => self.search::<std::arch::aarch64::uint8x16_t>(hay, start, last),
                Isa::Portable => return self.search_portable(&buf[..end], start),
            }
        };
        (at != NONE).then_some(at)
    }

    /// Whether the needle occurs at `at`.
    fn matches(&self, buf: &[u8], at: usize) -> bool {
        let text = &buf[at..at + self.bytes.len()];
        text.iter().zip(&self.mask).zip(&self.bytes).all(|((&t, &m), &b)| t | m == b)
    }

    fn search_portable(&self, text: &[u8], start: usize) -> Option<usize> {
        let i = self.rare[0];
        let (b, m) = (self.bytes[i], self.mask[i]);
        let last = text.len() - self.bytes.len();
        memchr::memchr2_iter(b, b & !m, &text[start + i..last + i + 1])
            .map(|p| p + start)
            .find(|&p| self.matches(text, p))
    }

    /// Like `search::<__m256i>`.
    ///
    /// # Safety
    /// As for `search`; the CPU must also support AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn search_avx2(&self, hay: *const u8, start: usize, last: usize) -> usize {
        // SAFETY: passed on to the caller.
        unsafe { self.search::<std::arch::x86_64::__m256i>(hay, start, last) }
    }

    /// First match starting in `start..=last`, or `NONE`.
    ///
    /// # Safety
    /// `start <= last`, the CPU supports `V`, and `last + bytes.len() + PAD`
    /// bytes are readable from `hay`.
    #[inline(always)]
    unsafe fn search<V: Vector>(&self, hay: *const u8, start: usize, last: usize) -> usize {
        const { assert!(V::BYTES * 2 <= PAD && HEAD <= PAD) };
        let [i, j] = self.rare;
        let len = self.bytes.len();
        // SAFETY: loads start at most `last + bytes.len() - 1` bytes into
        // `hay` and read at most `2 * V::BYTES <= PAD` bytes; `head` is HEAD
        // long, a multiple of `V::BYTES`.
        unsafe {
            if len == 1 {
                let b0 = V::splat(self.bytes[0]);
                let m0 = self.mask[0];
                let mut p = start;
                if m0 == 0 {
                    loop {
                        let lo = V::load(hay.add(p)).eq(b0).bits();
                        let hi = V::load(hay.add(p + V::BYTES)).eq(b0).bits();
                        if lo != 0 {
                            let at = p + lo.trailing_zeros() as usize / V::BITS_PER_LANE;
                            return if at > last { NONE } else { at };
                        }
                        if hi != 0 {
                            let at = p + V::BYTES + hi.trailing_zeros() as usize / V::BITS_PER_LANE;
                            return if at > last { NONE } else { at };
                        }
                        p += V::BYTES * 2;
                        if p > last {
                            return NONE;
                        }
                    }
                } else {
                    let mv = V::splat(m0);
                    loop {
                        let lo = V::load(hay.add(p)).or(mv).eq(b0).bits();
                        let hi = V::load(hay.add(p + V::BYTES)).or(mv).eq(b0).bits();
                        if lo != 0 {
                            let at = p + lo.trailing_zeros() as usize / V::BITS_PER_LANE;
                            return if at > last { NONE } else { at };
                        }
                        if hi != 0 {
                            let at = p + V::BYTES + hi.trailing_zeros() as usize / V::BITS_PER_LANE;
                            return if at > last { NONE } else { at };
                        }
                        p += V::BYTES * 2;
                        if p > last {
                            return NONE;
                        }
                    }
                }
            }
            let (bi, mi) = (V::splat(self.bytes[i]), V::splat(self.mask[i]));
            let (bj, mj) = (V::splat(self.bytes[j]), V::splat(self.mask[j]));
            let need_verify = len > 2;
            let mut p = start;
            loop {
                let a0 = V::load(hay.add(p + i)).or(mi).eq(bi);
                let b0 = V::load(hay.add(p + j)).or(mj).eq(bj);
                let mut found0 = a0.and(b0).bits();
                while found0 != 0 {
                    let at = p + found0.trailing_zeros() as usize / V::BITS_PER_LANE;
                    if at > last {
                        return NONE;
                    }
                    if !need_verify || self.verify::<V>(hay.add(at)) {
                        return at;
                    }
                    found0 &= found0 - 1;
                }
                let p1 = p + V::BYTES;
                if p1 > last {
                    return NONE;
                }
                let a1 = V::load(hay.add(p1 + i)).or(mi).eq(bi);
                let b1 = V::load(hay.add(p1 + j)).or(mj).eq(bj);
                let mut found1 = a1.and(b1).bits();
                while found1 != 0 {
                    let at = p1 + found1.trailing_zeros() as usize / V::BITS_PER_LANE;
                    if at > last {
                        return NONE;
                    }
                    if !need_verify || self.verify::<V>(hay.add(at)) {
                        return at;
                    }
                    found1 &= found1 - 1;
                }
                p += V::BYTES * 2;
                if p > last {
                    return NONE;
                }
            }
        }
    }

    /// # Safety
    /// `at` is readable for the needle's length plus PAD bytes and the CPU
    /// supports `V`.
    #[inline(always)]
    unsafe fn verify<V: Vector>(&self, at: *const u8) -> bool {
        let mut k = 0;
        // SAFETY: as documented above; `k` stays below HEAD <= PAD.
        unsafe {
            while k < self.bytes.len().min(HEAD) {
                let mask = V::load(self.head_mask.as_ptr().add(k));
                let want = V::load(self.head.as_ptr().add(k));
                if V::load(at.add(k)).or(mask).eq(want).bits() != V::ALL {
                    return false;
                }
                k += V::BYTES;
            }
            (HEAD..self.bytes.len()).all(|k| *at.add(k) | self.mask[k] == self.bytes[k])
        }
    }
}

const NONE: usize = usize::MAX;

/// The few vector operations the search needs.
///
/// # Safety
/// Every method requires a CPU that supports the type's instruction set, and
/// `load` requires `BYTES` readable bytes at `p`.
trait Vector: Copy {
    const BYTES: usize;
    /// `bits` sets one bit for each matching lane, this far apart.
    const BITS_PER_LANE: usize;
    /// `bits` of a vector whose lanes all matched.
    const ALL: u64;
    unsafe fn load(p: *const u8) -> Self;
    unsafe fn splat(b: u8) -> Self;
    unsafe fn or(self, o: Self) -> Self;
    unsafe fn and(self, o: Self) -> Self;
    unsafe fn eq(self, o: Self) -> Self;
    unsafe fn bits(self) -> u64;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Vector;
    use std::arch::x86_64::*;

    macro_rules! vector {
        ($t:ty, $bytes:expr, $load:ident, $splat:ident, $or:ident, $and:ident, $eq:ident, $bits:ident) => {
            // SAFETY of the bodies: the trait's callers guarantee the
            // instruction set and, for `load`, the readable bytes.
            impl Vector for $t {
                const BYTES: usize = $bytes;
                const BITS_PER_LANE: usize = 1;
                const ALL: u64 = (1 << $bytes) - 1;
                #[inline(always)]
                unsafe fn load(p: *const u8) -> Self {
                    unsafe { $load(p.cast()) }
                }
                #[inline(always)]
                unsafe fn splat(b: u8) -> Self {
                    unsafe { $splat(b as i8) }
                }
                #[inline(always)]
                unsafe fn or(self, o: Self) -> Self {
                    unsafe { $or(self, o) }
                }
                #[inline(always)]
                unsafe fn and(self, o: Self) -> Self {
                    unsafe { $and(self, o) }
                }
                #[inline(always)]
                unsafe fn eq(self, o: Self) -> Self {
                    unsafe { $eq(self, o) }
                }
                #[inline(always)]
                unsafe fn bits(self) -> u64 {
                    unsafe { $bits(self) as u32 as u64 }
                }
            }
        };
    }
    vector!(
        __m128i,
        16,
        _mm_loadu_si128,
        _mm_set1_epi8,
        _mm_or_si128,
        _mm_and_si128,
        _mm_cmpeq_epi8,
        _mm_movemask_epi8
    );
    vector!(
        __m256i,
        32,
        _mm256_loadu_si256,
        _mm256_set1_epi8,
        _mm256_or_si256,
        _mm256_and_si256,
        _mm256_cmpeq_epi8,
        _mm256_movemask_epi8
    );
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Vector;
    use std::arch::aarch64::*;

    // SAFETY of the bodies: NEON is part of the aarch64 baseline; `load`'s
    // callers guarantee the readable bytes.
    impl Vector for uint8x16_t {
        const BYTES: usize = 16;
        const BITS_PER_LANE: usize = 4;
        const ALL: u64 = 0x8888_8888_8888_8888;
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            unsafe { vld1q_u8(p) }
        }
        #[inline(always)]
        unsafe fn splat(b: u8) -> Self {
            unsafe { vdupq_n_u8(b) }
        }
        #[inline(always)]
        unsafe fn or(self, o: Self) -> Self {
            unsafe { vorrq_u8(self, o) }
        }
        #[inline(always)]
        unsafe fn and(self, o: Self) -> Self {
            unsafe { vandq_u8(self, o) }
        }
        #[inline(always)]
        unsafe fn eq(self, o: Self) -> Self {
            unsafe { vceqq_u8(self, o) }
        }
        #[inline(always)]
        unsafe fn bits(self) -> u64 {
            // Narrowing by four bits turns each 0xff or 0x00 lane into a nibble.
            unsafe {
                let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(self));
                vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles)) & Self::ALL
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn isas() -> Vec<Isa> {
        let mut v = vec![Isa::Portable, Isa::detect()];
        #[cfg(target_arch = "x86_64")]
        v.push(Isa::Sse2);
        v.dedup();
        v
    }

    fn naive(needle: &[u8], fold: bool, text: &[u8], start: usize) -> Option<usize> {
        (start..(text.len() + 1).saturating_sub(needle.len())).find(|&p| {
            let t = &text[p..p + needle.len()];
            if fold { t.eq_ignore_ascii_case(needle) } else { t == needle }
        })
    }

    fn padded(text: &[u8], fill: u8) -> Vec<u8> {
        let mut v = text.to_vec();
        v.resize(text.len() + PAD, fill);
        v
    }

    #[test]
    fn agrees_with_naive_search() {
        // A small alphabet makes near misses and repeats common. '@' and '`'
        // differ only in the case bit, as do '[' and '{'.
        let alphabet = b"aAbB@`[{\n\xc3";
        let mut seed = 7u64;
        let mut rng = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        for isa in isas() {
            for round in 0..6000 {
                let len = rng(100);
                let text: Vec<u8> = (0..len).map(|_| alphabet[rng(alphabet.len())]).collect();
                let max = if round % 5 == 0 { 45 } else { 4 };
                // Half of the needles come from the text, so long ones match too.
                let needle: Vec<u8> = if round % 2 == 0 && len > 0 {
                    let a = rng(len);
                    text[a..(a + 1 + rng(max)).min(len)].to_vec()
                } else {
                    (0..1 + rng(max)).map(|_| alphabet[rng(alphabet.len())]).collect()
                };
                // Padding that looks like the needle must not produce matches.
                let buf = padded(&text, needle[0]);
                for fold in [false, true] {
                    let n = Needle::with_isa(&needle, fold, isa);
                    let mut start = 0;
                    loop {
                        let want = naive(&needle, fold, &text, start);
                        assert_eq!(n.find(&buf, start, len), want, "{isa:?} {needle:?} {text:?}");
                        match want {
                            Some(p) => start = p + 1,
                            None => break,
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn respects_the_end() {
        let buf = padded(b"xxneedle", b'e');
        let n = Needle::new(b"needle", false);
        assert_eq!(n.find(&buf, 0, 8), Some(2));
        assert_eq!(n.find(&buf, 0, 7), None);
        assert_eq!(n.find(&buf, 3, 8), None);
        assert_eq!(n.find(&buf, 8, 8), None);
        assert_eq!(n.find(&buf, 0, 0), None);
    }
}
