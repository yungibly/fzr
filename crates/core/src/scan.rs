//! Finding lines and summarising items: the two passes that touch every byte
//! of the input. Each has versions for what the CPU offers, with equal results.
use crate::chunk::{ItemSpan, PAD};

/// [`signature_index`] is the low nibble plus an amount that depends on the
/// high one, so that SIMD code gets it from three 16-byte tables. It maps
/// A-O, P-Z and 0-9 to consecutive ranges.
const ADD: [u8; 16] = [42, 42, 42, 26, 255, 15, 255, 15, 42, 42, 42, 42, 42, 42, 42, 42];
/// A further amount where both nibbles ask for it: moves `[\]^_{|}~` from
/// behind Z, where the digits are, to the end.
const HIGH: [u8; 16] = [0, 0, 0, 0, 0, 32, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0];
const LOW: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 32, 32, 32, 32];

/// The bit that [`signature_bit`](crate::chunk::signature_bit) sets.
pub(crate) const fn signature_index(b: u8) -> u8 {
    let (h, l) = ((b >> 4) as usize, (b & 15) as usize);
    let i = (l as u8).wrapping_add(ADD[h]).wrapping_add(HIGH[h] & LOW[l]);
    if i > 63 { 63 } else { i }
}

static SIGNATURES: [u64; 256] = {
    let mut t = [0; 256];
    let mut b = 0;
    while b < 256 {
        t[b] = 1 << signature_index(b as u8);
        b += 1;
    }
    t
};

#[inline(always)]
const fn is_ascii_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t'..=b'\r')
}

/// Where [`summarize`] writes; see `Meta` for the meaning. `non_ascii` must
/// be zero on entry.
pub(crate) struct Summary<'a> {
    pub sig: &'a mut [u64],
    pub trim_len: &'a mut [u16],
    pub non_ascii: &'a mut [u64],
}

impl Summary<'_> {
    #[inline(always)]
    fn set(&mut self, i: usize, item: &[u8], sig: u64, non_ascii: bool) {
        self.sig[i] = sig;
        if non_ascii {
            self.non_ascii[i / 64] |= 1u64 << (i % 64);
        }
        self.trim_len[i] = match item {
            _ if non_ascii => trimmed_chars(item),
            [a, .., b] if is_ascii_space(*a) || is_ascii_space(*b) => trimmed_ascii(item),
            [a] if is_ascii_space(*a) => 0,
            _ => item.len().min(65535) as u16,
        };
    }
}

/// Fills in the metadata of `items`, which must lie in `text` with [`PAD`]
/// more bytes behind each.
pub(crate) fn summarize(text: &[u8], items: &[ItemSpan], out: &mut Summary) {
    let n = items.len();
    assert!(out.sig.len() >= n && out.trim_len.len() >= n && out.non_ascii.len() >= n.div_ceil(64));
    let end = items.iter().fold(0, |m, s| m.max(s.off as usize + s.len as usize));
    assert!(n == 0 || end + PAD <= text.len(), "item outside of its text");
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            // SAFETY: the CPU has the features; the bounds are checked above.
            return unsafe { x86::summarize_avx512(text, items, out) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            return unsafe { x86::summarize_avx2(text, items, out) };
        }
    }
    summarize_scalar(text, items, out);
}

fn summarize_scalar(text: &[u8], items: &[ItemSpan], out: &mut Summary) {
    /// Eight bytes at a time, in a tree, as a single chain of ORs is what
    /// limits the plain loop.
    #[inline(always)]
    fn word(w: u64) -> u64 {
        let s = |i: u32| SIGNATURES[(w >> (8 * i)) as u8 as usize];
        ((s(0) | s(1)) | (s(2) | s(3))) | ((s(4) | s(5)) | (s(6) | s(7)))
    }
    for (i, s) in items.iter().enumerate() {
        let t = &text[s.off as usize..][..s.len as usize];
        let (words, _) = t.as_chunks::<8>();
        let (mut sig, mut or) = (0, 0);
        for w in words {
            let w = u64::from_le_bytes(*w);
            (sig, or) = (sig | word(w), or | w);
        }
        if let Some(w) = t.last_chunk::<8>() {
            // Overlaps the words above, which changes nothing.
            let w = u64::from_le_bytes(*w);
            (sig, or) = (sig | word(w), or | w);
        } else {
            for &b in t {
                (sig, or) = (sig | SIGNATURES[b as usize], or | b as u64);
            }
        }
        out.set(i, t, sig, or & 0x8080_8080_8080_8080 != 0);
    }
}

#[cold]
fn trimmed_ascii(t: &[u8]) -> u16 {
    let first = t.iter().position(|&b| !is_ascii_space(b));
    let last = t.iter().rposition(|&b| !is_ascii_space(b));
    first.zip(last).map_or(0, |(a, b)| (b - a + 1).min(65535) as u16)
}

/// Characters between the first and the last that are not white space, both
/// included. Like fzf, takes each byte that is not valid UTF-8 for one.
#[cold]
fn trimmed_chars(t: &[u8]) -> u16 {
    let (mut n, mut first, mut end) = (0, usize::MAX, 0);
    let mut seen = |n: usize| {
        first = first.min(n);
        end = n + 1;
    };
    for part in t.utf8_chunks() {
        for c in part.valid().chars() {
            if !c.is_whitespace() {
                seen(n);
            }
            n += 1;
        }
        for _ in part.invalid() {
            seen(n);
            n += 1;
        }
    }
    end.saturating_sub(first).min(65535) as u16
}

/// Appends the position of every `delim` in `text` to `out`.
pub(crate) fn find_all(text: &[u8], delim: u8, out: &mut Vec<u32>) {
    assert!(text.len() <= u32::MAX as usize);
    let done = find_all_in_blocks(&text[..text.len() / 64 * 64], delim, out);
    out.extend(memchr::memchr_iter(delim, &text[done..]).map(|i| (done + i) as u32));
}

/// Handles whole blocks of 64 bytes if there is a fast way to; returns how
/// many bytes are done.
#[allow(unused_variables)]
fn find_all_in_blocks(text: &[u8], delim: u8, out: &mut Vec<u32>) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            // SAFETY: the CPU has the features.
            unsafe { x86::find_all_avx512(text, delim, out) };
            return text.len();
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            unsafe { x86::find_all_avx2(text, delim, out) };
            return text.len();
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        neon::find_all(text, delim, out);
        return text.len();
    }
    #[allow(unreachable_code)]
    0
}

/// Appends `base` plus the position of each set bit. Lines are rarely shorter
/// than 16 bytes, so four positions are written without a look at the count.
#[inline(always)]
#[allow(dead_code)]
fn push_bits(out: &mut Vec<u32>, base: u32, mut bits: u64) {
    out.reserve(64);
    let n = bits.count_ones() as usize;
    let len = out.len();
    let spare = &mut out.spare_capacity_mut()[..64];
    for s in &mut spare[..4] {
        s.write(base.wrapping_add(bits.trailing_zeros()));
        bits &= bits.wrapping_sub(1);
    }
    if n > 4 {
        for s in &mut spare[4..n] {
            s.write(base + bits.trailing_zeros());
            bits &= bits.wrapping_sub(1);
        }
    }
    // SAFETY: `reserve` made room for 64 more, and the first `n <= 64` of
    // them have just been written.
    unsafe { out.set_len(len + n) };
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// Zeros, then ones: 32 bytes from `32 - n` on cover all but the first `n`.
    static BEYOND: [u8; 64] = {
        let mut m = [0; 64];
        let mut i = 32;
        while i < 64 {
            m[i] = 255;
            i += 1;
        }
        m
    };

    #[inline(always)]
    fn table(t: &[u8; 16]) -> __m128i {
        // SAFETY: 16 bytes are readable, and SSE2 is part of x86-64.
        unsafe { _mm_loadu_si128(t.as_ptr().cast()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn indices_avx2(v: __m256i) -> __m256i {
        let look = |t: &[u8; 16], i| _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table(t)), i);
        let nibble = _mm256_set1_epi8(15);
        let h = _mm256_and_si256(_mm256_srli_epi16::<4>(v), nibble);
        let l = _mm256_and_si256(v, nibble);
        let more = _mm256_and_si256(look(&HIGH, h), look(&LOW, l));
        let i = _mm256_add_epi8(_mm256_add_epi8(l, look(&ADD, h)), more);
        _mm256_min_epu8(i, _mm256_set1_epi8(63))
    }

    #[repr(C, align(32))]
    struct Align32([u8; 32]);

    const fn byte_shuf(k: u8) -> Align32 {
        let mut a = [0x80u8; 32];
        a[0] = k;
        a[8] = k + 8;
        a[16] = k;
        a[24] = k + 8;
        Align32(a)
    }

    static SHUF1: Align32 = byte_shuf(1);
    static SHUF2: Align32 = byte_shuf(2);
    static SHUF3: Align32 = byte_shuf(3);
    static SHUF4: Align32 = byte_shuf(4);
    static SHUF5: Align32 = byte_shuf(5);
    static SHUF6: Align32 = byte_shuf(6);

    /// Ors `1 << i` into the lanes of `acc` for each byte `i < 64` of `idx`.
    /// Extracts bytes 1..=6 with `vpshufb` (Port 5) and byte 7 with `vpsrlq`
    /// (Port 0) so Port 0 (`vpsllvq`) and Port 5 (`vpshufb`) stay balanced with
    /// zero cross-lane shuffles or memory roundtrips.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn add_bits_avx2(acc: __m256i, idx: __m256i) -> __m256i {
        let one = _mm256_set1_epi64x(1);
        let b0 = _mm256_sllv_epi64(one, _mm256_and_si256(idx, _mm256_set1_epi64x(0xff)));
        let lane = |s: &Align32| {
            // SAFETY: `Align32` is 32-byte aligned and holds 32 bytes.
            let mask = unsafe { _mm256_load_si256(s.0.as_ptr().cast()) };
            _mm256_sllv_epi64(one, _mm256_shuffle_epi8(idx, mask))
        };
        let b1 = lane(&SHUF1);
        let b2 = lane(&SHUF2);
        let b3 = lane(&SHUF3);
        let b4 = lane(&SHUF4);
        let b5 = lane(&SHUF5);
        let b6 = lane(&SHUF6);
        let b7 = _mm256_sllv_epi64(one, _mm256_srli_epi64::<56>(idx));
        let lo = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        let hi = _mm256_or_si256(_mm256_or_si256(b4, b5), _mm256_or_si256(b6, b7));
        _mm256_or_si256(acc, _mm256_or_si256(lo, hi))
    }

    /// # Safety
    /// Needs AVX2, and `PAD` readable bytes behind each item in `text`.
    #[target_feature(enable = "avx2")]
    pub unsafe fn summarize_avx2(text: &[u8], items: &[ItemSpan], out: &mut Summary) {
        for (k, s) in items.iter().enumerate() {
            let (off, n) = (s.off as usize, s.len as usize);
            // SAFETY: every load starts at most at the item's end and is 32
            // bytes long, so it stays within the padding.
            let load = |i: usize| unsafe {
                _mm256_loadu_si256(text.as_ptr().add(off + i).cast())
            };
            let (mut acc, mut or) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let mut i = 0;
            while n - i > 32 {
                let v = load(i);
                or = _mm256_or_si256(or, v);
                acc = add_bits_avx2(acc, indices_avx2(v));
                i += 32;
            }
            // SAFETY: `n - i <= 32`, so this reads within the 64 bytes.
            let beyond = unsafe {
                _mm256_loadu_si256(BEYOND.as_ptr().add(32 - (n - i)).cast())
            };
            let v = load(i);
            or = _mm256_or_si256(or, _mm256_andnot_si256(beyond, v));
            // Shifting by 255 yields zero.
            acc = add_bits_avx2(acc, _mm256_or_si256(indices_avx2(v), beyond));
            let x = _mm_or_si128(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let sig = (_mm_cvtsi128_si64(x) | _mm_extract_epi64::<1>(x)) as u64;
            out.set(k, &text[off..off + n], sig, _mm256_movemask_epi8(or) != 0);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    fn indices_avx512(v: __m512i) -> __m512i {
        let look = |t: &[u8; 16], i| _mm512_shuffle_epi8(_mm512_broadcast_i32x4(table(t)), i);
        let nibble = _mm512_set1_epi8(15);
        let h = _mm512_and_si512(_mm512_srli_epi16::<4>(v), nibble);
        let l = _mm512_and_si512(v, nibble);
        let more = _mm512_and_si512(look(&HIGH, h), look(&LOW, l));
        let i = _mm512_add_epi8(_mm512_add_epi8(l, look(&ADD, h)), more);
        _mm512_min_epu8(i, _mm512_set1_epi8(63))
    }

    /// Ors `1 << i` into the lanes of `acc` for each byte `i < 64` of `idx`.
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    fn add_bits_avx512(acc: __m512i, idx: __m512i) -> __m512i {
        let bit = |i| {
            let byte = _mm512_and_si512(i, _mm512_set1_epi64(255));
            _mm512_sllv_epi64(_mm512_set1_epi64(1), byte)
        };
        let or3 = |a, b, c| _mm512_ternarylogic_epi64::<0xFE>(a, b, c);
        let acc = or3(acc, bit(idx), bit(_mm512_srli_epi64::<8>(idx)));
        let acc = or3(acc, bit(_mm512_srli_epi64::<16>(idx)), bit(_mm512_srli_epi64::<24>(idx)));
        let acc = or3(acc, bit(_mm512_srli_epi64::<32>(idx)), bit(_mm512_srli_epi64::<40>(idx)));
        or3(acc, bit(_mm512_srli_epi64::<48>(idx)), bit(_mm512_srli_epi64::<56>(idx)))
    }

    /// # Safety
    /// Needs AVX-512 F and BW, and all items inside `text`.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn summarize_avx512(text: &[u8], items: &[ItemSpan], out: &mut Summary) {
        for (k, s) in items.iter().enumerate() {
            let (off, n) = (s.off as usize, s.len as usize);
            let p = text.as_ptr().wrapping_add(off);
            let (mut acc, mut or) = (_mm512_setzero_si512(), _mm512_setzero_si512());
            let mut i = 0;
            while n - i > 64 {
                // SAFETY: more than 64 bytes of the item are left.
                let v = unsafe { _mm512_loadu_si512(p.add(i).cast()) };
                or = _mm512_or_si512(or, v);
                acc = add_bits_avx512(acc, indices_avx512(v));
                i += 64;
            }
            let mask = u64::MAX.checked_shr(64 - (n - i) as u32).unwrap_or(0);
            // SAFETY: reads only bytes whose mask bit is set, which are the
            // item's last `n - i`.
            let v = unsafe { _mm512_maskz_loadu_epi8(mask, p.add(i).cast()) };
            or = _mm512_or_si512(or, v);
            // Shifting by 255 yields zero.
            let idx = _mm512_mask_blend_epi8(mask, _mm512_set1_epi8(-1), indices_avx512(v));
            acc = add_bits_avx512(acc, idx);
            let sig = _mm512_reduce_or_epi64(acc) as u64;
            out.set(k, &text[off..off + n], sig, _mm512_movepi8_mask(or) != 0);
        }
    }

    #[target_feature(enable = "avx2")]
    pub fn find_all_avx2(text: &[u8], delim: u8, out: &mut Vec<u32>) {
        let d = _mm256_set1_epi8(delim as i8);
        for (i, b) in text.chunks_exact(64).enumerate() {
            let half = |at: usize| {
                // SAFETY: `b` has 64 bytes and `at` is 0 or 32.
                let v = unsafe { _mm256_loadu_si256(b.as_ptr().add(at).cast()) };
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, d)) as u32 as u64
            };
            push_bits(out, i as u32 * 64, half(0) | half(32) << 32);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn find_all_avx512(text: &[u8], delim: u8, out: &mut Vec<u32>) {
        let d = _mm512_set1_epi8(delim as i8);
        for (i, b) in text.chunks_exact(64).enumerate() {
            // SAFETY: `b` has 64 bytes.
            let v = unsafe { _mm512_loadu_si512(b.as_ptr().cast()) };
            push_bits(out, i as u32 * 64, _mm512_cmpeq_epi8_mask(v, d));
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    pub fn find_all(text: &[u8], delim: u8, out: &mut Vec<u32>) {
        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        for (i, b) in text.chunks_exact(64).enumerate() {
            // SAFETY: NEON is part of the aarch64 baseline, and both loads
            // stay within `b` and `BITS`.
            let bits = unsafe {
                let v = vld1q_u8_x4(b.as_ptr());
                let (d, bit) = (vdupq_n_u8(delim), vld1q_u8(BITS.as_ptr()));
                let m = |v| vandq_u8(vceqq_u8(v, d), bit);
                let lo = vpaddq_u8(m(v.0), m(v.1));
                let hi = vpaddq_u8(m(v.2), m(v.3));
                let all = vpaddq_u8(lo, hi);
                vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(all, all)))
            };
            push_bits(out, i as u32 * 64, bits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    type Summarize = unsafe fn(&[u8], &[ItemSpan], &mut Summary);
    fn versions() -> Vec<(&'static str, Summarize)> {
        #[allow(unused_mut)]
        let mut v: Vec<(&str, Summarize)> = vec![("scalar", |a, b, c| summarize_scalar(a, b, c))];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                v.push(("avx2", x86::summarize_avx2));
            }
            if is_x86_feature_detected!("avx512bw") {
                v.push(("avx512", x86::summarize_avx512));
            }
        }
        v
    }

    fn run(f: Summarize, items: &[Vec<u8>]) -> (Vec<u64>, Vec<u16>, Vec<u64>) {
        let (mut text, mut spans) = (Vec::new(), Vec::new());
        for i in items {
            spans.push(ItemSpan { off: text.len() as u32, len: i.len() as u32 });
            text.extend(i);
            // Must not leak into the item before it.
            text.extend(b"\xff~\n");
        }
        text.extend([0xEE; PAD]);
        let n = items.len();
        let (mut s, mut t, mut a) = (vec![0; n], vec![0; n], vec![0; n.div_ceil(64)]);
        let mut out = Summary { sig: &mut s, trim_len: &mut t, non_ascii: &mut a };
        // SAFETY: only versions for this CPU are listed, and there is padding.
        unsafe { f(&text, &spans, &mut out) };
        (s, t, a)
    }

    #[test]
    fn all_versions_agree() {
        let mut r = Rng::new(5);
        for round in 0..60 {
            let items: Vec<Vec<u8>> = (0..200)
                .map(|i| {
                    let n = if i < 140 { i } else { r.below(400) };
                    let any = r.below(3) == 0;
                    (0..n)
                        .map(|_| if any { r.below(256) as u8 } else { 32 + r.below(95) as u8 })
                        .collect()
                })
                .collect();
            let want: Vec<u64> =
                items.iter().map(|i| i.iter().fold(0, |a, &b| a | 1 << signature_index(b))).collect();
            let scalar = run(versions()[0].1, &items);
            assert_eq!(scalar.0, want);
            for (name, f) in versions() {
                assert!(run(f, &items) == scalar, "{name}, round {round}");
            }
        }
    }

    /// Expected values follow from fzf's Chars.TrimLength.
    #[test]
    fn trim_len_is_that_of_fzf() {
        let long = [&b" "[..], &[b'x'; 70_000]].concat();
        let cases: &[(&[u8], u16)] = &[
            (b"", 0),
            (b" ", 0),
            (b"  \t\x0b\x0c\r", 0),
            (b"a", 1),
            (b"ab", 2),
            (b"\x0b a b\x0c", 3),
            (b"a\r", 1),
            (b"\x1ca\x1f", 3),
            ("h\u{e9}llo ".as_bytes(), 5),
            ("\u{a0}\u{85}\u{3000}\u{2003}x\u{2028}".as_bytes(), 1),
            ("\u{3000}\u{a0}".as_bytes(), 0),
            // Zero-width characters are not white space.
            ("\u{200b}x\u{180e}\u{feff}".as_bytes(), 4),
            // Every invalid byte counts, those of cut-off sequences too.
            (b" \xff\xfe ", 2),
            (b"a\xe2\x82 ", 3),
            (b"\xed\xa0\x80", 3),
            (b"\xf0\x9f\x98", 3),
            (b" a\xff\xe3\x80\x80", 2),
            (&long, 65535),
        ];
        let items: Vec<Vec<u8>> = cases.iter().map(|c| c.0.to_vec()).collect();
        let want: Vec<u16> = cases.iter().map(|c| c.1).collect();
        for (name, f) in versions() {
            let (_, trim, non_ascii) = run(f, &items);
            assert_eq!(trim, want, "{name}");
            for (i, t) in items.iter().enumerate() {
                assert_eq!(non_ascii[0] >> i & 1 == 1, !t.is_ascii(), "{name} {t:?}");
            }
        }
    }

    #[test]
    fn find_all_equals_a_plain_search() {
        type Find = fn(&[u8], u8, &mut Vec<u32>);
        #[allow(unused_mut)]
        let mut all: Vec<Find> = vec![find_all];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            all.push(|t, d, out| {
                let whole = t.len() / 64 * 64;
                // SAFETY: AVX2 was detected.
                unsafe { x86::find_all_avx2(&t[..whole], d, out) };
                find_all(&[], d, out);
                out.extend((whole..t.len()).filter(|&i| t[i] == d).map(|i| i as u32));
            });
        }
        let mut r = Rng::new(9);
        for one_in in [1, 2, 5, 30, 200] {
            for len in (0..140).chain([5000]) {
                let t: Vec<u8> =
                    (0..len).map(|_| if r.below(one_in) == 0 { b'\n' } else { b'x' }).collect();
                let want: Vec<u32> = (0..len as u32).filter(|&i| t[i as usize] == b'\n').collect();
                for f in &all {
                    let mut out = vec![7];
                    f(&t, b'\n', &mut out);
                    assert_eq!(out[1..], want);
                }
            }
        }
    }
}
