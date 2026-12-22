//! Patterns of 2 to 8 characters on AVX-512: a whole chunk at a time.
//!
//! First the text is boiled down to its *events*: the bytes that are pattern
//! characters, plus the first byte of every item. For short patterns that is
//! a fraction of the text. Then 64 lanes walk 64 stretches of the event list
//! side by side, each through its own items, so no item waits for another.
use crate::plan::Plan;
use fzr_core::ItemSpan;
use std::arch::x86_64::*;

pub const MAX_ROWS: usize = 8;
/// Items longer than this get no usable score: distances between events are
/// kept in a byte.
pub const MAX_LEN: usize = 255;

const LANES: usize = 64;
/// Marks the first event of an item in `Events::code`.
const START: u8 = 0x80;
/// An event that is no pattern character.
const NONE: u8 = 63;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Table<const N: usize>([u8; N]);
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Block([[u8; 64]; 64]);

impl<const N: usize> Table<N> {
    #[inline(always)]
    unsafe fn at(&self, i: usize) -> __m512i {
        debug_assert!(i * 64 + 64 <= N);
        unsafe { _mm512_load_si512(self.0.as_ptr().add(i * 64).cast()) }
    }
}

/// Lookup tables for one pattern. An event's code is a character number times
/// eight plus the rank of its bonus.
pub struct Tables512 {
    m: usize,
    /// Bit `c` is set in both `low[b & 15]` and `high[b >> 4]` if `b` is
    /// character `c`, and never otherwise.
    low: Table<64>,
    high: Table<64>,
    /// Character number times eight, plus class; `NONE` for other bytes.
    cur: Table<128>,
    /// Class before times eight, of each byte.
    prev: Table<128>,
    /// Rank of the bonus for both classes; 7 if the character is none.
    rank: Table<64>,
    /// A byte of the class assumed before an item.
    initial: u8,
    /// By event code: the rows the character is in, as bits, and the bonus
    /// plus various constants (see `walk`).
    rows: Table<64>,
    first: Table<64>,
    fresh: Table<64>,
    near: Table<64>,
    far: Table<64>,
    renew: Table<64>,
}

impl Tables512 {
    pub fn new(plan: &Plan) -> Option<Tables512> {
        let m = plan.rows.len();
        if !(2..=MAX_ROWS).contains(&m) {
            return None;
        }
        let class = &plan.pattern.tables.class;
        let mut t = Tables512 {
            m,
            low: Table([0; 64]),
            high: Table([0; 64]),
            cur: Table([NONE; 128]),
            prev: Table(std::array::from_fn(|b| class[b] * 8)),
            rank: Table([7; 64]),
            initial: (0..128).find(|&b| class[b as usize] == plan.pattern.tables.initial).unwrap(),
            rows: Table([0; 64]),
            first: Table([0; 64]),
            fresh: Table([0; 64]),
            near: Table([0; 64]),
            far: Table([0; 64]),
            renew: Table([0; 64]),
        };
        let mut set = |b: u8, c: usize| {
            for lane in 0..4 {
                t.low.0[lane * 16 + (b & 15) as usize] |= 1 << c;
                t.high.0[lane * 16 + (b >> 4) as usize] |= 1 << c;
            }
            t.cur.0[b as usize] = c as u8 * 8 + class[b as usize];
        };
        for (c, s) in plan.chars.iter().enumerate() {
            set(s.0[0], c);
            if c < plan.letters {
                set(s.0[0] - 0x20, c);
            }
        }
        const BONUS: [u8; 7] = [0, 7, 8, 9, 10, 0, 0];
        for prev in 0..7 {
            for cur in 0..7 {
                let b = plan.pair[prev * 8 + cur];
                t.rank.0[prev * 8 + cur] = BONUS.iter().position(|&x| x == b).unwrap() as u8;
            }
        }
        for code in 0..NONE as usize {
            let (c, r) = (code / 8, code % 8);
            if r > 4 {
                continue;
            }
            let b = BONUS[r];
            t.rows.0[code] = (0..m).fold(0, |a, i| a | ((plan.rows[i] as usize == c) as u8) << i);
            t.first.0[code] = 15 + 2 * b;
            t.far.0[code] = 15 + b;
            t.near.0[code] = 17 + b;
            t.fresh.0[code] = 17 + b.max(4);
            t.renew.0[code] = 17 + if b == 7 { 0 } else { b };
        }
        Some(t)
    }
}

pub static mut PROF: [u64; 12] = [0; 12];

#[derive(Default)]
pub struct Buffers {
    /// Bit set of the text positions where items start.
    starts: Vec<u64>,
    /// Bit set of the positions inside items that are too long.
    skip: Vec<u64>,
    /// The items that are not empty.
    items: Vec<u32>,
    /// Events: the byte (plus `START`), the byte before, the position.
    byte: Vec<u8>,
    before: Vec<u8>,
    place: Vec<u8>,
    /// Events: the code (plus `START`) and the distance from the last one.
    code: Vec<u8>,
    dist: Vec<u8>,
    /// How many items start before each block of 64 events.
    rank: Vec<u32>,
    log: Vec<[u8; 2]>,
    log_lane: Vec<u8>,
    log_score: Vec<u8>,
}

/// Scores all items of up to `MAX_LEN` bytes into `scores`, 0 for no match.
/// Gives up if other bytes between the items get in the way.
///
/// # Safety
/// Needs the features of [`Isa::Avx512`](crate::Isa::Avx512). The items must
/// lie in `text` in ascending order, with `PAD` bytes after the last, and
/// `scores` must have an entry for each and one more.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt")]
pub unsafe fn run(t: &Tables512, text: &[u8], items: &[ItemSpan], buf: &mut Buffers, scores: &mut [u16]) -> bool {
    unsafe {
        let t0 = _rdtsc();
        if !starts(t, text, items, buf) {
            return false;
        }
        let t1 = _rdtsc();
        let events = extract(t, text, buf);
        let t2 = _rdtsc();
        encode(t, events, buf);
        let t3 = _rdtsc();
        PROF[0] += t1 - t0;
        PROF[1] += t2 - t1;
        PROF[2] += t3 - t2;
        PROF[7] += events as u64;
        PROF[8] += items.len() as u64;
        match t.m {
            2 => walk::<2>(t, events, buf, scores),
            3 => walk::<3>(t, events, buf, scores),
            4 => walk::<4>(t, events, buf, scores),
            5 => walk::<5>(t, events, buf, scores),
            6 => walk::<6>(t, events, buf, scores),
            7 => walk::<7>(t, events, buf, scores),
            _ => walk::<8>(t, events, buf, scores),
        }
        true
    }
}

#[inline]
fn starts(t: &Tables512, text: &[u8], items: &[ItemSpan], buf: &mut Buffers) -> bool {
    let words = text.len() / 64 + 1;
    buf.starts.clear();
    buf.starts.resize(words, 0);
    buf.skip.clear();
    buf.items.clear();
    // Scores of the item before the first go to an extra entry.
    buf.items.resize(items.len() + 2, items.len() as u32);
    let (mut n, mut end, mut odd, mut long) = (1, 0u32, false, false);
    for (i, s) in items.iter().enumerate() {
        buf.starts[s.off as usize / 64] |= ((s.len != 0) as u64) << (s.off % 64);
        buf.items[n] = i as u32;
        n += (s.len != 0) as usize;
        // Bytes between items are fine if they cannot match.
        if s.off != end {
            odd |= text[end as usize..s.off as usize].iter().any(|&b| t.cur.0[b as usize & 127] != NONE);
        }
        long |= s.len as usize > MAX_LEN;
        end = s.off + s.len;
    }
    buf.items.truncate(n);
    if long {
        buf.skip.resize(words, 0);
        for s in items.iter().filter(|s| s.len as usize > MAX_LEN) {
            for p in s.off..s.off + s.len {
                buf.skip[p as usize / 64] |= 1 << (p % 64);
            }
        }
    }
    !odd
}

/// Fills in `byte`, `before` and `place`; returns the number of events.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn extract(t: &Tables512, text: &[u8], buf: &mut Buffers) -> usize {
    unsafe {
        let len = text.len() - fzr_core::PAD;
        for v in [&mut buf.byte, &mut buf.before, &mut buf.place] {
            v.clear();
            v.reserve(len + 128);
        }
        // The first event is never read, but looked at from the second.
        let (byte, before, place) = (buf.byte.as_mut_ptr(), buf.before.as_mut_ptr(), buf.place.as_mut_ptr().add(1));
        let (low, high) = (t.low.at(0), t.high.at(0));
        let initial = _mm512_set1_epi8(t.initial as i8);
        let iota = _mm512_load_si512(IOTA.0.as_ptr().cast());
        let mut n = 0;
        for b in 0..len.div_ceil(64) {
            let p = text.as_ptr().add(b * 64);
            let start = *buf.starts.get_unchecked(b);
            let v = _mm512_loadu_si512(p.cast());
            let nibble = _mm512_and_si512(_mm512_srli_epi16::<4>(v), _mm512_set1_epi8(15));
            let mut hit = _mm512_test_epi8_mask(_mm512_shuffle_epi8(low, v), _mm512_shuffle_epi8(high, nibble));
            if !buf.skip.is_empty() {
                hit &= !buf.skip[b];
            }
            hit |= start;
            let load = !start & if b == 0 { !1 } else { !0 };
            let prev = _mm512_mask_loadu_epi8(initial, load, p.wrapping_sub(1).cast());
            let v = _mm512_or_si512(v, _mm512_maskz_set1_epi8(start, START as i8));
            let pos = _mm512_add_epi8(iota, _mm512_set1_epi8((b * 64) as i8));
            _mm512_storeu_si512(byte.add(n).cast(), _mm512_maskz_compress_epi8(hit, v));
            _mm512_storeu_si512(before.add(n).cast(), _mm512_maskz_compress_epi8(hit, prev));
            _mm512_storeu_si512(place.add(n).cast(), _mm512_maskz_compress_epi8(hit, pos));
            n += hit.count_ones() as usize;
        }
        n
    }
}

static IOTA: Table<64> = Table({
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = i as u8;
        i += 1;
    }
    t
});

/// Fills in `code`, `dist` and `rank`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn encode(t: &Tables512, n: usize, buf: &mut Buffers) {
    unsafe {
        for v in [&mut buf.code, &mut buf.dist] {
            v.clear();
            v.reserve(n + 128);
        }
        buf.rank.clear();
        buf.rank.reserve(n / 64 + 2);
        let (code, dist, rank) = (buf.code.as_mut_ptr(), buf.dist.as_mut_ptr(), buf.rank.as_mut_ptr());
        let mut started = 0;
        let mut e = 0;
        while e < n {
            let byte = _mm512_loadu_si512(buf.byte.as_ptr().add(e).cast());
            let before = _mm512_loadu_si512(buf.before.as_ptr().add(e).cast());
            let place = _mm512_loadu_si512(buf.place.as_ptr().add(e + 1).cast());
            let last = _mm512_loadu_si512(buf.place.as_ptr().add(e).cast());
            let start = _mm512_movepi8_mask(byte);
            let cur = _mm512_permutex2var_epi8(t.cur.at(0), byte, t.cur.at(1));
            let prev = _mm512_permutex2var_epi8(t.prev.at(0), before, t.prev.at(1));
            // prev | cur & 7
            let pair = _mm512_ternarylogic_epi32::<0xF8>(prev, cur, _mm512_set1_epi8(7));
            let rank_of = _mm512_permutexvar_epi8(pair, t.rank.at(0));
            // rank | cur & 0x38
            let c = _mm512_ternarylogic_epi32::<0xF8>(rank_of, cur, _mm512_set1_epi8(0x38));
            // | byte & START
            let c = _mm512_ternarylogic_epi32::<0xF8>(c, byte, _mm512_set1_epi8(START as i8));
            let d = _mm512_mask_mov_epi8(_mm512_sub_epi8(place, last), start, _mm512_set1_epi8(-1));
            _mm512_storeu_si512(code.add(e).cast(), c);
            _mm512_storeu_si512(dist.add(e).cast(), d);
            *rank.add(e / 64) = started;
            started += start.count_ones();
            e += 64;
        }
        *rank.add(e / 64) = started;
        // One more start, for the last item to end at.
        *code.add(n) = START | NONE;
        *dist.add(n) = 255;
        buf.code.set_len(n + 1);
        buf.dist.set_len(n + 1);
        buf.rank.set_len(e / 64 + 1);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn walk<const M: usize>(t: &Tables512, n: usize, buf: &mut Buffers, scores: &mut [u16]) {
    unsafe {
        let t0 = _rdtsc();
        buf.code.resize(n + 128, NONE);
        // Where each lane starts, and which item that is.
        let mut from = [0usize; LANES + 1];
        let mut item = [0u32; LANES];
        for l in 0..LANES {
            let mut e = l * n / LANES;
            loop {
                let v = _mm512_loadu_si512(buf.code.as_ptr().add(e).cast());
                let s = _mm512_movepi8_mask(v);
                if s != 0 {
                    e += s.trailing_zeros() as usize;
                    break;
                }
                e += 64;
            }
            let e = e.min(n);
            from[l] = e;
            let before = _mm512_movepi8_mask(_mm512_loadu_si512(buf.code.as_ptr().add(e & !63).cast()));
            item[l] = buf.rank[e / 64] + _bzhi_u64(before, e as u32 % 64).count_ones();
        }
        from[LANES] = n;
        let columns = (0..LANES).map(|l| from[l + 1] - from[l]).max().unwrap() + 1;
        // Lanes that are done read on, through the events of the next.
        buf.code.resize(n + columns + 128, NONE);
        buf.dist.resize(n + columns + 128, 255);
        buf.log_lane.clear();
        buf.log_score.clear();
        let most = buf.items.len() + 64 * 65 + columns * 64;
        buf.log_lane.reserve(most);
        buf.log_score.reserve(most);
        let (log_lane, log_score) = (buf.log_lane.as_mut_ptr(), buf.log_score.as_mut_ptr());
        let mut logged = 0;

        let t1 = _rdtsc();
        PROF[3] += t1 - t0;
        PROF[9] += columns as u64;
        PROF[10] += 1;
        let mut tt = 0;
        let zero = _mm512_setzero_si512();
        let (mut z, mut run, mut taken) = ([zero; M], [zero; M], [0u64; M]);
        let mut reached = zero;
        let mut best = zero;
        let iota = IOTA.at(0);
        let one = _mm512_set1_epi8(1);
        let mut codes = Block([[0; 64]; 64]);
        let mut dists = Block([[0; 64]; 64]);
        let mut at = 0;
        while at < columns {
            let tx = _rdtsc();
            transpose(buf.code.as_ptr().add(at), &from, &mut codes);
            transpose(buf.dist.as_ptr().add(at), &from, &mut dists);
            tt += _rdtsc() - tx;
            for col in 0..(columns - at).min(64) {
                let code = _mm512_load_si512(codes.0[col].as_ptr().cast());
                let d = _mm512_load_si512(dists.0[col].as_ptr().cast());
                let start = _mm512_movepi8_mask(code);
                _mm512_storeu_si512(log_lane.add(logged).cast(), _mm512_maskz_compress_epi8(start, iota));
                _mm512_storeu_si512(log_score.add(logged).cast(), _mm512_maskz_compress_epi8(start, best));
                logged += start.count_ones() as usize;
                best = _mm512_maskz_mov_epi8(!start, best);
                reached = _mm512_maskz_mov_epi8(!start, reached);

                let adjacent = _mm512_cmpeq_epi8_mask(d, one);
                let rows = _mm512_permutexvar_epi8(code, t.rows.at(0));
                let far = _mm512_permutexvar_epi8(code, t.far.at(0));
                let near = _mm512_permutexvar_epi8(code, t.near.at(0));
                let fresh = _mm512_permutexvar_epi8(code, t.fresh.at(0));
                let renew = _mm512_permutexvar_epi8(code, t.renew.at(0));
                let first = _mm512_permutexvar_epi8(code, t.first.at(0));
                // (reached * 2 | 1) & rows
                let active = _mm512_ternarylogic_epi32::<0xA8>(_mm512_add_epi8(reached, reached), one, rows);
                reached = _mm512_or_si512(reached, active);
                let mut u = _mm512_subs_epu8(z[M - 1], d);
                for i in (0..M).rev() {
                    let r = _mm512_test_epi8_mask(active, _mm512_set1_epi8(1 << i));
                    if i == 0 {
                        z[0] = _mm512_mask_mov_epi8(u, r, first);
                        run[0] = fresh;
                        taken[0] = r;
                        break;
                    }
                    let before = _mm512_subs_epu8(z[i - 1], d);
                    let next_to = taken[i - 1] & adjacent;
                    let add = _mm512_mask_max_epu8(far, next_to, near, run[i - 1]);
                    let new = _mm512_add_epi8(before, add);
                    if i == M - 1 {
                        best = _mm512_mask_max_epu8(best, r, best, new);
                    } else {
                        let gap = _mm512_subs_epu8(u, _mm512_set1_epi8(2));
                        let take = _mm512_mask_cmpge_epu8_mask(r, new, gap);
                        z[i] = _mm512_mask_mov_epi8(u, take, new);
                        run[i] = _mm512_mask_max_epu8(fresh, next_to, renew, run[i - 1]);
                        taken[i] = take;
                    }
                    u = before;
                }
            }
            at += 64;
        }
        let t2 = _rdtsc();
        PROF[4] += tt;
        PROF[5] += t2 - t1 - tt;
        for k in 0..logged {
            let lane = *log_lane.add(k) as usize;
            let score = *log_score.add(k) as u16;
            let i = item.get_unchecked_mut(lane);
            // The first of each lane is for the item before it, whose own lane
            // logs its score later.
            let to = *buf.items.get_unchecked(*i as usize) as usize;
            *scores.get_unchecked_mut(to) = score + (score != 0) as u16;
            *i += 1;
        }
        PROF[6] += _rdtsc() - t2;
    }
}

/// `out[c][l]` = `p[from[l] + c]`
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn transpose(p: *const u8, from: &[usize; LANES + 1], out: &mut Block) {
    unsafe {
        for part in 0..4 {
            let p = p.add(part * 16);
            let load = |l: usize| _mm_loadu_si128(p.add(from[l]).cast());
            let mut a: [__m512i; 16] = std::array::from_fn(|l| {
                let v = _mm512_castsi128_si512(load(l));
                let v = _mm512_inserti32x4::<1>(v, load(l + 16));
                let v = _mm512_inserti32x4::<2>(v, load(l + 32));
                _mm512_inserti32x4::<3>(v, load(l + 48))
            });
            // Interleaving halves four times transposes 16 by 16 bytes.
            for _ in 0..4 {
                a = std::array::from_fn(|k| {
                    if k % 2 == 0 {
                        _mm512_unpacklo_epi8(a[k / 2], a[k / 2 + 8])
                    } else {
                        _mm512_unpackhi_epi8(a[k / 2], a[k / 2 + 8])
                    }
                });
            }
            for (c, v) in a.into_iter().enumerate() {
                _mm512_store_si512(out.0[part * 16 + c].as_mut_ptr().cast(), v);
            }
        }
    }
}
