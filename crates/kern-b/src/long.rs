//! Items or patterns too long for the other modules, one item at a time, and
//! fzf's V1 algorithm, ported from `FuzzyMatchV1` in its `src/algo/algo.go`.
use crate::cell::{self, Cell, Gap};
use crate::plan::Plan;
use crate::simd::Simd;
use fzr_core::kernel::*;

#[derive(Default)]
pub struct Buffers {
    /// For each block of 64 positions, where each character occurs in it.
    sets: Vec<u64>,
    /// The first and last occurrence of each row that can be part of a match.
    rows: Vec<(u32, u32)>,
    /// Cells of two rows, by position.
    cells: [Vec<Cell>; 2],
}

/// Scores one item, of any length but 0. `text` starts with the item.
///
/// # Safety
/// The CPU must support `S`, and `text` must have 64 bytes behind the item.
#[inline(always)]
pub unsafe fn score<S: Simd>(
    plan: &Plan,
    text: &[u8],
    len: usize,
    buf: &mut Buffers,
) -> Option<u16> {
    let m = plan.rows.len();
    if m > len {
        return None;
    }
    let chars = plan.chars.len();
    let blocks = len.div_ceil(64);
    let last_block = !0 >> (blocks * 64 - len);
    // The leftmost match, looking only as far as needed.
    buf.sets.clear();
    buf.rows.clear();
    let mut done = 0;
    for b in 0..blocks {
        // SAFETY: the block starts within the item.
        unsafe { find::<S>(plan, text.as_ptr().add(b * 64), &mut buf.sets) };
        let sets = &mut buf.sets[b * chars..];
        if b + 1 == blocks {
            sets.iter_mut().for_each(|s| *s &= last_block);
        }
        let mut rest = !0;
        while done < m {
            let at = sets[plan.rows[done] as usize] & rest;
            if at == 0 {
                break;
            }
            rest = !(at ^ (at - 1));
            buf.rows.push(((b * 64) as u32 + at.trailing_zeros(), 0));
            done += 1;
        }
        if done == m {
            break;
        }
    }
    if done < m {
        return None;
    }
    if m == 1 || m > V2_MAX_PATTERN || len * m > V2_MAX_CELLS {
        return Some(greedy(plan, text, buf.rows[m - 1].0 as usize + 1));
    }
    let seen = buf.sets.len() / chars;
    for b in seen..blocks {
        // SAFETY: as above.
        unsafe { find::<S>(plan, text.as_ptr().add(b * 64), &mut buf.sets) };
    }
    buf.sets[(blocks - 1) * chars..].iter_mut().for_each(|s| *s &= last_block);
    let set = |i: usize, b: usize| buf.sets[b * chars + plan.rows[i] as usize];

    // The rightmost match.
    let (mut b, mut rest) = (blocks - 1, !0);
    for i in (0..m).rev() {
        let mut at = set(i, b) & rest;
        while at == 0 {
            b -= 1;
            at = set(i, b);
        }
        let j = 63 - at.leading_zeros();
        buf.rows[i].1 = (b * 64) as u32 + j;
        rest = (1 << j) - 1;
    }

    let bonus = |j: u32| {
        let before =
            if j == 0 { plan.initial8 } else { plan.class8[text[j as usize - 1] as usize] };
        let class = plan.pattern.tables.class[text[j as usize] as usize];
        plan.pair[(before + class) as usize & 63] as i32
    };
    for c in &mut buf.cells {
        c.resize(c.len().max(len), 0);
    }
    let [last, next] = &mut buf.cells;
    let (mut last, mut next) = (last, next);
    let (from, to) = buf.rows[0];
    for b in from / 64..=to / 64 {
        let mut row = set(0, b as usize);
        while row != 0 {
            let k = b * 64 + row.trailing_zeros();
            row &= row - 1;
            last[k as usize] = cell::first(k, bonus(k));
        }
    }
    let mut best = 0;
    for i in 1..m {
        let (from, to) = buf.rows[i];
        let mut gap = Gap::NONE;
        // The last row's last occurrence before this block. This starts out
        // as its first one, which comes before the first one here.
        let mut k = buf.rows[i - 1].0;
        for b in k / 64..=to / 64 {
            let above = set(i - 1, b as usize);
            let mut row = set(i, b as usize);
            if b == from / 64 {
                row &= !0 << (from % 64);
            }
            if b == to / 64 {
                row &= !0 >> (63 - to % 64);
            }
            if b < from / 64 {
                row = 0;
            }
            while row != 0 {
                let bit = row & row.wrapping_neg();
                row ^= bit;
                let j = b * 64 + bit.trailing_zeros();
                let before = above & (bit - 1);
                let k = if before != 0 { b * 64 + 63 - before.leading_zeros() } else { k };
                let (score, run) = cell::step(last[k as usize], k, j, bonus(j));
                best = if i == m - 1 { best.max(score) } else { 0 };
                next[j as usize] = gap.close(score, run, j);
            }
            if above != 0 {
                k = b * 64 + 63 - above.leading_zeros();
            }
        }
        std::mem::swap(&mut last, &mut next);
    }
    Some(best as u16)
}

/// Appends the sets of one block.
#[inline(always)]
unsafe fn find<S: Simd>(plan: &Plan, p: *const u8, sets: &mut Vec<u64>) {
    for &c in &plan.chars {
        // SAFETY: the caller promises support for `S` and 64 bytes at `p`.
        sets.push(unsafe { S::find(p, c, plan.folds(c)) });
    }
}

/// fzf's FuzzyMatchV1: the last part of the leftmost match, which ends at
/// `end`, that still is a match; as it is, without looking for a better one.
fn greedy(plan: &Plan, text: &[u8], end: usize) -> u16 {
    let p = &plan.pattern;
    let is = |i: usize, b: u8| {
        b == p.bytes[i] || !p.case_sensitive && b.to_ascii_lowercase() == p.bytes[i]
    };
    let mut start = end;
    for i in (0..p.bytes.len()).rev() {
        start = text[..start].iter().rposition(|&b| is(i, b)).unwrap();
    }
    let mut before = if start == 0 { plan.initial8 } else { plan.class8[text[start - 1] as usize] };
    let (mut score, mut in_gap, mut run, mut top, mut i) = (0i64, false, false, 0, 0);
    for &b in &text[start..end] {
        let class8 = plan.class8[b as usize];
        if is(i, b) {
            let mut bonus = plan.pair[(before + class8 / 8) as usize] as i16;
            if !run {
                top = bonus;
            } else {
                if bonus >= BONUS_BOUNDARY {
                    top = top.max(bonus);
                }
                bonus = bonus.max(top).max(BONUS_CONSECUTIVE);
            }
            score += (SCORE_MATCH + bonus * if i == 0 { FIRST_CHAR_MULTIPLIER } else { 1 }) as i64;
            (in_gap, run, i) = (false, true, i + 1);
        } else {
            score += if in_gap { GAP_EXTENSION } else { GAP_START } as i64;
            (in_gap, run, top) = (true, false, 0);
        }
        before = class8;
    }
    score.clamp(0, u16::MAX as i64) as u16
}
