//! One cell of fzf's matrix: a row's character occurring at a position.
//!
//! Between occurrences a score falls by one per position, so what is kept is
//! the score plus the position, which stays put.
use fzr_core::kernel::*;

/// What a row leaves behind at an occurrence, for the next row to pick up
/// right after it (upper half) or later on (lower half). Each half has the
/// score plus the position in its lower 16 bits, and in the others the bonus
/// that a run ending there passes on, 0 if none does.
pub type Cell = u64;

#[inline(always)]
fn cell(near: i32, run: i32, far: i32) -> Cell {
    far as u64 | (near as u64) << 32 | (run as u64) << 48
}

/// The first row's cell at position `k` with this bonus. That row takes every
/// occurrence, however good an earlier one was.
#[inline(always)]
pub fn first(k: u32, bonus: i32) -> Cell {
    let sum = (SCORE_MATCH + GAP_START - 2 * GAP_EXTENSION) as i32 + 2 * bonus + k as i32;
    cell(sum + 2, bonus.max(BONUS_CONSECUTIVE as i32), sum)
}

/// The score of matching at `j` after the last row's occurrence at `k`, which
/// left `from`; and the bonus the run then passes on.
#[inline(always)]
pub fn step(from: Cell, k: u32, j: u32, bonus: i32) -> (i32, i32) {
    let from = from >> if k + 1 == j { 32 } else { 0 };
    let (sum, run) = ((from & 0xffff) as i32, (from >> 16 & 0xffff) as i32);
    let score = (sum - j as i32).max(0) + SCORE_MATCH as i32 + bonus.max(run);
    let stays = run > 0 && bonus < BONUS_BOUNDARY as i32;
    (score, if stays { run } else { run.max(bonus).max(BONUS_CONSECUTIVE as i32) })
}

/// The gap that is open in a row, as its score plus position.
pub struct Gap(i32);

impl Gap {
    pub const NONE: Gap = Gap(i32::MIN / 2);
    /// The cell at `j` after all, given what `step` returned. A match counts
    /// if it is at most one worse than the gap, and then starts its own.
    #[inline(always)]
    pub fn close(&mut self, score: i32, run: i32, j: u32) -> Cell {
        let sum = score - 1 + j as i32;
        if sum + 2 >= self.0 {
            self.0 = sum;
            cell(sum + 2, run, sum)
        } else {
            cell(self.0, 0, self.0)
        }
    }
}
