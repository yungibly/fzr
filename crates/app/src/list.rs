//! The part of the list that is on the screen: which items fit around the
//! cursor. Ported from fzf's terminal.go (`constrain`, `getScrollbar`).

/// The list as far as scrolling is concerned.
pub struct List<'a> {
    pub count: usize,
    /// Rows on the screen.
    pub rows: usize,
    /// Rows of the item at a position including the gap below it, counting up
    /// to a limit; the flag tells that there are more.
    pub height: &'a dyn Fn(usize, usize) -> (usize, bool),
    /// Items can take more than one row.
    pub tall: bool,
    pub gap: usize,
    pub scroll_off: usize,
}

impl List<'_> {
    /// How many items fit from `offset` on, or before it if there is room.
    fn fitting(&self, offset: usize) -> usize {
        let (mut found, mut sum) = (0, 0);
        let mut add = |i: usize| {
            let (rows, overflow) = (self.height)(i, self.rows - sum);
            sum += rows;
            let full = sum >= self.rows;
            if !full || found == 0 || !overflow {
                found += 1;
            }
            !full
        };
        if (offset..self.count).all(&mut add) {
            (0..offset).rev().all(&mut add);
        }
        found
    }

    /// Moves `cursor` and `offset` as little as necessary for the cursor to be
    /// visible, at a distance from the edges.
    pub fn constrain(&self, cursor: &mut usize, offset: &mut usize) {
        let count = self.count;
        *offset = (*offset).min(count);
        for _ in 0..self.rows {
            let fit = if self.tall && count > 0 { self.fitting(*offset) } else { self.rows };
            *cursor = (*cursor).min(count.saturating_sub(1));
            let min = (*cursor + 1).saturating_sub(fit);
            let max = count.saturating_sub(fit).min(*cursor);
            let before = *offset;
            *offset = (*offset).max(min).min(max.max(min));
            if self.scroll_off > 0 {
                self.keep_distance(*cursor, offset, min, max);
            }
            if *offset == before {
                break;
            }
        }
    }

    fn keep_distance(&self, cursor: usize, offset: &mut usize, min: usize, max: usize) {
        let distance = self.scroll_off.min(self.rows / 2) as i64;
        let rows = self.rows as i64;
        let own = if self.tall && cursor < self.count { (self.height)(cursor, self.rows).0 } else { 1 + self.gap } as i64;
        // Up first and then down, so that the two cannot alternate for ever.
        for up in [true, false] {
            loop {
                let mut above = cursor as i64 - *offset as i64;
                if self.tall {
                    above = 0;
                    for i in *offset..cursor.min(self.count) {
                        let left = (rows - above - own).max(0) as usize;
                        above += (self.height)(i, left).0 as i64;
                        if above > rows {
                            break;
                        }
                    }
                }
                let below = rows - (above + own);
                if above < distance && below < distance {
                    break;
                }
                let new = if up && above < distance {
                    offset.saturating_sub(1).max(min)
                } else if !up && below < distance {
                    (*offset + 1).min(max)
                } else {
                    break;
                };
                if new == *offset {
                    break;
                }
                *offset = new;
            }
        }
    }
}

/// Length and start of a scrollbar, both 0 if everything fits.
pub fn scrollbar(per_item: usize, total: usize, height: usize, offset: usize) -> (usize, usize) {
    if total == 0 || total * per_item <= height {
        return (0, 0);
    }
    let length = (height * height / (total * per_item)).max(1);
    if total == height {
        return (length, 0);
    }
    let room = (height * per_item).saturating_sub(length) as i64;
    let start = room * offset as i64 / (total as i64 * per_item as i64 - height as i64);
    (length, (start.max(0) as usize).min(height - length.min(height)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settle(heights: &[usize], rows: usize, scroll_off: usize, cursor: usize, offset: usize) -> (usize, usize) {
        let height = |i: usize, most: usize| (heights[i].min(most.max(1)), heights[i] > most);
        let list = List {
            count: heights.len(),
            rows,
            height: &height,
            tall: heights.iter().any(|h| *h != 1),
            gap: 0,
            scroll_off,
        };
        let (mut c, mut o) = (cursor, offset);
        list.constrain(&mut c, &mut o);
        (c, o)
    }

    #[test]
    fn single_rows() {
        let one = [1; 100];
        assert_eq!(settle(&one, 10, 0, 0, 0), (0, 0));
        assert_eq!(settle(&one, 10, 0, 10, 0), (10, 1));
        assert_eq!(settle(&one, 10, 0, 500, 0), (99, 90));
        assert_eq!(settle(&one, 10, 3, 7, 0), (7, 1));
        assert_eq!(settle(&one, 10, 3, 98, 0), (98, 90));
        assert_eq!(settle(&one, 10, 3, 12, 11), (12, 9));
        // More distance than there is room keeps the cursor in the middle.
        assert_eq!(settle(&one, 10, 50, 50, 0), (50, 46));
        assert_eq!(settle(&[], 10, 3, 5, 5), (0, 0));
        assert_eq!(settle(&one, 0, 3, 5, 0), (5, 0), "no room at all");
    }

    #[test]
    fn tall_items() {
        assert_eq!(settle(&[3; 10], 6, 0, 2, 0), (2, 1));
        assert_eq!(settle(&[2, 2, 9, 1], 6, 0, 3, 0), (3, 3));
        assert_eq!(settle(&[9, 9], 4, 0, 1, 0), (1, 1));
        assert_eq!(settle(&[1, 1, 1, 4], 5, 0, 3, 3), (3, 2), "room above is used");
    }

    #[test]
    fn scrollbars() {
        assert_eq!(scrollbar(1, 10, 10, 0), (0, 0));
        assert_eq!(scrollbar(1, 100, 10, 0), (1, 0));
        assert_eq!(scrollbar(1, 100, 10, 90), (1, 9));
        assert_eq!(scrollbar(1, 20, 10, 5), (5, 2));
    }
}
