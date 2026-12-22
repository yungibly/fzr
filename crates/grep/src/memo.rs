//! Remembers which lines matched recent queries.
use std::sync::Arc;

use crate::lines::Hit;
use crate::query::{Plan, Relation};

const MAX_ENTRIES: usize = 32;
const MAX_BYTES: usize = 64 << 20;

/// Matching lines of one unit. None if the unit was not searched.
type Lines = Option<Box<[Hit]>>;

/// Matching lines of the units that a search has gone through completely, as
/// far as there is room. With a limit per file, a search shows few matches but
/// may come upon billions.
#[derive(Default)]
pub struct Found {
    units: Vec<(usize, Box<[Hit]>)>,
    bytes: usize,
}

impl Found {
    pub fn add(&mut self, unit: usize, hits: Vec<Hit>) {
        let bytes = self.bytes + std::mem::size_of_val(&hits[..]);
        if bytes <= MAX_BYTES {
            self.bytes = bytes;
            self.units.push((unit, hits.into()));
        }
    }
}

pub struct Entry {
    plan: Arc<Plan>,
    /// Indexed by unit id.
    units: Vec<Lines>,
    covered: usize,
    bytes: usize,
}

impl Entry {
    pub fn new(plan: Arc<Plan>, units: usize, found: Found) -> Entry {
        let mut v: Vec<Lines> = Vec::new();
        v.resize_with(units, || None);
        let covered = found.units.len();
        let bytes = found.bytes + std::mem::size_of_val(&v[..]);
        for (id, hits) in found.units {
            v[id] = Some(hits);
        }
        Entry { plan, units: v, covered, bytes }
    }
}

/// Entries a new plan can start from, most useful first.
pub struct Bases(Vec<(Relation, Arc<Entry>)>);

impl Bases {
    /// Lines of the unit outside of which the new plan matches nothing.
    pub fn lines(&self, unit: usize) -> Option<(Relation, &[Hit])> {
        self.0.iter().find_map(|(rel, e)| Some((*rel, &**e.units.get(unit)?.as_ref()?)))
    }
}

/// Recent queries, the latest last.
#[derive(Default)]
pub struct Memo(Vec<Arc<Entry>>);

impl Memo {
    pub fn bases(&self, plan: &Plan) -> Bases {
        let mut v: Vec<_> = self
            .0
            .iter()
            .map(|e| (plan.relation(&e.plan), e.clone()))
            .filter(|(rel, _)| *rel != Relation::Unrelated)
            .collect();
        // Longer literals match fewer lines.
        v.sort_by_key(|(rel, e)| {
            (*rel, std::cmp::Reverse(e.plan.literal.as_ref().map(|l| l.len())))
        });
        v.truncate(4);
        Bases(v)
    }

    pub fn add(&mut self, entry: Entry) {
        if let Some(i) = self.0.iter().position(|e| entry.plan.relation(&e.plan) == Relation::Same)
        {
            let old = self.0.remove(i);
            if old.covered > entry.covered {
                return self.0.push(old);
            }
        }
        self.0.push(Arc::new(entry));
        while self.0.len() > MAX_ENTRIES
            || self.0.len() > 1 && self.0.iter().map(|e| e.bytes).sum::<usize>() > MAX_BYTES
        {
            self.0.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_for_known_lines_is_limited() {
        let hits = |n| vec![Hit { start: 0, number: 1 }; n];
        let mut found = Found::default();
        (0..100).for_each(|unit| found.add(unit, hits(1 << 20)));
        found.add(100, hits(0));
        let kept: usize = found.units.iter().map(|u| std::mem::size_of_val(&u.1[..])).sum();
        assert_eq!((kept, found.bytes), (MAX_BYTES, MAX_BYTES));
        assert_eq!(found.units.last().unwrap().0, 100);
    }
}
