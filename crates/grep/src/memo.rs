//! Remembers which lines matched recent queries.
use std::sync::Arc;

use crate::lines::Hit;
use crate::query::{Plan, Relation};

const MAX_ENTRIES: usize = 32;
const MAX_BYTES: usize = 64 << 20;

/// Matching lines of one unit. None if the unit was not searched.
type Lines = Option<Box<[Hit]>>;

pub struct Entry {
    plan: Arc<Plan>,
    /// Indexed by unit id.
    units: Vec<Lines>,
    covered: usize,
    bytes: usize,
}

impl Entry {
    /// `found` has the lines of every unit that was searched completely.
    pub fn new(plan: Arc<Plan>, units: usize, found: Vec<(usize, Box<[Hit]>)>) -> Entry {
        let mut v: Vec<Lines> = Vec::new();
        v.resize_with(units, || None);
        let covered = found.len();
        let mut bytes = std::mem::size_of_val(&v[..]);
        for (id, hits) in found {
            bytes += std::mem::size_of_val(&hits[..]);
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
