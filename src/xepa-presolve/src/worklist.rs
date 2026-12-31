//! Ordered worklists for sparse reductions. Level k+1 marks the nonempty
//! words of level k. A transition touches at most six words for u32 indices.
//! Separate cursors let a pass mutate membership while traversing in model
//! order. Newly eligible predecessors wait for the next pass.
use super::{PresolveError, PresolveProblem};

#[derive(Clone, Debug)]
pub(super) struct IndexSet(Vec<Vec<u64>>);

impl IndexSet {
    pub fn new(mut len: usize) -> Self {
        let mut levels = Vec::new();
        while len > 0 {
            len = len.div_ceil(64);
            levels.push(vec![0; len]);
            if len == 1 {
                break;
            }
        }
        Self(levels)
    }

    #[inline]
    pub fn set(&mut self, mut i: usize, present: bool) {
        for level in &mut self.0 {
            let mask = 1u64 << (i % 64);
            i /= 64;
            let word = &mut level[i];
            let was_empty = *word == 0;
            if present {
                *word |= mask;
            } else {
                *word &= !mask;
            }
            if was_empty == (*word == 0) {
                break;
            }
        }
    }

    #[inline]
    pub(super) fn next(&self, mut start: usize) -> Option<usize> {
        for (height, level) in self.0.iter().enumerate() {
            let word = start / 64;
            let suffix = *level.get(word)? & (u64::MAX << (start % 64));
            if suffix != 0 {
                let mut i = word * 64 + suffix.trailing_zeros() as usize;
                for lower in self.0[..height].iter().rev() {
                    i = i * 64 + lower[i].trailing_zeros() as usize;
                }
                return Some(i);
            }
            start = word + 1;
        }
        None
    }
}

#[derive(Clone, Debug)]
pub(super) struct Degrees<const N: usize> {
    pub counts: Vec<usize>,
    by_degree: [IndexSet; N],
}

impl<const N: usize> Degrees<N> {
    pub fn new(counts: Vec<usize>) -> Self {
        let mut by_degree = std::array::from_fn(|_| IndexSet::new(counts.len()));
        for (i, &n) in counts.iter().enumerate() {
            if let Some(set) = by_degree.get_mut(n) {
                set.set(i, true);
            }
        }
        Self { counts, by_degree }
    }

    #[inline]
    pub fn update(&mut self, i: usize, degree: Option<usize>) {
        let old = std::mem::replace(&mut self.counts[i], degree.unwrap_or(0));
        if let Some(set) = self.by_degree.get_mut(old) {
            set.set(i, false);
        }
        // A deleted row/column reports degree zero but is never eligible.
        if let Some(set) = degree.and_then(|n| self.by_degree.get_mut(n)) {
            set.set(i, true);
        }
    }

    #[inline]
    pub fn change(&mut self, i: usize, insert: bool) {
        let n = self.counts[i];
        self.update(i, Some(if insert { n + 1 } else { n - 1 }));
    }
}

#[derive(Default)]
pub(super) struct Cursor {
    from: usize,
    visits: usize,
}

impl Cursor {
    #[inline]
    fn advance(
        &mut self,
        p: &PresolveProblem,
        set: Option<&IndexSet>,
    ) -> Result<Option<usize>, PresolveError> {
        p.check_time(self.visits)?;
        let next = match set {
            Some(set) => set.next(self.from),
            // Direct callers can edit public bounds without notifying the driver.
            None => (self.from < p.ncols).then_some(self.from),
        };
        if let Some(i) = next {
            self.from = i + 1;
            self.visits += 1;
        }
        Ok(next)
    }

    pub fn row(&mut self, p: &PresolveProblem, n: usize) -> Result<Option<usize>, PresolveError> {
        self.advance(p, Some(&p.row_degree.by_degree[n]))
    }

    pub fn singleton(&mut self, p: &PresolveProblem) -> Result<Option<usize>, PresolveError> {
        self.advance(p, Some(&p.col_degree.by_degree[1]))
    }

    pub fn changed(&mut self, p: &mut PresolveProblem) -> Result<Option<usize>, PresolveError> {
        let next = self.advance(p, p.changed_bounds.as_ref())?;
        if let (Some(j), Some(set)) = (next, &mut p.changed_bounds) {
            set.set(j, false);
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn successors_across_sparse_levels() {
        for n in [0, 1, 63, 64, 65, 4096, 4097, 262145] {
            let mut s = IndexSet::new(n);
            let mut reference = BTreeSet::new();
            assert_eq!(s.next(0), None);
            if n == 0 {
                continue;
            }
            let mut rng = 12345678u32;
            for k in 0..5000 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let i = rng as usize % n;
                s.set(i, k % 3 != 0);
                if k % 3 != 0 {
                    reference.insert(i);
                } else {
                    reference.remove(&i);
                }
                for from in [0, i, i + 1, n - 1, n] {
                    assert_eq!(s.next(from), reference.range(from..).next().copied());
                }
            }
            for i in reference {
                assert_eq!(s.next(0), Some(i));
                s.set(i, false);
            }
            assert_eq!(s.next(0), None);
        }
    }

    #[test]
    fn degree_changes_are_visible_to_active_passes() {
        use crate::tests::make_lp;
        let n = 4098;
        let model = make_lp(
            n,
            n,
            &[
                (2, 5, 1.),
                (65, 5, 1.),
                (65, 6, 1.),
                (4097, 5, 1.),
                (4097, 6, 1.),
            ],
            vec![0.; n],
            vec![0.; n],
            vec![1.; n],
            vec![0.; n],
            vec![1.; n],
        );
        let mut p = PresolveProblem::from_lp(&model);
        let mut rows = Cursor::default();
        assert_eq!(rows.row(&p, 1).unwrap(), Some(2));
        p.delete_col(6);
        let k = p.add_entry(65, 8, 3.);
        assert_eq!(rows.row(&p, 1).unwrap(), Some(4097));
        p.update_entry_val(k, 0.);
        // 65 became eligible behind the cursor.
        assert_eq!(rows.row(&p, 1).unwrap(), None);
        p.delete_row(2);
        p.delete_row(4097);
        assert_eq!(Cursor::default().row(&p, 1).unwrap(), Some(65));
        assert_eq!(Cursor::default().singleton(&p).unwrap(), Some(5));
        assert_eq!(p.row_degree.by_degree[0].next(2), Some(3));
        assert_eq!(p.col_degree.by_degree[0].next(6), Some(7));
        p.deadline = Some(std::time::Instant::now());
        assert!(matches!(
            Cursor::default().singleton(&p),
            Err(PresolveError::TimeLimit)
        ));
    }

    #[test]
    fn changed_bound_cascade_visits_only_touched_columns() {
        use crate::tests::make_lp;
        use crate::{aggregation::remove_singleton_rows, bound_tightening::fix_variables};
        let n = 4097;
        let model = make_lp(
            1,
            n,
            &[(0, 4096, 1.)],
            vec![0.; n],
            vec![0.; n],
            vec![2.; n],
            vec![1.],
            vec![1.],
        );
        let mut p = PresolveProblem::from_lp(&model);
        p.changed_bounds = Some(IndexSet::new(n));
        let mut stack = Vec::new();
        assert_eq!(remove_singleton_rows(&mut p, &mut stack).unwrap(), 1);
        assert_eq!(p.changed_bounds.as_ref().unwrap().next(0), Some(4096));
        assert_eq!(fix_variables(&mut p, &mut stack).unwrap(), 1);
        assert!(p.col_deleted[4096]);
        assert_eq!(p.changed_bounds.as_ref().unwrap().next(0), None);
    }
}
