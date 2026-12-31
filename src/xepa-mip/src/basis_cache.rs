//! Keep recent factors for dives, and a bounded ring of packed basis
//! statuses for older siblings. Neither cache owns any node bounds.
use std::collections::VecDeque;
use xepa_simplex::session::{BasisCheckpoint, LpSession, PackedBasis, RowEdit};

const PACKED_BUDGET: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(super) struct BasisCache {
    edits: Vec<RowEdit>,
    recent: VecDeque<(usize, BasisCheckpoint)>,
    packed: Vec<Option<(usize, PackedBasis)>>,
}

impl BasisCache {
    fn demote(&mut self) {
        let (id, basis) = self.recent.pop_front().unwrap();
        if !self.packed.is_empty() {
            let slot = id % self.packed.len();
            self.packed[slot] = Some((id, basis.pack()));
        }
    }

    /// Reuse only statuses across matrix edits, never numerical factors.
    /// Bound the migration log and do the remapping only on a cache hit.
    pub(super) fn edit(&mut self, change: impl FnOnce() -> RowEdit) {
        if self.edits.len() == 128 {
            self.edits.clear();
            self.packed.iter_mut().for_each(|slot| *slot = None);
        }
        while !self.recent.is_empty() {
            self.demote();
        }
        // Release all strong references before mutating the matrix.
        self.edits.push(change());
    }

    pub(super) fn save(&mut self, id: usize, lp: &LpSession) {
        let Some(basis) = lp.checkpoint() else { return };
        if self.recent.back().is_some_and(|(_, b)| !b.matches(lp))
            || self.edits.last().is_some_and(|edit| !edit.matches(lp))
        {
            *self = Self::default();
        }
        let bytes = basis.packed_bytes() + size_of::<Option<(usize, PackedBasis)>>();
        let slots = (PACKED_BUDGET / bytes).min(1024);
        if self.packed.is_empty() || self.packed.len() > slots {
            // Keep only entries whose ring index is unchanged after shrinking.
            self.packed.resize_with(slots, || None);
        }
        let (rows, cols) = lp.shape();
        let n = rows + cols;
        let hot = (64000 / n.max(1)).clamp(1, 8);
        if self.recent.len() >= hot {
            self.demote();
        }
        self.recent.push_back((id, basis));
    }

    pub(super) fn restore(&self, id: usize, lp: &mut LpSession) -> bool {
        if let Some((_, b)) = self.recent.iter().rev().find(|(n, _)| *n == id) {
            return lp.restore(b);
        }
        if !self.packed.is_empty()
            && let Some((n, b)) = &self.packed[id % self.packed.len()]
            && *n == id
        {
            return lp.restore_after_edits(b, &self.edits);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sibling_statuses_cross_cut_appends_and_retirements_but_not_replacements() {
        let p=xepa_core::LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N cost\n G r\nCOLUMNS\n x cost 1 r 1\n y cost 2 r 1\nRHS\n b r 1\nENDATA\n"
        ).unwrap());
        let mut lp = LpSession::new(p.clone());
        assert_eq!(lp.solve(Default::default()).objective, 1.);
        let mut cache = BasisCache::default();
        cache.save(1, &lp);
        let row = xepa_core::CscMatrix::from_coo(&[0], &[0], &[1.], 1, 2);
        cache.edit(|| lp.edit_rows(&[], &row, &[0.], &[2.]));
        assert!(cache.restore(1, &mut lp));
        cache.save(2, &lp);
        cache.edit(|| lp.edit_rows(&[1], &row, &[0.], &[0.5]));
        assert!(cache.restore(1, &mut lp));
        assert!(cache.restore(2, &mut lp));
        assert_eq!(lp.solve(Default::default()).objective, 1.5);
        assert!(!cache.restore(2, &mut LpSession::new(p)));
        cache.save(3, &lp);
        cache.edit(|| lp.edit_rows(&[1], &row, &[0.], &[1.]));
        assert!(!cache.restore(3, &mut lp));
        assert_eq!(lp.solve(Default::default()).objective, 1.);
    }

    #[test]
    fn evicted_parent_can_be_recovered_and_collision_is_a_miss() {
        let p = xepa_core::LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N cost\n G r\nCOLUMNS\n x cost 1 r 1\n y cost 2 r 1\nRHS\n b r 1\nENDATA\n"
        ).unwrap());
        let mut lp = LpSession::new(p.clone());
        assert_eq!(lp.solve(Default::default()).objective, 1.);
        let mut cache = BasisCache::default();
        for id in 0..10 {
            cache.save(id, &lp);
        }
        assert!(!cache.restore(0, &mut LpSession::new(p)));
        lp.set_col_bounds(0, 0., 0.);
        assert_eq!(lp.solve(Default::default()).objective, 2.);
        assert!(cache.restore(0, &mut lp));
        assert_eq!(lp.solve(Default::default()).objective, 2.);
        for id in 10..1034 {
            cache.save(id, &lp);
        }
        assert!(!cache.restore(0, &mut lp));
        assert!(cache.restore(1024, &mut lp));
    }
}
