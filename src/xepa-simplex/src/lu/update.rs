//! Product-form rank-1 LU updates.
//!
//! When a basis column changes (simplex pivot), instead of refactorizing
//! the entire basis from scratch (O(m^2) fill), we perform a rank-1 update
//! to the existing LU factors. This is O(nnz) per update vs O(m * nnz)
//! for full refactorization.
//!
//! After a number of updates (typically 50-200), accuracy degrades and a
//! full refactorization is needed.

use super::{FtEta, SparseLU};

impl SparseLU {
    /// Perform a product-form update after a simplex pivot.
    ///
    /// `ftran_result` is B^{-1} * a_entering (in original space, from FTRAN).
    /// `leave_pos` is the basis position (column index of B) being replaced.
    ///
    /// The new basis B' = B * E where E = I with column `leave_pos` = ftran_result.
    /// We store E^{-1} as an eta vector for subsequent solves.
    ///
    /// Returns true if the update succeeded, false if pivot too small.
    pub fn update(&mut self, ftran_result: &[f64], leave_pos: usize) -> bool {
        self.update_positions(ftran_result, leave_pos, 0..self.m)
    }

    pub(crate) fn update_positions(
        &mut self,
        ftran_result: &[f64],
        leave_pos: usize,
        positions: impl Iterator<Item = usize>,
    ) -> bool {
        // FT requires the original entering column via update_entering.
        if self.forrest.is_some() {
            return false;
        }
        debug_assert_eq!(ftran_result.len(), self.m);

        // The pivot element is ftran_result[leave_pos]
        let pivot = ftran_result[leave_pos];
        if pivot.abs() < 1e-12 {
            return false;
        }

        // Build eta vector: all nonzero entries of ftran_result except leave_pos
        // Updates are append-only until refactorization. A checkpoint
        // shares all completed columns. Recycle only uniquely owned ones.
        let mut column = self.spare_etas.0.pop().unwrap_or_else(|| {
            std::sync::Arc::new(FtEta {
                pivot_pos: leave_pos,
                row_indices: Vec::new(),
                values: Vec::new(),
                new_diag: pivot,
            })
        });
        let eta = std::sync::Arc::get_mut(&mut column).expect("exclusive spare column");
        eta.pivot_pos = leave_pos;
        eta.new_diag = pivot;
        let (eta_rows, eta_vals) = (&mut eta.row_indices, &mut eta.values);
        eta_rows.clear();
        eta_vals.clear();

        for i in positions {
            if i == leave_pos {
                continue;
            }
            let val = ftran_result[i];
            if val.abs() > 1e-15 {
                eta_rows.push(i);
                eta_vals.push(val);
            }
        }

        let eta_fill = eta_rows.len();
        self.ft_etas.push(column);

        self.ft_update_count += 1;
        self.ft_fill += eta_fill;
        // Avoid a row-sized index for short or very sparse update chains.
        if self.border.is_none() && self.m >= 256 && self.ft_fill >= 192 {
            let start = if self.eta_readers.is_empty() {
                0
            } else {
                self.ft_etas.len() - 1
            };
            let words = self.ft_etas.len().div_ceil(64).min(super::READER_WORDS);
            self.eta_readers.resize(self.m * words, 0);
            for k in start..self.ft_etas.len() {
                // OR, never replace. Aliased updates must retain every
                // reader until the next factorization.
                let word = (k / 64) % super::READER_WORDS;
                let block = &mut self.eta_readers[word * self.m..];
                let eta = &self.ft_etas[k];
                let bit = 1u64 << (k % 64);
                block[eta.pivot_pos] |= bit;
                for &i in &eta.row_indices {
                    block[i] |= bit;
                }
            }
        }

        true
    }

    /// Reuse only storage, never numerical updates from a previous basis.
    pub(crate) fn recycle_from(&mut self, old: &mut Self) {
        self.spare_etas.0 = std::mem::take(&mut old.ft_etas);
        self.spare_etas.0.append(&mut old.spare_etas.0);
        self.spare_etas
            .0
            .retain_mut(|e| e.values.capacity() <= 4096 && std::sync::Arc::get_mut(e).is_some());
    }

    /// Reset the FT update state (call after full refactorization).
    pub fn reset_updates(&mut self) {
        self.ft_update_count = 0;
        self.forrest = None;
        self.ft_etas.clear();
        self.eta_readers.clear();
        self.ft_fill = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::super::markowitz;

    #[test]
    fn test_ft_update_preserves_solve() {
        // Start with A = [2 1; 1 3]
        // Factorize, then update column 0 to become [5; 2]
        // New matrix should be [5 1; 2 3]
        let mut lu = markowitz::factorize(2, &[0, 2, 4], &[0, 1, 0, 1], &[2.0, 1.0, 1.0, 3.0], 0.1)
            .expect("factorize");

        // New column that will replace basis position 0
        // First compute B^{-1} * new_col
        let new_col = vec![5.0, 2.0];
        let mut ftran_result = vec![0.0; 2];
        lu.ftran(&new_col, &mut ftran_result);

        // Apply FT update for position 0
        let ok = lu.update(&ftran_result, 0);
        assert!(ok, "FT update should succeed");

        // Now solve with the updated factorization
        // New matrix B' = [5 1; 2 3], det = 15-2 = 13
        // B'^{-1} = [3/13, -1/13; -2/13, 5/13]
        let b = vec![1.0, 1.0];
        let mut x = vec![0.0; 2];
        lu.ftran(&b, &mut x);

        // x = B'^{-1} * b = [(3-1)/13, (-2+5)/13] = [2/13, 3/13]
        let expected_x0 = 2.0 / 13.0;
        let expected_x1 = 3.0 / 13.0;

        assert!(
            (x[0] - expected_x0).abs() < 1e-8,
            "x[0]={}, expected {}",
            x[0],
            expected_x0
        );
        assert!(
            (x[1] - expected_x1).abs() < 1e-8,
            "x[1]={}, expected {}",
            x[1],
            expected_x1
        );
    }

    #[test]
    fn recycling_preserves_live_snapshots_and_their_update_order() {
        let identity = || markowitz::factorize(2, &[0, 1, 2], &[0, 1], &[1., 1.], 0.1).unwrap();
        let mut lu = identity();
        assert!(lu.update(&[2., 1.], 0));
        let parent = lu.clone();
        assert!(std::sync::Arc::ptr_eq(&lu.ft_etas[0], &parent.ft_etas[0]));
        assert!(lu.update(&[1., 4.], 1));
        let mut fresh = identity();
        fresh.recycle_from(&mut lu);
        assert_eq!(fresh.spare_etas.0.len(), 1);
        assert!(fresh.clone().spare_etas.0.is_empty());
        assert!(fresh.update(&[5., -1.], 0));
        let mut x = [0.; 2];
        parent.ftran(&[4., 3.], &mut x);
        assert_eq!(x, [2., 1.]);
        parent.btran(&[4., 2.], &mut x);
        assert_eq!(x, [1., 2.]);
        fresh.ftran(&[5., 4.], &mut x);
        assert_eq!(x, [1., 5.]);
    }

    #[test]
    fn test_multiple_ft_updates() {
        // Start with identity, update both columns
        let mut lu =
            markowitz::factorize(2, &[0, 1, 2], &[0, 1], &[1.0, 1.0], 0.1).expect("factorize");

        // Update col 0 to [3, 1]
        let new_col0 = vec![3.0, 1.0];
        let mut ftran0 = vec![0.0; 2];
        lu.ftran(&new_col0, &mut ftran0);
        assert!(lu.update(&ftran0, 0));

        // Update col 1 to [0, 2]
        let new_col1 = vec![0.0, 2.0];
        let mut ftran1 = vec![0.0; 2];
        lu.ftran(&new_col1, &mut ftran1);
        assert!(lu.update(&ftran1, 1));

        // New matrix: [3 0; 1 2]
        let b = vec![6.0, 5.0];
        let mut x = vec![0.0; 2];
        lu.ftran(&b, &mut x);

        // [3 0; 1 2] * x = [6; 5] => x0 = 2, x1 = (5-2)/2 = 1.5
        assert!((x[0] - 2.0).abs() < 1e-8, "x[0]={}", x[0]);
        assert!((x[1] - 1.5).abs() < 1e-8, "x[1]={}", x[1]);

        assert_eq!(lu.ft_update_count, 2);
    }
}
