//! Reconcile two original-coordinate models. A matching sparsity pattern
//! alone cannot establish that the old factors are still usable.
use super::LpSession;
use xepa_core::{CscMatrix, LpProblem};

pub fn shared_prefix(a: &CscMatrix, b: &CscMatrix) -> bool {
    if a.ncols != b.ncols {
        return false;
    }
    if a.nrows == b.nrows && a.col_ptrs == b.col_ptrs && a.row_indices == b.row_indices {
        return a.values == b.values;
    }
    // Frozen export orders row IDs. Callers need not reproduce the
    // order within a column. Both matrices have passed duplicate checks.
    let m = a.nrows.min(b.nrows);
    let mut scatter = Vec::new();
    for j in 0..a.ncols {
        let (ai, av) = a.col_slice(j);
        let (bi, bv) = b.col_slice(j);
        if ai == bi {
            if av != bv {
                return false;
            }
            continue;
        }
        if scatter.is_empty() {
            scatter.resize(m, None);
        }
        let mut count = 0;
        for (&i, &v) in ai.iter().zip(av) {
            if i < m {
                scatter[i] = Some(v);
                count += 1;
            }
        }
        for (&i, &v) in bi.iter().zip(bv) {
            if i < m {
                if scatter[i].take() != Some(v) {
                    return false;
                }
                count -= 1;
            }
        }
        if count != 0 {
            return false;
        }
    }
    true
}

pub fn suffix(a: &CscMatrix, first: usize) -> CscMatrix {
    let mut batch = CscMatrix::empty(a.nrows - first, a.ncols);
    for j in 0..a.ncols {
        let (rows, values) = a.col_slice(j);
        for (&i, &v) in rows.iter().zip(values) {
            if i >= first {
                batch.row_indices.push(i - first);
                batch.values.push(v);
            }
        }
        batch.col_ptrs[j + 1] = batch.values.len();
    }
    batch
}

impl LpSession {
    /// Refresh costs and domains, and append or delete a suffix of rows.
    /// Inputs are validated models. Never carry a previous feasibility
    /// conclusion, cutoff, or reduced costs across the edit.
    pub fn reconcile(&mut self, next: &LpProblem) -> bool {
        let old = self.model();
        let m = old.num_rows;
        if old.sense != next.sense
            || old.offset != next.offset
            || old.integrality != next.integrality
            || old.num_cols != next.num_cols
            || !shared_prefix(&old.a_matrix, &next.a_matrix)
            || next
                .col_lower
                .iter()
                .chain(&next.row_lower)
                .zip(next.col_upper.iter().chain(&next.row_upper))
                .any(|(&l, &u)| !(l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY))
        {
            return false;
        }
        self.point = None;
        if next.num_rows < m {
            self.remove_rows(&(next.num_rows..m).collect::<Vec<_>>());
        }
        for j in 0..next.num_cols {
            self.set_cost(j, next.cost[j]);
            self.set_col_bounds(j, next.col_lower[j], next.col_upper[j]);
        }
        for i in 0..next.num_rows.min(m) {
            self.set_row_bounds(i, next.row_lower[i], next.row_upper[i]);
        }
        if next.num_rows > m {
            // The full CSC and both bound arrays were validated up front.
            self.append_rows(
                &suffix(&next.a_matrix, m),
                &next.row_lower[m..],
                &next.row_upper[m..],
            );
        }
        true
    }
}
