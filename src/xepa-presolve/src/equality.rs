//! Exact sparse differences of long equalities. Retain the pivot equation,
//! so subtracting it from any number of other equations is reversible.
use crate::{PostsolveStep, PresolveResult};
use std::time::Instant;
use xepa_core::{CsrMatrix, execution};

fn integral(v: f64) -> bool {
    v.abs() <= 1e9 && v.fract() == 0.
}

fn difference(rows: &CsrMatrix, row: usize, pivot: usize, out: &mut Vec<(usize, f64)>) {
    let (a, va) = rows.row_slice(row);
    let (b, vb) = rows.row_slice(pivot);
    let (mut j, mut k) = (0, 0);
    out.clear();
    while j < a.len() || k < b.len() {
        let left = a.get(j).copied().unwrap_or(usize::MAX);
        let right = b.get(k).copied().unwrap_or(usize::MAX);
        let col = left.min(right);
        let mut coefficient = 0.;
        if left == col {
            coefficient = va[j];
            j += 1;
        }
        if right == col {
            coefficient -= vb[k];
            k += 1;
        }
        if coefficient != 0. {
            out.push((col, coefficient));
        }
    }
}

impl PresolveResult {
    /// Subtract one common equation per width bucket, using integral
    /// coefficients and right-hand sides only. No variables are eliminated.
    /// Commit the entire edit only when it removes at least 20% of the
    /// matrix. The previous reduction and its undo stack survive a timeout.
    pub fn sparsify_equalities(&mut self, deadline: Option<Instant>) -> bool {
        let p = &mut self.reduced;
        let stopped =
            || execution::cancelled() || deadline.is_some_and(|end| Instant::now() >= end);
        let nnz = p.a_matrix.nnz();
        if stopped()
            || self.infeasible
            || self.unbounded
            || p.is_mip()
            || nnz < p.num_rows.saturating_mul(5)
            || p.num_cols < 64
            || self.row_mapping.len() != p.num_rows
        {
            return false;
        }
        // Reject ineligible matrices before allocating a second view.
        // The sum is an upper bound on the number of entries we can save.
        let mut count = vec![0usize; p.num_rows];
        for (chunk, indices) in p.a_matrix.row_indices.chunks(65536).enumerate() {
            if chunk > 0 && stopped() {
                return false;
            }
            for &i in indices {
                count[i] += 1;
            }
        }
        let eligible = |i: usize| {
            count[i] >= 64 && p.row_lower[i] == p.row_upper[i] && integral(p.row_lower[i])
        };
        let possible: usize = (0..p.num_rows)
            .filter(|&i| eligible(i))
            .map(|i| count[i])
            .sum();
        if possible < nnz.div_ceil(5) || stopped() {
            return false;
        }
        let rows = p.a_matrix.to_csr();
        let mut out = CsrMatrix {
            nrows: p.num_rows,
            ncols: p.num_cols,
            row_ptrs: vec![0],
            col_indices: Vec::new(),
            values: Vec::new(),
        };
        let mut anchors = [None; usize::BITS as usize];
        let mut delta = Vec::new();
        let mut edits = Vec::new();
        for i in 0..p.num_rows {
            if i % 256 == 0 && stopped() {
                return false;
            }
            let (cols, vals) = rows.row_slice(i);
            let mut keep = true;
            if eligible(i)
                && vals.iter().copied().all(integral)
                && cols.windows(2).all(|pair| pair[0] < pair[1])
            {
                let pivot = *anchors[cols.len().ilog2() as usize].get_or_insert(i);
                if pivot != i {
                    difference(&rows, i, pivot, &mut delta);
                    if !delta.is_empty() && delta.len() * 4 <= cols.len() * 3 {
                        edits.push((i, pivot));
                        out.col_indices.extend(delta.iter().map(|v| v.0));
                        out.values.extend(delta.iter().map(|v| v.1));
                        keep = false;
                    }
                }
            }
            if keep {
                out.col_indices.extend_from_slice(cols);
                out.values.extend_from_slice(vals);
            }
            out.row_ptrs.push(out.values.len());
        }
        let saved = nnz - out.values.len();
        if saved == 0 || saved < nnz.div_ceil(5) || stopped() {
            return false;
        }
        let matrix = out.to_csc();
        if stopped() {
            return false;
        }
        for (i, pivot) in edits {
            p.row_lower[i] -= p.row_lower[pivot];
            p.row_upper[i] = p.row_lower[i];
            self.postsolve_stack.push(PostsolveStep::RowDifference {
                row: self.row_mapping[i],
                pivot: self.row_mapping[pivot],
                scale: 1.,
            });
        }
        p.a_matrix = matrix;
        self.stats.sparsified_nonzeros += saved;
        self.stats.nonzeros_removed += saved.saturating_sub(self.stats.nonzeros_added);
        self.stats.nonzeros_added = self.stats.nonzeros_added.saturating_sub(saved);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Presolver, tests::make_lp};
    use xepa_core::Integrality;

    fn instance() -> PresolveResult {
        let entries: Vec<_> = (0..4)
            .flat_map(|i| (0..65).map(move |j| (i, j, if i == j { 2. } else { 1. })))
            .collect();
        let lp = make_lp(
            4,
            65,
            &entries,
            vec![1.; 65],
            vec![0.; 65],
            vec![5.; 65],
            vec![3., 4., 5., 6.],
            vec![3., 4., 5., 6.],
        );
        Presolver {
            max_passes: 0,
            ..Default::default()
        }
        .presolve(&lp)
    }

    #[test]
    fn recover_prices_and_residuals_under_row_differences() {
        let mut ps = instance();
        let original = ps.reduced.clone();
        assert!(ps.sparsify_equalities(None));
        assert_eq!(ps.reduced.a_matrix.nnz(), 65 + 6);
        assert_eq!(ps.stats.sparsified_nonzeros, 189);
        assert_eq!(ps.reduced.row_lower, [3., 1., 2., 3.]);
        assert_eq!(ps.reduced.row_upper, ps.reduced.row_lower);
        let x: Vec<_> = (0..65).map(|i| (i % 5) as f64).collect();
        let mut before = vec![0.; 4];
        let mut after = vec![0.; 4];
        original.a_matrix.matvec(&x, &mut before);
        ps.reduced.a_matrix.matvec(&x, &mut after);
        for i in 1..4 {
            assert_eq!(after[i], before[i] - before[0]);
        }
        let mut prices = vec![3., -2., -1., 7.];
        let mut rc = vec![0.; 65];
        let mut target = vec![0.; 65];
        ps.reduced.a_matrix.matvec_transpose(&prices, &mut target);
        for step in ps.postsolve_stack.iter().rev() {
            step.restore_row_price(&mut prices, original.sense).unwrap();
        }
        original.a_matrix.matvec_transpose(&prices, &mut rc);
        assert_eq!(prices, [-1., -2., -1., 7.]);
        assert_eq!(rc, target);
        assert_eq!(ps.postsolve(&x), x);
    }

    #[test]
    fn skip_nonintegral_inequality_and_cancelled_edits() {
        let mut ps = instance();
        ps.reduced.row_upper[1] = 5.;
        ps.reduced.row_upper[2] = 5.25;
        ps.reduced.row_lower[2] = 5.25;
        assert!(!ps.sparsify_equalities(Some(Instant::now())));
        assert!(ps.postsolve_stack.is_empty());
        ps.reduced.integrality[0] = Integrality::Integer;
        assert!(!ps.sparsify_equalities(None));
        ps.reduced.integrality[0] = Integrality::Continuous;
        assert!(ps.sparsify_equalities(None));
        assert_eq!(ps.postsolve_stack.len(), 1);
        assert_eq!(ps.reduced.row_lower, [3., 4., 5.25, 3.]);
        assert_eq!(ps.reduced.row_upper, [3., 5., 5.25, 3.]);
        assert!(!ps.sparsify_equalities(None));
    }
}
