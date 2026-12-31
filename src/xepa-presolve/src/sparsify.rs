//! Reversible sparse row cancellation. A retained equality is a valid
//! pivot for either side of a ranged row. Only commit exact products
//! and sums, including both endpoints, after checking the net saving.
use crate::exact::exact_axpy;
use crate::{PostsolveStep, PresolveError, PresolveProblem, PresolveStats};

const WIDTH: usize = 32;

fn shift(side: f64, scale: f64, rhs: f64) -> Option<f64> {
    if side.is_infinite() {
        Some(side)
    } else {
        exact_axpy(side, -scale, rhs)
    }
}

struct Change {
    row: usize,
    lower: f64,
    upper: f64,
    edits: [(usize, f64); WIDTH],
    saved: usize,
}

impl Change {
    fn propose(
        p: &PresolveProblem,
        row: usize,
        pivot: &[(usize, f64)],
        rhs: f64,
        scale: f64,
    ) -> Option<Self> {
        let mut change = Self {
            row,
            lower: shift(p.row_lower[row], scale, rhs)?,
            upper: shift(p.row_upper[row], scale, rhs)?,
            edits: [(0, 0.); WIDTH],
            saved: 0,
        };
        let mut fill = 0;
        for (&(col, a), edit) in pivot.iter().zip(&mut change.edits) {
            let (index, old) = p.row_entries[row]
                .iter()
                .find(|&&e| p.entries[e].col == col)
                .map_or((usize::MAX, 0.), |&e| (e, p.entries[e].val));
            let value = exact_axpy(old, -scale, a)?;
            if value == 0. {
                change.saved += 1;
            } else {
                // Avoid near cancellations and excessive coefficient growth.
                if !(1e-8..=1e9).contains(&value.abs()) {
                    return None;
                }
                if old == 0. {
                    fill += 1;
                    if fill > 2 {
                        return None;
                    }
                }
            }
            *edit = (index, value);
        }
        if change.saved <= fill {
            return None;
        }
        change.saved -= fill;
        Some(change)
    }

    fn commit(self, p: &mut PresolveProblem, pivot: &[(usize, f64)]) {
        for ((index, value), &(col, _)) in self.edits.into_iter().zip(pivot) {
            if index == usize::MAX {
                p.add_entry(self.row, col, value);
            } else {
                p.update_entry_val(index, value);
            }
        }
        p.row_lower[self.row] = self.lower;
        p.row_upper[self.row] = self.upper;
    }
}

pub(super) fn reduce(
    p: &mut PresolveProblem,
    stats: &mut PresolveStats,
    stack: &mut Vec<PostsolveStep>,
) -> Result<(), PresolveError> {
    let mut pivot = Vec::with_capacity(WIDTH);
    let mut work = p.entries.len().saturating_mul(64).max(4096);
    for i in 0..p.nrows {
        p.check_time(i)?;
        let rhs = p.row_lower[i];
        if p.row_upper[i] != rhs || !rhs.is_finite() || !(3..=WIDTH).contains(&p.row_nnz(i)) {
            continue;
        }
        pivot.clear();
        pivot.extend(p.row_iter(i));
        // Each edit must have a distinct destination, even for a
        // noncanonical external sparse matrix with duplicate coordinates.
        if pivot
            .iter()
            .enumerate()
            .any(|(k, (col, _))| pivot[..k].iter().any(|(j, _)| j == col))
        {
            continue;
        }
        // At most two pivot positions can be missing in the target.
        // The three shortest columns therefore cover all acceptable supports.
        let anchors = pivot.len().min(3);
        pivot.select_nth_unstable_by_key(anchors - 1, |&(j, _)| (p.col_entries[j].len(), j));
        for &(j, a) in &pivot[..anchors] {
            if p.col_entries[j].len() > 32
                || a.abs() < 1e-8
                || pivot.iter().any(|&(_, v)| v.abs() > 1e3 * a.abs())
            {
                continue;
            }
            // Each candidate already contains the anchor column.
            // Snapshot its length so new fill can never extend this scan.
            for k in 0..p.col_entries[j].len() {
                let entry = p.entries[p.col_entries[j][k]];
                let row = entry.row;
                let scale = entry.val / a;
                if row == i
                    || p.row_nnz(row) < pivot.len()
                    || p.row_entries[row].len() > 96
                    || !(1e-3..=1e3).contains(&scale.abs())
                {
                    continue;
                }
                let Some(left) = work.checked_sub(p.row_entries[row].len() * pivot.len()) else {
                    return Ok(());
                };
                work = left;
                if let Some(change) = Change::propose(p, row, &pivot, rhs, scale) {
                    stats.sparsified_nonzeros += change.saved;
                    change.commit(p, &pivot);
                    stack.push(PostsolveStep::RowDifference {
                        row,
                        pivot: i,
                        scale,
                    });
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::make_lp;
    use xepa_core::ObjSense;

    #[test]
    fn partial_match_before_other_reductions_keeps_the_exact_remainder() {
        let original = make_lp(
            2,
            4,
            &[
                (0, 0, 1.),
                (0, 1, 2.),
                (0, 2, 3.),
                (1, 0, -0.99),
                (1, 1, -2.),
                (1, 2, -3.),
                (1, 3, -1.),
            ],
            vec![1., 2., 3., 1.],
            vec![0.; 4],
            vec![10.; 4],
            vec![7., -10.],
            vec![7., -8.],
        );
        let mut p = PresolveProblem::from_lp(&original);
        reduce(&mut p, &mut PresolveStats::default(), &mut vec![]).unwrap();
        assert_eq!(p.active_row_entries(1), vec![(0, 1. - 0.99), (3, -1.)]);
        assert_eq!((p.row_lower[1], p.row_upper[1]), (-3., -1.));
        for x in [[0., 2., 1., 1.], [1., 3., 0., 1.], [7., 0., 0., 1.07]] {
            let mut before = [0.; 2];
            let mut after = [0.; 2];
            original.a_matrix.matvec(&x, &mut before);
            p.to_lp().a_matrix.matvec(&x, &mut after);
            assert_eq!(before[0], 7.);
            assert!((before[1] + 7. - after[1]).abs() < 1e-14);
            assert_eq!(before[1] <= -8. + 1e-10, after[1] <= -1. + 1e-10);
        }
    }

    #[test]
    fn chained_equalities_preserve_original_prices_and_both_sides() {
        // Row 1 becomes a new pivot after subtracting a multiple of row 0.
        // The third row has bounds on both sides and one unrelated term.
        for a in [-4., -0.5, 1., 1.25] {
            for b in [-2., 0.25, 2.] {
                let mut entries = vec![(2, 6, 1.)];
                for j in 0..3 {
                    entries.extend([
                        (0, j, 0.5),
                        (1, j, 0.5 * a),
                        (1, j + 3, 2.),
                        (2, j + 3, 2. * b),
                    ]);
                }
                let original = make_lp(
                    3,
                    7,
                    &entries,
                    vec![0.; 7],
                    vec![0.; 7],
                    vec![10.; 7],
                    vec![1., a + 6., 6. * b + 2.],
                    vec![1., a + 6., 6. * b + 7.],
                );
                let mut p = PresolveProblem::from_lp(&original);
                let mut stats = PresolveStats::default();
                let mut steps = Vec::new();
                reduce(&mut p, &mut stats, &mut steps).unwrap();
                assert_eq!(stats.sparsified_nonzeros, 6);
                assert_eq!(p.active_row_entries(2), vec![(6, 1.)]);
                assert_eq!((p.row_lower[2], p.row_upper[2]), (2., 7.));
                let mut prices = [3., 5., 7.];
                for step in steps.iter().rev() {
                    step.restore_row_price(&mut prices, ObjSense::Minimize)
                        .unwrap();
                }
                let mut gradient = vec![0.; 7];
                original.a_matrix.matvec_transpose(&prices, &mut gradient);
                assert_eq!(gradient, vec![1.5, 1.5, 1.5, 10., 10., 10., 7.]);
            }
        }
    }

    #[test]
    fn one_fill_requires_two_cancellations_and_exact_sides() {
        let entries = [
            (0, 0, 1.),
            (0, 1, 2.),
            (0, 2, 4.),
            (1, 0, 1.),
            (1, 1, 2.),
            (1, 3, 1.),
            (2, 2, 1.),
        ];
        for rhs in [0.125, 1e-18] {
            let original = make_lp(
                3,
                4,
                &entries,
                vec![0.; 4],
                vec![0.; 4],
                vec![10.; 4],
                vec![rhs, f64::NEG_INFINITY, 0.],
                vec![rhs, 1., 1.],
            );
            let mut p = PresolveProblem::from_lp(&original);
            let mut stats = PresolveStats::default();
            let mut steps = Vec::new();
            reduce(&mut p, &mut stats, &mut steps).unwrap();
            if rhs == 0.125 {
                assert_eq!(stats.sparsified_nonzeros, 1);
                assert_eq!(p.row_nnz(1), 2);
                assert_eq!(p.col_nnz(2), 3);
                assert_eq!(p.row_lower[1], f64::NEG_INFINITY);
                assert_eq!(p.row_upper[1], 0.875);
                assert_eq!(p.active_row_entries(1), vec![(3, 1.), (2, -4.)]);
            } else {
                assert!(steps.is_empty());
                assert_eq!(p.active_row_entries(1), vec![(0, 1.), (1, 2.), (3, 1.)]);
                assert_eq!(p.row_upper[1], 1.);
            }
        }
    }
}
