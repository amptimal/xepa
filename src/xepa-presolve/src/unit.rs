//! Replace an integral unit pivot by the expression in its equality.
//! The equality row remains in the matrix as bounds on that expression.
//! Restrict the pivot to small integral data so evaluating the expression
//! on an integer solution is exact. All matrix and cost edits are staged.
use super::{Integrality, PostsolveStep, PresolveError, PresolveProblem, exact::exact_axpy};

fn small(x: f64) -> bool {
    x.abs() <= 1e6 && x.fract() == 0.
}

#[derive(Default)]
struct Plan {
    costs: Vec<(usize, f64)>,
    bounds: Vec<(usize, f64, f64)>,
    edits: Vec<(usize, usize, Option<usize>, f64)>,
}

fn translate(side: f64, scale: f64, rhs: f64) -> Option<f64> {
    if side.is_infinite() {
        Some(side)
    } else {
        exact_axpy(side, -scale, rhs)
    }
}

impl Plan {
    fn substitute(
        &mut self,
        p: &mut PresolveProblem,
        row: usize,
        j: usize,
        a: f64,
        terms: &[(usize, f64)],
        stack: &mut Vec<PostsolveStep>,
    ) -> Option<()> {
        let rhs = p.row_lower[row];
        // x_j = a * (rhs - sum(b_k x_k)) since a is +1 or -1.
        let price = a * p.cost[j];
        let offset = exact_axpy(p.obj_offset, price, rhs)?;
        self.costs.clear();
        self.bounds.clear();
        self.edits.clear();
        for &(k, b) in terms {
            if k != j {
                self.costs.push((k, exact_axpy(p.cost[k], -price, b)?));
            }
        }
        let mut fill = 0;
        let mut removed = p.col_nnz(j);
        for (r, c) in p.col_iter(j) {
            if r == row {
                continue;
            }
            if p.row_entries[r].len() > 128
                || !small(c)
                || self.bounds.iter().any(|&(i, _, _)| i == r)
            {
                return None;
            }
            let scale = c * a;
            self.bounds.push((
                r,
                translate(p.row_lower[r], scale, rhs)?,
                translate(p.row_upper[r], scale, rhs)?,
            ));
            for &(k, b) in terms {
                if k == j {
                    continue;
                }
                let mut positions = p.row_entries[r].iter().filter(|&&e| p.entries[e].col == k);
                let entry = positions.next().copied();
                if positions.next().is_some() {
                    return None;
                }
                let old = entry.map_or(0., |e| p.entries[e].val);
                let value = exact_axpy(old, -scale, b)?;
                if !small(value) {
                    return None;
                }
                fill += usize::from(old == 0.);
                removed += usize::from(value == 0.);
                self.edits.push((r, k, entry, value));
            }
        }
        if fill > p.fill_left || fill > removed {
            return None;
        }
        p.fill_left -= fill;
        p.obj_offset = offset;
        for &(k, v) in &self.costs {
            p.cost[k] = v;
        }
        for &(r, l, u) in &self.bounds {
            p.row_lower[r] = l;
            p.row_upper[r] = u;
        }
        for &(r, k, entry, v) in &self.edits {
            if let Some(e) = entry {
                p.update_entry_val(e, v);
            } else {
                p.add_entry(r, k, v);
            }
        }
        let lo = a * p.col_lower[j];
        let hi = a * p.col_upper[j];
        p.row_lower[row] = rhs - lo.max(hi);
        p.row_upper[row] = rhs - lo.min(hi);
        p.delete_col(j);
        stack.push(PostsolveStep::IntegerPivot {
            col: j,
            row,
            constant: a * rhs,
            terms: terms
                .iter()
                .filter(|&&(k, _)| k != j)
                .map(|&(k, b)| (k, -a * b))
                .collect(),
        });
        Some(())
    }
}

// Eliminating even one indicator in a partition can turn all of its
// affine links into general rows. Keep these variables available to
// grouped propagation and branching, including pivots in *other* rows.
fn choice_columns(p: &PresolveProblem) -> Result<Vec<bool>, PresolveError> {
    let mut keep = vec![false; p.ncols];
    for i in 0..p.nrows {
        p.check_time(i)?;
        let rhs = p.row_lower[i];
        if rhs.abs() != 1. || rhs != p.row_upper[i] || p.row_nnz(i) < 2 {
            continue;
        }
        if p.row_iter(i).all(|(j, a)| {
            a == rhs
                && p.integrality[j] != Integrality::Continuous
                && p.col_lower[j] >= 0.
                && p.col_upper[j] <= 1.
        }) {
            for (j, _) in p.row_iter(i) {
                keep[j] = true;
            }
        }
    }
    Ok(keep)
}

pub(super) fn reduce(
    p: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let keep = choice_columns(p)?;
    let mut plan = Plan::default();
    let mut terms = Vec::new();
    let mut count = 0;
    for i in 0..p.nrows {
        p.check_time(i)?;
        let rhs = p.row_lower[i];
        if rhs != p.row_upper[i] || !small(rhs) || !(3..=32).contains(&p.row_nnz(i)) {
            continue;
        }
        terms.clear();
        terms.extend(p.row_iter(i));
        if terms.iter().enumerate().any(|(pos, &(j, b))| {
            p.integrality[j] == Integrality::Continuous
                || !small(b)
                || !small(p.col_lower[j])
                || !small(p.col_upper[j])
                || terms[..pos].iter().any(|&(k, _)| k == j)
        }) {
            continue;
        }
        if let Some(&(j, a)) = terms
            .iter()
            .filter(|&&(j, a)| {
                !keep[j] && a.abs() == 1. && p.col_entries[j].len() <= 8 && p.col_nnz(j) <= 3
            })
            .min_by_key(|&&(j, _)| p.col_nnz(j))
            && plan.substitute(p, i, j, a, &terms, stack).is_some()
        {
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PresolveResult, tests::make_lp};
    use xepa_core::LpProblem;

    fn evaluate(p: &LpProblem, x: &[f64]) -> Option<f64> {
        let mut y = vec![0.; p.num_rows];
        p.a_matrix.matvec(x, &mut y);
        for (j, &v) in x.iter().enumerate() {
            if v.fract() != 0. || !(p.col_lower[j]..=p.col_upper[j]).contains(&v) {
                return None;
            }
        }
        for (i, &v) in y.iter().enumerate() {
            if !(p.row_lower[i]..=p.row_upper[i]).contains(&v) {
                return None;
            }
        }
        Some(p.offset + p.cost.iter().zip(x).map(|(a, b)| a * b).sum::<f64>())
    }

    #[test]
    fn preserve_partition_indicators_even_when_the_link_is_seen_first() {
        for sign in [-1., 1.] {
            let mut lp = make_lp(
                2,
                4,
                &[
                    (0, 0, 1.),
                    (0, 1, 2.),
                    (0, 2, 3.),
                    (0, 3, -2.),
                    (1, 0, sign),
                    (1, 1, sign),
                    (1, 2, sign),
                ],
                vec![0., 0., 0., 1.],
                vec![0.; 4],
                vec![1., 1., 1., 2.],
                vec![0., sign],
                vec![0., sign],
            );
            lp.integrality.fill(Integrality::Integer);
            let mut p = PresolveProblem::from_lp(&lp);
            assert_eq!(reduce(&mut p, &mut Vec::new()).unwrap(), 0);
            assert_eq!(p.active_cols(), 4);
            assert_eq!(p.row_nnz(1), 3);
        }
    }

    #[test]
    fn integer_pivot_preserves_bounds_costs_and_other_rows_in_both_directions() {
        let mut checked = 0;
        for a in [-1., 1.] {
            for b in [-3., -1., 1., 2.] {
                for c in [-2., 1., 3.] {
                    for h in -4..=4 {
                        let mut lp = make_lp(
                            2,
                            3,
                            &[
                                (0, 0, a),
                                (0, 1, b),
                                (0, 2, c),
                                (1, 0, -2.),
                                (1, 1, c),
                                (1, 2, -b),
                            ],
                            vec![-4., 2., 3.],
                            vec![-2.; 3],
                            vec![2.; 3],
                            vec![h as f64, -3.],
                            vec![h as f64, 5.],
                        );
                        lp.integrality.fill(Integrality::Integer);
                        lp.offset = 11.;
                        let mut p = PresolveProblem::from_lp(&lp);
                        let mut stack = Vec::new();
                        assert_eq!(reduce(&mut p, &mut stack).unwrap(), 1);
                        let ps = PresolveResult {
                            orig_ncols: 3,
                            reduced: p.to_lp(),
                            postsolve_stack: stack,
                            stats: Default::default(),
                            col_mapping: vec![1, 2],
                            row_mapping: vec![0, 1],
                            infeasible: false,
                            unbounded: false,
                        };
                        for y in -2..=2 {
                            for z in -2..=2 {
                                let kept = [y as f64, z as f64];
                                let reduced = evaluate(&ps.reduced, &kept);
                                let lifted = ps.postsolve(&kept);
                                assert_eq!(evaluate(&lp, &lifted), reduced);
                                let mut feasible = false;
                                for x in -2..=2 {
                                    let point = [x as f64, kept[0], kept[1]];
                                    if let Some(cost) = evaluate(&lp, &point) {
                                        assert_eq!(point.as_slice(), lifted);
                                        assert_eq!(reduced, Some(cost));
                                        feasible = true;
                                        checked += 1;
                                    }
                                }
                                assert_eq!(feasible, reduced.is_some());
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 500);
    }

    #[test]
    fn inexact_cost_or_nonintegral_term_leaves_the_original_model_untouched() {
        let mut lp = make_lp(
            1,
            3,
            &[(0, 0, 1.), (0, 1, 2.), (0, 2, 3.)],
            vec![1., 1e-20, 1.],
            vec![0.; 3],
            vec![1.; 3],
            vec![1.],
            vec![1.],
        );
        lp.integrality.fill(Integrality::Integer);
        for continuous in [false, true] {
            if continuous {
                lp.integrality[2] = Integrality::Continuous;
                lp.cost[1] = 1.;
            }
            let mut p = PresolveProblem::from_lp(&lp);
            let mut stack = Vec::new();
            assert_eq!(reduce(&mut p, &mut stack).unwrap(), 0);
            assert!(stack.is_empty());
            assert_eq!(p.cost, lp.cost);
            assert_eq!(p.active_cols(), 3);
            assert_eq!(p.row_nnz(0), 3);
            assert_eq!(p.row_lower, p.row_upper);
        }
    }
}
