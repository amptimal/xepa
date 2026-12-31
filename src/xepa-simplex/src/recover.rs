//! Price-guided completion of a postsolved basis.
pub(crate) mod chain;
use crate::{SimplexBasis, VarStatus, session::check_solution};
use xepa_core::{LpProblem, ObjSense};
use xepa_presolve::{PostsolveStep, PresolveResult};

pub(crate) struct Lift {
    pub(crate) basis: SimplexBasis,
    pub(crate) alternate: Option<SimplexBasis>,
    pub(crate) x: Vec<f64>,
    pub(crate) activity: Vec<f64>,
    pub(crate) needs_rank: bool,
}

/// Reconstruct membership and nonbasic sides in original coordinates.
/// The proposed basis still needs a factorization and original checks.
pub(crate) fn lift(
    problem: &LpProblem,
    ps: &PresolveResult,
    result: &crate::SimplexResult,
    end: std::time::Instant,
) -> Option<Lift> {
    use crate::SimplexStatus;
    if result.status != SimplexStatus::Optimal || !result.objective.is_finite() {
        return None;
    }
    let xepa_presolve::RecoveredBasis { x, activity, basic } =
        ps.postsolve_basis_with_prices(problem, &result.x, &result.basis.basic_vars, &result.y)?;
    let n = problem.num_cols;
    let m = problem.num_rows;
    let mut basis = SimplexBasis::new(n + m, m);
    let mut needs_rank = false;
    for (j, &is_basic) in basic.iter().enumerate() {
        if is_basic {
            basis.basic_vars.push(j);
            basis.var_status[j] = VarStatus::Basic;
            continue;
        }
        let (v, l, u) = if j < n {
            (x[j], problem.col_lower[j], problem.col_upper[j])
        } else {
            (
                -activity[j - n],
                -problem.row_upper[j - n],
                -problem.row_lower[j - n],
            )
        };
        basis.var_status[j] = if l == u {
            VarStatus::Fixed
        } else if (l - v).abs().min((u - v).abs()) <= 1e-7 {
            if (l - v).abs() <= (u - v).abs() {
                VarStatus::AtLower
            } else {
                VarStatus::AtUpper
            }
        } else if !l.is_finite() && !u.is_finite() && v.abs() <= 1e-7 {
            VarStatus::FreeNonbasic
        } else {
            needs_rank = true;
            break;
        };
    }
    if needs_rank {
        basis = active_basis(problem, &x, &activity, end)?;
    } else {
        basis.rebuild_index();
    }
    let alternate = complete(problem, ps, &result.y, &x, &activity, &mut basis);
    Some(Lift {
        basis,
        alternate,
        x,
        activity,
        needs_rank,
    })
}

/// A forcing row can fix variables at their original bounds. Returning
/// its slack to the basis then sets its price to zero, which may give
/// the restored columns the wrong reduced-cost signs. Reverse each such
/// step by moving the row price to the last violated breakpoint and
/// making that column basic. Singleton bounds admit the same operation.
///
/// If reverse prices already satisfy KKT, use the new membership first.
/// Otherwise keep the original lift and offer the price-guided basis as a
/// second candidate. Both require factorization and original-space checks.
pub(crate) fn complete(
    p: &LpProblem,
    ps: &PresolveResult,
    reduced_y: &[f64],
    x: &[f64],
    activity: &[f64],
    basis: &mut SimplexBasis,
) -> Option<SimplexBasis> {
    if ps.row_mapping.len() != reduced_y.len()
        || !ps.postsolve_stack.iter().any(|s| {
            matches!(
                s,
                PostsolveStep::ForcingRow { .. }
                    | PostsolveStep::SingletonRow { .. }
                    | PostsolveStep::BoundTightened { .. }
            )
        })
    {
        return None;
    }
    let sign = if p.sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut price = vec![0.; p.num_rows];
    for (&i, &v) in ps.row_mapping.iter().zip(reduced_y) {
        price[i] = v;
    }
    let mut candidate = basis.clone();
    let mut changed = false;
    for step in ps.postsolve_stack.iter().rev() {
        // Parallel rows can differ on columns already eliminated by a
        // forcing row. Their prices are interchangeable only in the reduced
        // problem. Restore the actual binding side before scoring columns.
        if let PostsolveStep::DoubletonEquation {
            row,
            col_elim,
            col_kept,
            coeff_kept,
            ..
        } = *step
            && !candidate.is_basic(col_elim)
            && candidate.is_basic(col_kept)
            && coeff_kept.abs() > 1e-12
        {
            // When the kept column pivoted into the basis instead of the
            // eliminated column, zero the kept column's reduced cost.
            let delta = crate::session::price(p, col_kept, &price) / coeff_kept;
            if !delta.is_finite() {
                return None;
            }
            price[row] += delta;
            continue;
        }
        step.restore_row_price(&mut price, p.sense)?;
        if let PostsolveStep::SingletonRow {
            row, col, coeff, ..
        } = *step
            && candidate.is_basic(col)
            && !candidate.is_basic(p.num_cols + row)
        {
            // The implied bound put the restored column in the basis.
            // Its original reduced cost must be zero, even when another
            // elimination later needs this multiplier.
            let delta = crate::session::price(p, col, &price) / coeff;
            if !delta.is_finite() {
                return None;
            }
            price[row] += delta;
            continue;
        }
        if let PostsolveStep::BoundTightened { row, col, .. } = *step
            && candidate.is_basic(col)
            && !candidate.is_basic(p.num_cols + row)
        {
            // BoundTightened swapped `col` into the basis and removed row's slack.
            // Update `price[row]` so `col` has zero reduced cost before earlier
            // reverse steps consume `price[row]`.
            let (rs, vs) = p.a_matrix.col_slice(col);
            let mut coeff = 0.;
            for (&r, &a) in rs.iter().zip(vs) {
                if r == row {
                    coeff += a;
                }
            }
            if coeff.abs() > 1e-12 {
                let delta = crate::session::price(p, col, &price) / coeff;
                if delta.is_finite() {
                    price[row] += delta;
                }
            }
            continue;
        }
        let mut lead = None;
        let mut size = 0.;
        let mut consider = |i: usize, j: usize| {
            let slack = p.num_cols + i;
            if candidate.is_basic(j)
                || !candidate.is_basic(slack)
                || candidate.var_status[j] == VarStatus::Fixed
            {
                return;
            }
            let (rs, vs) = p.a_matrix.col_slice(j);
            let mut rc = p.cost[j];
            let mut pivot = 0.;
            for (&r, &a) in rs.iter().zip(vs) {
                rc -= price[r] * a;
                if r == i {
                    pivot += a;
                }
            }
            // A wrong sign toward an infinite bound is rejected above
            // 1e-9 by the final certificate, even if the dual tolerance
            // for finite moves is more permissive.
            let bad = match candidate.var_status[j] {
                VarStatus::AtUpper => sign * rc > 1e-9,
                VarStatus::AtLower => sign * rc < -1e-9,
                _ => false,
            };
            if !bad || pivot.abs() < 1e-12 {
                return;
            }
            let delta = rc / pivot;
            if !delta.is_finite() || delta.abs() <= size {
                return;
            }
            // The signed slack is -Ax, so an active original lower
            // bound corresponds to an upper-bound nonbasic slack.
            let (target, status) = if sign * delta > 0. {
                (p.row_lower[i], VarStatus::AtUpper)
            } else {
                (p.row_upper[i], VarStatus::AtLower)
            };
            if (activity[i] - target).abs() > 1e-7 {
                return;
            }
            let status = if p.row_lower[i] == p.row_upper[i] {
                VarStatus::Fixed
            } else {
                status
            };
            lead = Some((i, j, status, delta));
            size = delta.abs();
        };
        match step {
            PostsolveStep::ForcingRow { row, fixed_vars } => {
                for &(j, _) in fixed_vars {
                    consider(*row, j);
                }
            }
            PostsolveStep::SingletonRow { row, col, .. }
            | PostsolveStep::BoundTightened { row, col, .. } => consider(*row, *col),
            _ => continue,
        }
        if let Some((i, j, status, delta)) = lead {
            price[i] += delta;
            candidate.pivot(j, candidate.basic_index[p.num_cols + i], status);
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    let check = check_solution(p, x, &price)?;
    if check.acceptable(1e-7) {
        *basis = candidate;
        None
    } else {
        (check.primal <= 1e-7 && check.objective.is_finite()).then_some(candidate)
    }
}

/// Restore a vertex when an implied bound points to a row which became
/// inactive later. Every interior structural column must enter. Only
/// active rows can release a slack. Rank selection uses the rectangular
/// submatrix, so unrelated basic slacks incur no factorization cost here.
pub(crate) fn active_basis(
    p: &LpProblem,
    x: &[f64],
    activity: &[f64],
    end: std::time::Instant,
) -> Option<SimplexBasis> {
    use crate::lu::markowitz::independent_columns;
    let n = p.num_cols;
    let m = p.num_rows;
    let mut basis = SimplexBasis::new(n + m, m);
    let mut active = Vec::new();
    let mut map = vec![usize::MAX; m];
    let mut required = Vec::new();
    for j in 0..n + m {
        let (v, l, u) = if j < n {
            (x[j], p.col_lower[j], p.col_upper[j])
        } else {
            let i = j - n;
            (-activity[i], -p.row_upper[i], -p.row_lower[i])
        };
        if !v.is_finite() || v < l - 1e-7 || v > u + 1e-7 {
            return None;
        }
        let status = if l == u {
            VarStatus::Fixed
        } else if (v - l).abs() <= 1e-7 && (v - l).abs() <= (u - v).abs() {
            VarStatus::AtLower
        } else if (u - v).abs() <= 1e-7 {
            VarStatus::AtUpper
        } else if j < n && !l.is_finite() && !u.is_finite() && v.abs() <= 1e-7 {
            VarStatus::FreeNonbasic
        } else {
            VarStatus::Basic
        };
        basis.var_status[j] = status;
        if j < n && status == VarStatus::Basic {
            required.push(j);
        }
        if j >= n {
            if status != VarStatus::Basic {
                map[j - n] = active.len();
                active.push(j - n);
            }
            basis.basic_vars.push(j);
        }
    }
    if required.len() > active.len() {
        return None;
    }
    if !required.is_empty() {
        let mut ptr = vec![0];
        let mut rows = vec![];
        let mut values = vec![];
        for &j in &required {
            let (js, vs) = p.a_matrix.col_slice(j);
            for (&i, &v) in js.iter().zip(vs) {
                if map[i] != usize::MAX {
                    rows.push(map[i]);
                    values.push(v);
                }
            }
            ptr.push(rows.len());
        }
        let pivots = independent_columns(active.len(), &ptr, &rows, &values, end)?;
        if pivots.len() != required.len() {
            return None;
        }
        for (i, j) in pivots {
            basis.basic_vars[active[i]] = required[j];
        }
    }
    for &j in &basis.basic_vars {
        basis.var_status[j] = VarStatus::Basic;
    }
    basis.rebuild_index();
    Some(basis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DualSimplexSolver;
    use xepa_core::{CscMatrix, lp::Integrality};

    #[test]
    fn restore_parallel_price_before_selecting_a_forced_pivot() {
        // Fix x=y=0, then intersect z+x <= 2 and 2z+6x <= 2.
        // Only the latter sets the price. Charging it to the former
        // makes x look attractive when y must enter the basis.
        for sign in [1., -1.] {
            let p = LpProblem {
                name: "forced before parallel".into(),
                num_cols: 3,
                num_rows: 3,
                a_matrix: CscMatrix::from_coo(
                    &[0, 1, 2, 0, 1, 2],
                    &[0, 0, 0, 1, 2, 2],
                    &[1., 1., 6., 2., 1., 2.],
                    3,
                    3,
                ),
                col_lower: vec![0.; 3],
                col_upper: vec![f64::INFINITY; 3],
                cost: vec![-5. * sign, -4. * sign, -2. * sign],
                row_lower: vec![f64::NEG_INFINITY; 3],
                row_upper: vec![0., 2., 2.],
                integrality: vec![Integrality::Continuous; 3],
                offset: 0.,
                sense: if sign > 0. {
                    ObjSense::Minimize
                } else {
                    ObjSense::Maximize
                },
                row_names: vec![],
                col_names: vec![],
            };
            let ps = PresolveResult {
                orig_ncols: 3,
                reduced: p.clone(),
                postsolve_stack: vec![
                    PostsolveStep::ForcingRow {
                        row: 0,
                        fixed_vars: vec![(0, 0.), (1, 0.)],
                    },
                    PostsolveStep::ParallelRow {
                        row_kept: 1,
                        row_removed: 2,
                        scale: 2.,
                        lower_from_removed: false,
                        upper_from_removed: true,
                    },
                ],
                stats: Default::default(),
                col_mapping: vec![2],
                row_mapping: vec![1],
                infeasible: false,
                unbounded: false,
            };
            let data = crate::data::SimplexData::from_lp(&p);
            let mut basis = crate::crash::slack_basis(&data);
            basis.pivot(2, 2, VarStatus::AtLower);
            complete(
                &p,
                &ps,
                &[-2. * sign],
                &[0., 0., 1.],
                &[0., 1., 2.],
                &mut basis,
            );
            assert_eq!(basis.basic_vars, vec![1, 4, 2]);
            let lu = DualSimplexSolver::with_defaults()
                .factorize_basis(&data, &basis)
                .unwrap();
            let mut y = [0.; 3];
            lu.btran(&[p.cost[1], 0., p.cost[2]], &mut y);
            assert_eq!(y, [-2. * sign, 0., -sign]);
        }
    }

    #[test]
    fn forcing_price_uses_the_most_restrictive_column_for_either_sense() {
        for sign in [1., -1.] {
            for side in [1., -1.] {
                let p = LpProblem {
                    name: "forced".into(),
                    num_cols: 2,
                    num_rows: 1,
                    a_matrix: CscMatrix::from_coo(&[0, 0], &[0, 1], &[side, 2. * side], 1, 2),
                    col_lower: vec![0.; 2],
                    col_upper: vec![1.; 2],
                    cost: vec![-sign, -6. * sign],
                    row_lower: vec![if side < 0. { 0. } else { f64::NEG_INFINITY }],
                    row_upper: vec![if side > 0. { 0. } else { f64::INFINITY }],
                    integrality: vec![Integrality::Continuous; 2],
                    offset: 0.,
                    sense: if sign > 0. {
                        ObjSense::Minimize
                    } else {
                        ObjSense::Maximize
                    },
                    row_names: vec![],
                    col_names: vec![],
                };
                let mut ps = PresolveResult {
                    orig_ncols: 2,
                    reduced: p.clone(),
                    postsolve_stack: vec![PostsolveStep::ForcingRow {
                        row: 0,
                        fixed_vars: vec![(0, 0.), (1, 0.)],
                    }],
                    stats: Default::default(),
                    col_mapping: vec![],
                    row_mapping: vec![],
                    infeasible: false,
                    unbounded: false,
                };
                let mut b = crate::crash::slack_basis(&crate::data::SimplexData::from_lp(&p));
                let original = b.clone();
                complete(&p, &ps, &[], &[0.; 2], &[0.], &mut b);
                assert_eq!(b.basic_vars, vec![1]);
                let lu = DualSimplexSolver::with_defaults()
                    .factorize_basis(&crate::data::SimplexData::from_lp(&p), &b)
                    .unwrap();
                let mut price = [0.];
                lu.btran(&[p.cost[1]], &mut price);
                assert!(
                    check_solution(&p, &[0.; 2], &price)
                        .unwrap()
                        .acceptable(1e-7)
                );
                // A partial record would leave the other price infeasible.
                ps.postsolve_stack[0] = PostsolveStep::SingletonRow {
                    row: 0,
                    col: 0,
                    old_lower: 0.,
                    old_upper: 1.,
                    coeff: side,
                };
                let mut b = original.clone();
                complete(&p, &ps, &[], &[0.; 2], &[0.], &mut b);
                assert_eq!(b.basic_vars, original.basic_vars);
            }
        }
    }
}
