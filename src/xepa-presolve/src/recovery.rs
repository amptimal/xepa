//! Restore structural and slack basis membership, without depending on
//! a particular simplex implementation. The consumer must refactor and
//! verify the result before accepting an optimal solution.
use crate::{PostsolveStep, PostsolveStep::*, PresolveResult};
use xepa_core::LpProblem;

/// Original-space point and proposed basis membership. The simplex
/// consumer must still refactor and check the basis before returning it.
pub struct RecoveredBasis {
    pub x: Vec<f64>,
    pub activity: Vec<f64>,
    pub basic: Vec<bool>,
}

#[derive(Clone, Copy)]
enum Side {
    Lower,
    Upper,
}

impl Side {
    fn unscale(self, scale: f64) -> Self {
        match self {
            Self::Lower if scale < 0. => Self::Upper,
            Self::Upper if scale < 0. => Self::Lower,
            _ => self,
        }
    }
}

fn interior(v: f64, l: f64, u: f64) -> bool {
    v > l + 1e-8 && v < u - 1e-8
}

impl PostsolveStep {
    /// Restore the source row of a price in the same units and objective
    /// sense as the supplied dual. Call in reverse reduction order, before
    /// choosing pivots for earlier forcing rows. The price remains a hint.
    pub fn restore_row_price(&self, prices: &mut [f64], sense: xepa_core::ObjSense) -> Option<()> {
        match *self {
            IntegerPivot { .. }
            | CliqueFix { .. }
            | CliqueMerge { .. }
            | IntegerRowModified { .. }
            | IntegerParity { .. } => {
                return None;
            }
            RowDifference { row, pivot, scale } => {
                let restored = (-scale).mul_add(*prices.get(row)?, *prices.get(pivot)?);
                if !restored.is_finite() {
                    return None;
                }
                prices[pivot] = restored;
            }
            ParallelRow {
                row_kept,
                row_removed,
                scale,
                lower_from_removed,
                upper_from_removed,
            } => {
                let v = *prices.get(row_kept)?;
                let signed = if sense == xepa_core::ObjSense::Minimize {
                    v
                } else {
                    -v
                };
                if (signed > 0. && lower_from_removed) || (signed < 0. && upper_from_removed) {
                    // A negative scale swaps the sides of the original row.
                    // The source flags already use the kept row's orientation.
                    if !scale.is_finite() || scale == 0. || !(v / scale).is_finite() {
                        return None;
                    }
                    *prices.get_mut(row_removed)? = v / scale;
                    prices[row_kept] = 0.;
                }
            }
            DoubletonEquation {
                row,
                cost_elim,
                coeff_elim,
                ref pivot_column,
                ..
            }
            | Aggregation {
                row,
                cost_elim,
                coeff_elim,
                ref pivot_column,
                ..
            } => {
                // Reverse the cost and matrix transformations together.
                // The eliminated variable is provisionally basic; its
                // reduced cost must therefore be zero in the old system.
                let mut rc = cost_elim;
                for &(i, a) in pivot_column {
                    if i != row {
                        rc = (-a).mul_add(*prices.get(i)?, rc);
                    }
                }
                let value = rc / coeff_elim;
                if !value.is_finite() {
                    return None;
                }
                *prices.get_mut(row)? = value;
            }
            SingletonColumn {
                row, cost_j, coeff, ..
            }
            | FreeColSingleton {
                row, cost_j, coeff, ..
            } => {
                let value = cost_j / coeff;
                if !value.is_finite() {
                    return None;
                }
                *prices.get_mut(row)? = value;
            }
            _ => {}
        }
        Some(())
    }
}

impl PresolveResult {
    /// Lift a standard-form barrier dual into an original-row price hint.
    /// Upper sides precede negated lower sides, then come the variable
    /// bounds. A dropped or substituted row can make this hint inaccurate.
    /// Recompute a basis or enclose the support on the original LP before
    /// using it for a certificate.
    pub fn standard_price_hint(&self, rows: usize, dual: &[f64]) -> Option<Vec<f64>> {
        if self.infeasible || self.unbounded || self.row_mapping.len() != self.reduced.num_rows {
            return None;
        }
        let mut prices = vec![0.; rows];
        for (&row, price) in self
            .row_mapping
            .iter()
            .zip(self.reduced_standard_prices(dual)?)
        {
            *prices.get_mut(row)? += price;
        }
        for step in self.postsolve_stack.iter().rev() {
            step.restore_row_price(&mut prices, xepa_core::ObjSense::Minimize)?;
        }
        prices.iter().all(|v| v.is_finite()).then_some(prices)
    }

    /// Collapse standard-form row sides without reversing substitutions.
    /// These prices correspond to the reduced basis, before uncrushing.
    pub fn reduced_standard_prices(&self, dual: &[f64]) -> Option<Vec<f64>> {
        let mut prices = vec![0.; self.reduced.num_rows];
        let mut sides = dual.iter();
        for (i, price) in prices.iter_mut().enumerate() {
            let lo = self.reduced.row_lower[i];
            let hi = self.reduced.row_upper[i];
            if hi.is_finite() {
                *price += *sides.next()?;
            }
            if lo.is_finite() && (!hi.is_finite() || (hi - lo).abs() >= 1e-15) {
                *price -= *sides.next()?;
            }
        }
        prices.iter().all(|v| v.is_finite()).then_some(prices)
    }

    /// Transfer reduced costs from implied bounds back to binding singleton
    /// rows. Prices remain hints until an original-space KKT check succeeds.
    /// Reverse order matters when several rows have tightened the same side.
    pub fn restore_singleton_prices(&self, p: &LpProblem, x: &[f64], y: &mut [f64]) {
        if self.stats.singleton_rows == 0 || x.len() != p.num_cols || y.len() != p.num_rows {
            return;
        }
        let mut activity = vec![0.; p.num_rows];
        p.a_matrix.matvec(x, &mut activity);
        // Computing each price from its column accounts for costs already
        // transferred to rows which became singletons later. Bound the work
        // on models with many repeated bounds on one very dense column.
        let mut remaining = p.a_matrix.nnz().saturating_mul(2);
        for step in self.postsolve_stack.iter().rev() {
            let SingletonRow {
                row,
                col,
                coeff,
                old_lower,
                old_upper,
            } = *step
            else {
                continue;
            };
            if row >= p.num_rows || col >= p.num_cols || y[row] != 0. || coeff == 0. {
                continue;
            }
            let (rows, values) = p.a_matrix.col_slice(col);
            let Some(left) = remaining.checked_sub(rows.len()) else {
                break;
            };
            remaining = left;
            let reduced = rows
                .iter()
                .zip(values)
                .fold(p.cost[col], |r, (&i, &a)| (-a).mul_add(y[i], r));
            if (reduced > 0. && x[col] <= old_lower + 1e-7)
                || (reduced < 0. && x[col] >= old_upper - 1e-7)
            {
                continue;
            }
            let price = reduced / coeff;
            let active = if price > 0. {
                (activity[row] - p.row_lower[row]).abs()
            } else {
                (activity[row] - p.row_upper[row]).abs()
            };
            if price.is_finite() && active <= 1e-6 {
                y[row] = price;
            }
        }
    }

    /// Candidate original basis for [A I], where the slacks are -Ax.
    /// Reduced basis entries are column indices followed by slack indices.
    pub fn postsolve_basis(
        &self,
        p: &LpProblem,
        reduced: &[f64],
        basis: &[usize],
    ) -> Option<(Vec<f64>, Vec<bool>)> {
        self.postsolve_basis_with_prices(p, reduced, basis, &[])
            .map(|v| (v.x, v.basic))
    }

    /// Reconstruct the same vertex using reduced row prices to disambiguate
    /// an equality formed by intersecting two opposite inequalities.
    /// An empty price vector leaves the choice to the primal activity.
    pub fn postsolve_basis_with_prices(
        &self,
        p: &LpProblem,
        reduced: &[f64],
        basis: &[usize],
        prices: &[f64],
    ) -> Option<RecoveredBasis> {
        let n = p.num_cols;
        let m = p.num_rows;
        if self.infeasible
            || self.unbounded
            || self.reduced.num_rows != self.row_mapping.len()
            || self.reduced.num_cols != reduced.len()
            || (!prices.is_empty() && prices.len() != self.row_mapping.len())
            || reduced.len() != self.col_mapping.len()
            || basis.len() != self.row_mapping.len()
        {
            return None;
        }
        let x = self.postsolve(reduced);
        if x.len() != n || !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut activity = vec![0.; m];
        p.a_matrix.matvec(&x, &mut activity);
        let row_free = |i: usize| interior(activity[i], p.row_lower[i], p.row_upper[i]);
        let mut basic = vec![false; n + m];
        for &j in basis {
            let original = if j < reduced.len() {
                self.col_mapping[j]
            } else {
                n + self.row_mapping.get(j - reduced.len())?
            };
            if std::mem::replace(basic.get_mut(original)?, true) {
                return None;
            }
        }
        let combined = self.combined_columns(&x);
        let mut side = self.binding_sides(reduced, prices, &basic[n..]);
        for step in self.postsolve_stack.iter().rev() {
            match *step {
                // Integer implications need not hold on the LP relaxation.
                BinaryLiteral { .. } => return None,
                ParallelColumns {
                    keep,
                    removed,
                    other,
                    ..
                } => {
                    if basic[keep] && interior(x[removed], other.0, other.1) {
                        basic[keep] = false;
                        basic[removed] = true;
                    }
                }
                // Structural indices do not change. Equality slacks are
                // fixed at zero. The candidate still needs a rank check.
                RowDifference { .. } | FixedVariable { .. } | DominatedColumn { .. } => {}
                EmptyRow { row } | RedundantRow { row } | ForcingRow { row, .. } => {
                    basic[n + row] = true
                }
                ParallelRow {
                    row_removed,
                    row_kept,
                    scale,
                    lower_from_removed,
                    upper_from_removed,
                } => {
                    let transfer = match side[row_kept] {
                        Some(Side::Lower) => lower_from_removed,
                        Some(Side::Upper) => upper_from_removed,
                        // A later reduction may have eliminated this row.
                        None => row_free(row_kept) && !row_free(row_removed),
                    };
                    if !basic[n + row_kept] && transfer {
                        side[row_removed] = side[row_kept].take().map(|which| which.unscale(scale));
                        basic[n + row_kept] = true;
                    } else {
                        basic[n + row_removed] = true;
                    }
                }
                SingletonRow {
                    col,
                    row,
                    old_lower,
                    old_upper,
                    ..
                } => {
                    if !basic[col] && interior(combined[col], old_lower, old_upper) {
                        basic[col] = true;
                    } else {
                        basic[n + row] = true;
                    }
                }
                IntegerPivot { .. }
                | CliqueFix { .. }
                | CliqueMerge { .. }
                | IntegerRowModified { .. }
                | IntegerParity { .. } => return None,
                BoundTightened {
                    col,
                    row,
                    old_lower,
                    old_upper,
                } => {
                    if !basic[col]
                        && basic[n + row]
                        && interior(combined[col], old_lower, old_upper)
                    {
                        basic[n + row] = false;
                        basic[col] = true;
                    }
                }
                DoubletonEquation {
                    col_kept,
                    col_elim,
                    old_lower_kept,
                    old_upper_kept,
                    ..
                } => {
                    // A transferred bound can make the kept variable interior
                    // in its original domain. Pivot on it instead in that case.
                    if !basic[col_kept]
                        && interior(combined[col_kept], old_lower_kept, old_upper_kept)
                    {
                        basic[col_kept] = true;
                    } else {
                        basic[col_elim] = true;
                    }
                }
                Aggregation { col_elim, .. } => basic[col_elim] = true,
                FreeColSingleton { col, .. } | SingletonColumn { col, .. } => basic[col] = true,
            }
        }
        (basic.iter().filter(|&&b| b).count() == m).then_some(RecoveredBasis { x, activity, basic })
    }

    fn binding_sides(&self, reduced: &[f64], prices: &[f64], slacks: &[bool]) -> Vec<Option<Side>> {
        // An intermediate representative can itself be slack in the
        // original LP. Route each binding side through every merge before
        // looking at the original bounds. A negative scale swaps sides.
        use Side::*;
        let mut side = Vec::new();
        if self
            .postsolve_stack
            .iter()
            .any(|s| matches!(s, ParallelRow { .. }))
        {
            side.resize(slacks.len(), None);
            let mut ax = vec![0.; self.reduced.num_rows];
            self.reduced.a_matrix.matvec(reduced, &mut ax);
            for (i, &row) in self.row_mapping.iter().enumerate() {
                if slacks[row] {
                    continue;
                }
                let lo = self.reduced.row_lower[i];
                let hi = self.reduced.row_upper[i];
                let lower = (ax[i] - lo).abs();
                let upper = (hi - ax[i]).abs();
                let price = prices.get(i).copied().unwrap_or(0.);
                let signed = if self.reduced.sense == xepa_core::ObjSense::Minimize {
                    price
                } else {
                    -price
                };
                side[row] = if lo == hi && signed != 0. {
                    Some(if signed > 0. { Lower } else { Upper })
                } else if lower.min(upper) <= 1e-7 {
                    Some(if lower <= upper { Lower } else { Upper })
                } else {
                    None
                };
            }
        }
        side
    }
}

#[cfg(test)]
mod price_tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality, ObjSense};

    #[test]
    fn pivot_prices_reverse_the_active_column_before_earlier_steps() {
        for sense in [xepa_core::ObjSense::Minimize, xepa_core::ObjSense::Maximize] {
            let mut y = [0., 0., 3.];
            let last = Aggregation {
                row: 1,
                col_elim: 1,
                coeff_elim: -2.,
                cost_elim: 5.,
                rhs: 0.,
                lower_elim: -1.,
                upper_elim: 1.,
                row_entries: vec![],
                pivot_column: vec![(1, -2.), (2, 3.)],
            };
            let first = DoubletonEquation {
                row: 0,
                col_elim: 0,
                col_kept: 1,
                coeff_elim: 4.,
                coeff_kept: 2.,
                old_lower_kept: 0.,
                old_upper_kept: 1.,
                rhs: 1.,
                cost_elim: 10.,
                lower_elim: 0.,
                upper_elim: 1.,
                pivot_column: vec![(0, 4.), (1, 3.), (2, -4.)],
            };
            last.restore_row_price(&mut y, sense).unwrap();
            first.restore_row_price(&mut y, sense).unwrap();
            assert_eq!(y, [4., 2., 3.]);
            assert!(first.restore_row_price(&mut y[..2], sense).is_none());
        }
    }

    #[test]
    fn merged_side_crosses_two_negative_scales_and_a_slack_representative() {
        // x <= 2 merges into -2x >= -8, then into x >= b. At x = 2
        // both representatives can be slack in the original problem.
        // With b = 2 the two outer rows form an equality. Only one can
        // carry the price, depending on the objective direction.
        for sense in [xepa_core::ObjSense::Minimize, xepa_core::ObjSense::Maximize] {
            for (b, cost, tight) in [(1., -1., 0), (2., -1., 0), (2., 1., 2)] {
                let sign = if sense == xepa_core::ObjSense::Minimize {
                    1.
                } else {
                    -1.
                };
                let p = LpProblem {
                    name: String::new(),
                    num_rows: 3,
                    num_cols: 1,
                    a_matrix: CscMatrix::from_coo(&[0, 1, 2], &[0; 3], &[1., -2., 1.], 3, 1),
                    row_lower: vec![f64::NEG_INFINITY, -8., b],
                    row_upper: vec![2., f64::INFINITY, f64::INFINITY],
                    col_lower: vec![0.],
                    col_upper: vec![8.],
                    cost: vec![sign * cost],
                    sense,
                    offset: 0.,
                    integrality: vec![Integrality::Continuous],
                    col_names: vec![],
                    row_names: vec![],
                };
                let reduced = LpProblem {
                    num_rows: 1,
                    a_matrix: CscMatrix::from_coo(&[0], &[0], &[1.], 1, 1),
                    row_lower: vec![b],
                    row_upper: vec![2.],
                    ..p.clone()
                };
                let ps = PresolveResult {
                    orig_ncols: 1,
                    reduced,
                    postsolve_stack: vec![
                        ParallelRow {
                            row_removed: 0,
                            row_kept: 1,
                            scale: -0.5,
                            lower_from_removed: true,
                            upper_from_removed: false,
                        },
                        ParallelRow {
                            row_removed: 1,
                            row_kept: 2,
                            scale: -2.,
                            lower_from_removed: false,
                            upper_from_removed: true,
                        },
                    ],
                    stats: Default::default(),
                    col_mapping: vec![0],
                    row_mapping: vec![2],
                    infeasible: false,
                    unbounded: false,
                };
                let r = ps
                    .postsolve_basis_with_prices(&p, &[2.], &[0], &p.cost)
                    .unwrap();
                assert_eq!(r.activity, [2., -4., 2.]);
                let mut expected = [true; 4];
                expected[1 + tight] = false;
                assert_eq!(r.basic, expected);
                if b < 2. {
                    assert_eq!(ps.postsolve_basis(&p, &[2.], &[0]).unwrap().1, expected);
                }
                let slack = ps
                    .postsolve_basis_with_prices(&p, &[2.], &[1], &[0.])
                    .unwrap();
                assert_eq!(slack.basic, [false, true, true, true]);
            }
        }
    }

    #[test]
    fn singleton_prices_respect_row_sign_and_original_bound() {
        // x >= 2, -2y <= -4, z >= 2 (already a column bound).
        let p = LpProblem {
            name: "singletons".into(),
            num_rows: 3,
            num_cols: 3,
            a_matrix: CscMatrix::from_coo(&[0, 1, 2], &[0, 1, 2], &[1., -2., 1.], 3, 3),
            cost: vec![3., 4., 5.],
            col_lower: vec![0., 0., 2.],
            col_upper: vec![6.; 3],
            row_lower: vec![2., f64::NEG_INFINITY, 2.],
            row_upper: vec![f64::INFINITY, -4., f64::INFINITY],
            sense: ObjSense::Minimize,
            offset: 0.,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; 3],
        };
        let ps = crate::Presolver::default().presolve(&p);
        assert!(ps.stats.singleton_rows >= 2);
        let mut y = ps.standard_price_hint(3, &[]).unwrap();
        ps.restore_singleton_prices(&p, &[2.; 3], &mut y);
        assert_eq!(y, [3., -2., 0.]);
        let mut inactive = [0.; 3];
        ps.restore_singleton_prices(&p, &[3.; 3], &mut inactive);
        assert_eq!(inactive, [0.; 3]);
    }
}
