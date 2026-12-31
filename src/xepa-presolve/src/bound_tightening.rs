//! Bound tightening reductions.
//!
//! This module implements:
//! - **Variable fixing**: If `col_lower[j] == col_upper[j]`, fix the variable
//!   at that value, remove the column, and adjust row bounds.
//! - **Implied bounds**: For each row with finite bounds, compute implied bounds
//!   on each variable from the constraint. If tighter than current bounds, update.
//! - **Implied free variables**: If a variable's bounds are never active (implied
//!   by constraints), mark as free.

use crate::{BOUND_TOL, PostsolveStep, PresolveError, PresolveProblem};

/// Fix variables whose lower bound equals their upper bound.
///
/// For each fixed variable x_j = v:
/// 1. Adjust row bounds: for each row i with a_{ij} != 0,
///    row_lower[i] -= a_{ij} * v, row_upper[i] -= a_{ij} * v
/// 2. Adjust objective offset: offset += c_j * v
/// 3. Delete column j
///
/// Returns the number of variables fixed. Returns `Err(Infeasible)` if
/// a fixed variable has lower > upper + tolerance.
pub fn fix_variables(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;

    let mut cursor = crate::worklist::Cursor::default();
    while let Some(j) = cursor.changed(pp)? {
        if pp.col_deleted[j] {
            continue;
        }

        // Substitutions can transfer fractional bounds to integer columns.
        // Round inward before using either endpoint as a fixing.
        if pp.integrality[j] != xepa_core::Integrality::Continuous {
            let (l, u) = (pp.col_lower[j], pp.col_upper[j]);
            pp.col_lower[j] = (l - BOUND_TOL).ceil();
            pp.col_upper[j] = (u + BOUND_TOL).floor();
            if (pp.col_lower[j], pp.col_upper[j]) != (l, u) {
                pp.bounds_changed(j);
            }
        }
        let lo = pp.col_lower[j];
        let hi = pp.col_upper[j];

        // Check for infeasibility.
        if lo > hi + BOUND_TOL {
            return Err(PresolveError::Infeasible);
        }

        // Check if the variable is fixed.
        if (hi - lo).abs() > BOUND_TOL {
            continue;
        }

        let mut fix_val = (lo + hi) * 0.5;
        if pp.integrality[j] != xepa_core::Integrality::Continuous && fix_val.abs() < 1e12 {
            let rounded = fix_val.round();
            if (fix_val - rounded).abs() > 1e-5 {
                return Err(PresolveError::Infeasible);
            }
            fix_val = rounded;
        }

        // Record postsolve step.
        stack.push(PostsolveStep::FixedVariable {
            col: j,
            value: fix_val,
        });

        // Adjust row bounds for all active rows containing this variable.
        let col_entries = pp.active_col_entries(j);
        for (row, aij) in &col_entries {
            let shift = aij * fix_val;
            if pp.row_lower[*row].is_finite() {
                pp.row_lower[*row] -= shift;
            }
            if pp.row_upper[*row].is_finite() {
                pp.row_upper[*row] -= shift;
            }
        }

        // Adjust objective offset.
        pp.obj_offset += pp.cost[j] * fix_val;

        // Delete the column.
        pp.delete_col(j);
        count += 1;
    }

    Ok(count)
}

/// Compute implied bounds on variables from row constraints and tighten
/// variable bounds where possible.
///
/// For a constraint `row_lower[i] <= sum_j a_{ij} x_j <= row_upper[i]`,
/// we can derive implied bounds on each variable x_k by isolating it:
///
///   a_{ik} * x_k = (row activity) - sum_{j!=k} a_{ij} * x_j
///
/// The implied bounds on x_k depend on the signs of the coefficients and
/// the bounds of the other variables.
///
/// Returns the number of bounds tightened.
pub fn tighten_implied_bounds(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut pending = if let Some(dirty) = &mut pp.dirty {
        std::mem::take(&mut dirty.rows)
    } else {
        (0..pp.nrows).collect()
    };
    if crate::parallel::enabled(pp) && pending.len() >= 512 {
        crate::parallel::bucket(pp, &mut pending);
        return crate::parallel::round(pp, stack, pending, true);
    }
    if !pending.is_sorted() {
        pending.sort_unstable();
    }
    crate::parallel::serial(pp, stack, pending)
}

/// Remove redundant constraints (dual reduction).
///
/// A constraint is redundant if its activity range `[min_activity, max_activity]`
/// is entirely within `[row_lower, row_upper]`. This means the constraint can
/// never be violated regardless of variable values (within their bounds), so
/// it can be safely removed.
///
/// This is typically the #1 most impactful presolve reduction for LP problems.
///
/// Returns the number of redundant rows removed.
pub fn remove_redundant_rows(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    if crate::parallel::enabled(pp) {
        let mut ids: Vec<_> = (0..pp.nrows)
            .filter(|&i| !pp.row_deleted[i] && pp.activities.get(i).is_none_or(|v| v.0.is_nan()))
            .collect();
        if ids.is_empty() {
            return Ok(0);
        }
        crate::parallel::bucket(pp, &mut ids);
        return crate::parallel::round(pp, stack, ids, false);
    }
    let mut count = 0;

    for i in 0..pp.nrows {
        pp.check_time(i)?;
        if pp.row_deleted[i] {
            continue;
        }

        if pp.row_nnz(i) == 0 {
            continue; // Empty rows handled elsewhere.
        }

        let row_lo = pp.row_lower[i];
        let row_hi = pp.row_upper[i];

        // If the row has no finite bound, it's trivially satisfied.
        // (This shouldn't happen in practice for well-formed LPs, but handle it.)
        if !row_lo.is_finite() && !row_hi.is_finite() {
            stack.push(PostsolveStep::RedundantRow { row: i });
            pp.delete_row(i);
            count += 1;
            continue;
        }

        let (min_activity, max_activity) = pp.activity(i);
        let lower_ok = !row_lo.is_finite() || min_activity >= row_lo;
        let upper_ok = !row_hi.is_finite() || max_activity <= row_hi;
        if lower_ok && upper_ok {
            stack.push(PostsolveStep::RedundantRow { row: i });
            pp.delete_row(i);
            count += 1;
        }
    }

    Ok(count)
}

/// Detect forcing rows and fix all variables in them.
///
/// A **forcing row** occurs when the activity of a row is forced to exactly
/// match one of its bounds, meaning every variable must be at its bound that
/// contributes to that extreme activity.
///
/// For row i with `row_lower[i] <= sum a_ij x_j <= row_upper[i]`:
///
/// An outward lower bound reaching the row upper bound forces every
/// variable to its minimum contribution, and conversely at the lower bound.
/// A feasibility tolerance must never turn a near equality into a fixing.
///
/// Returns the number of forcing rows detected.
pub fn forcing_rows(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    // A fixing can expose another forcing row anywhere in the matrix.
    // Scan once in row order, then drain just the affected predecessors.
    // Pending bits coalesce rows incident to several fixed columns.
    let mut pending = crate::worklist::IndexSet::new(pp.nrows);
    let mut count = 0;
    let mut scan = 0;
    let mut visits = 0;
    loop {
        let i = if scan < pp.nrows {
            scan += 1;
            scan - 1
        } else if let Some(i) = pending.next(0) {
            pending.set(i, false);
            i
        } else {
            break;
        };
        pp.check_time(visits)?;
        visits += 1;
        if pp.row_deleted[i] {
            continue;
        }

        if pp.row_nnz(i) == 0 {
            continue;
        }

        let row_lo = pp.row_lower[i];
        let row_hi = pp.row_upper[i];

        // Need at least one finite bound.
        if !row_lo.is_finite() && !row_hi.is_finite() {
            continue;
        }

        let (min_activity, max_activity) = pp.activity(i);
        // Even light presolve must reject contradictions before fixing.
        if min_activity > row_hi + BOUND_TOL || max_activity < row_lo - BOUND_TOL {
            return Err(PresolveError::Infeasible);
        }
        let at_min = min_activity.is_finite() && min_activity >= row_hi;
        let at_max = max_activity.is_finite() && max_activity <= row_lo;
        if at_min || at_max {
            let mut fixed_vars = Vec::new();
            for (col, aij) in pp.row_iter(i) {
                let fix_val = if (aij > 0.0) == at_min {
                    pp.col_lower[col]
                } else {
                    pp.col_upper[col]
                };
                if !fix_val.is_finite() {
                    continue; // shouldn't happen given all_bounded check
                }
                fixed_vars.push((col, fix_val));
            }

            stack.push(PostsolveStep::ForcingRow {
                row: i,
                fixed_vars: fixed_vars.clone(),
            });

            // Fix each variable and adjust row bounds.
            for &(col, fix_val) in &fixed_vars {
                stack.push(PostsolveStep::FixedVariable {
                    col,
                    value: fix_val,
                });

                // Adjust all rows containing this column.
                let col_rows = pp.active_col_entries(col);
                for (r, a_rc) in col_rows {
                    if r == i {
                        continue;
                    }
                    if r < scan {
                        pending.set(r, true);
                    }
                    let shift = a_rc * fix_val;
                    if pp.row_lower[r].is_finite() {
                        pp.row_lower[r] -= shift;
                    }
                    if pp.row_upper[r].is_finite() {
                        pp.row_upper[r] -= shift;
                    }
                }

                pp.obj_offset += pp.cost[col] * fix_val;
                pp.delete_col(col);
            }

            pp.delete_row(i);
            count += 1;
            continue;
        }
    }

    Ok(count)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PresolveProblem;
    use crate::tests::make_lp;

    #[test]
    fn small_coefficient_with_wide_domain_is_not_a_zero() {
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1e-12), (0, 1, 1.)],
            vec![0.; 2],
            vec![0.; 2],
            vec![1e12, 1.],
            vec![f64::NEG_INFINITY],
            vec![1.],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut log = Vec::new();
        assert_eq!(pp.row_nnz(0), 2);
        assert_eq!(pp.col_nnz(0), 1);
        assert_eq!(remove_redundant_rows(&mut pp, &mut log).unwrap(), 0);
        assert_eq!(tighten_implied_bounds(&mut pp, &mut log).unwrap(), 0);
        assert_eq!(pp.col_upper, [1e12, 1.]);
    }

    #[test]
    fn cancellation_does_not_drop_a_required_unit() {
        // (2^53 + 1) - 2^53 rounds to zero with naive accumulation.
        let b = 2_f64.powi(53);
        let lp = make_lp(
            1,
            4,
            &[(0, 0, b), (0, 1, 1.), (0, 2, -b), (0, 3, 1.)],
            vec![0.; 4],
            vec![1., 1., 1., 0.],
            vec![1., 1., 1., 1.],
            vec![1.],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut log = Vec::new();
        tighten_implied_bounds(&mut pp, &mut log).unwrap();
        assert_eq!(pp.col_lower[3], 0.);
        assert_eq!(forcing_rows(&mut pp, &mut log).unwrap(), 0);
    }

    #[test]
    fn test_fix_single_variable() {
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![3.0, 2.0],
            vec![5.0, 0.0], // x0 fixed at 5
            vec![5.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![20.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = fix_variables(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.col_deleted[0]);
        assert!(!pp.col_deleted[1]);
        // Row upper should be adjusted: 20 - 1*5 = 15
        assert!((pp.row_upper[0] - 15.0).abs() < BOUND_TOL);
        // Objective offset should include 3*5 = 15
        assert!((pp.obj_offset - 15.0).abs() < BOUND_TOL);
    }

    #[test]
    fn test_fix_infeasible_bounds() {
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 1.0)],
            vec![1.0],
            vec![10.0], // lower > upper
            vec![5.0],
            vec![f64::NEG_INFINITY],
            vec![100.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let result = fix_variables(&mut pp, &mut stack);
        assert!(result.is_err());
    }

    #[test]
    fn test_implied_bound_tightening() {
        // x0 + x1 <= 10
        // x0 in [0, 100], x1 in [0, 100]
        // => implied: x0 <= 10 - 0 = 10, x1 <= 10 - 0 = 10
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![100.0, 100.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = tighten_implied_bounds(&mut pp, &mut stack).unwrap();
        assert!(n >= 2, "expected at least 2 bounds tightened, got {n}");
        assert!((pp.col_upper[0] - 10.0).abs() < BOUND_TOL);
        assert!((pp.col_upper[1] - 10.0).abs() < BOUND_TOL);
    }

    #[test]
    fn test_implied_bound_negative_coeff() {
        // -x0 + x1 <= 5
        // x0 in [0, 100], x1 in [0, 100]
        // => min activity = -100 + 0 = -100
        // For x1: x1 <= 5 - (-100) = 105? No, that's worse.
        // Actually: partial min for x1 = -x0 at max = -0 = 0
        //   wait, min of -x0 for x0 in [0,100] is -100 (when x0=100)
        // partial_min excluding x1 = min(-x0) = -100
        // x1 <= 5 - (-100) = 105 (not tighter than 100)
        //
        // For x0: partial_min excluding x0 = min(x1) = 0
        // -x0 <= 5 - 0 = 5 => x0 >= -5 (not tighter than 0)
        //
        // Use a >= constraint instead:
        // -x0 + x1 >= 3
        // partial_max excluding x1 = max(-x0) = 0 (when x0=0)
        // x1 >= 3 - 0 = 3 (tighter than 0!)
        let lp = make_lp(
            1,
            2,
            &[(0, 0, -1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![100.0, 100.0],
            vec![3.0], // >= 3
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = tighten_implied_bounds(&mut pp, &mut stack).unwrap();
        assert!(n >= 1, "expected at least 1 bound tightened, got {n}");
        // x1 should have lower bound tightened to 3
        assert!(
            pp.col_lower[1] >= 3.0 - BOUND_TOL,
            "expected x1 lower >= 3, got {}",
            pp.col_lower[1]
        );
    }

    #[test]
    fn test_implied_bound_detects_infeasibility() {
        // x0 + x1 >= 20
        // x0 in [0, 5], x1 in [0, 5]
        // max activity = 5 + 5 = 10 < 20 => infeasible
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![20.0],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let result = tighten_implied_bounds(&mut pp, &mut stack);
        assert!(result.is_err());
    }

    #[test]
    fn test_no_tightening_needed() {
        // x0 + x1 <= 10
        // x0 in [0, 5], x1 in [0, 5]
        // implied: x0 <= 10, x1 <= 10 (not tighter than 5)
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = tighten_implied_bounds(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0, "expected no tightening, got {n}");
    }

    // -----------------------------------------------------------------------
    // Redundant row removal tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_redundant_row_basic() {
        // x0 + x1 <= 100
        // x0 in [0, 5], x1 in [0, 5]
        // max activity = 5 + 5 = 10 <= 100 => row is redundant
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![f64::NEG_INFINITY],
            vec![100.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1, "expected 1 redundant row removed, got {n}");
        assert!(pp.row_deleted[0]);
    }

    #[test]
    fn test_redundant_row_both_bounds() {
        // -10 <= x0 + x1 <= 100
        // x0 in [0, 5], x1 in [0, 5]
        // min activity = 0, max activity = 10
        // [0, 10] ⊆ [-10, 100] => redundant
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![-10.0],
            vec![100.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
    }

    #[test]
    fn test_non_redundant_row() {
        // x0 + x1 <= 3
        // x0 in [0, 5], x1 in [0, 5]
        // max activity = 10 > 3 => NOT redundant
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![f64::NEG_INFINITY],
            vec![3.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0, "expected no redundant rows, got {n}");
    }

    #[test]
    fn test_redundant_row_ge_constraint() {
        // x0 + x1 >= -5
        // x0 in [0, 10], x1 in [0, 10]
        // min activity = 0 >= -5 => redundant
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![-5.0],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
    }

    #[test]
    fn test_redundant_row_negative_coeffs() {
        // -x0 - x1 >= -100
        // x0 in [0, 5], x1 in [0, 5]
        // min activity of (-x0 - x1) = -5 - 5 = -10
        // -10 >= -100 => redundant
        let lp = make_lp(
            1,
            2,
            &[(0, 0, -1.0), (0, 1, -1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![-100.0],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
    }

    #[test]
    fn test_redundant_row_unbounded_var_not_redundant() {
        // x0 + x1 <= 10
        // x0 in [0, inf), x1 in [0, inf)
        // max activity = +inf => NOT redundant
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn test_redundant_row_free_bounds() {
        // x0 + x1, no finite row bounds [-inf, inf]
        // Always redundant since any activity is in [-inf, inf]
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
    }

    #[test]
    fn test_redundant_row_multiple_rows() {
        // Row 0: x0 + x1 <= 100  (redundant, max act = 10)
        // Row 1: x0 + x1 <= 3    (NOT redundant, max act = 10 > 3)
        // x0 in [0, 5], x1 in [0, 5]
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![100.0, 3.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_redundant_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.row_deleted[0]);
        assert!(!pp.row_deleted[1]);
    }

    // -----------------------------------------------------------------------
    // Forcing row tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_forcing_row_upper_bound() {
        // x0 + x1 >= 5, x0 in [0, 3], x1 in [0, 2]
        // max_activity = 3 + 2 = 5, row_lower = 5
        // max_activity <= row_lower + tol → forcing at max!
        // x0 → 3, x1 → 2
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![3.0, 2.0],
            vec![5.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, 10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = forcing_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1, "expected 1 forcing row, got {n}");
        assert!(pp.row_deleted[0]);
        assert!(pp.col_deleted[0]);
        assert!(pp.col_deleted[1]);
    }

    #[test]
    fn test_forcing_row_min_bound() {
        // x0 + x1 <= 0
        // x0 in [0, 5], x1 in [0, 5]
        // min_activity = 0 + 0 = 0, row_upper = 0
        // min_activity >= row_upper - tol → forcing at min
        // x0 → 0, x1 → 0
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![f64::NEG_INFINITY],
            vec![0.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = forcing_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.row_deleted[0]);
        assert!(pp.col_deleted[0]);
        assert!(pp.col_deleted[1]);
    }

    #[test]
    fn test_forcing_row_negative_coeffs() {
        // -x0 - x1 >= -5
        // x0 in [0, 3], x1 in [0, 2]
        // max_activity of (-x0 - x1) = 0 + 0 = 0 (when x0=0, x1=0)
        // min_activity of (-x0 - x1) = -3 - 2 = -5
        // max_activity = 0, row_lower = -5
        // max_activity <= row_lower + tol? 0 <= -5? No.
        // min_activity = -5, row_upper = +inf (not finite). Skip.
        // Actually: row_lo=-5, row_hi=+inf
        // min_activity = -5, row_hi=+inf → min_activity >= row_hi? No.
        // max_activity = 0, row_lo = -5 → max_activity <= row_lo + tol? 0 <= -5? No.
        // Not forcing. Need a tighter case.
        //
        // -x0 - x1 >= -5, x0 in [0, 3], x1 in [0, 2]
        // max(-x0 - x1) = 0 (x0=0, x1=0). row_lo = -5.
        // NOT forcing at max (0 <= -5 is false).
        //
        // Try: -x0 - x1 <= -5
        // min(-x0-x1) = -3 - 2 = -5, row_hi = -5
        // min_activity >= row_hi - tol → -5 >= -5 → YES, forcing at min
        // min at min bound: for -x0 (a<0), min contrib when x0=3 (upper bound)
        // for -x1 (a<0), min contrib when x1=2 (upper bound)
        // So x0=3, x1=2
        let lp = make_lp(
            1,
            2,
            &[(0, 0, -1.0), (0, 1, -1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![3.0, 2.0],
            vec![f64::NEG_INFINITY],
            vec![-5.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = forcing_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.col_deleted[0]);
        assert!(pp.col_deleted[1]);
    }

    #[test]
    fn test_not_forcing_row() {
        // x0 + x1 <= 10
        // x0 in [0, 5], x1 in [0, 5]
        // min_activity = 0, max_activity = 10
        // min_activity >= row_hi? 0 >= 10? No.
        // max_activity <= row_lo? row_lo = -inf. No.
        // Not forcing.
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = forcing_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0);
    }
}
