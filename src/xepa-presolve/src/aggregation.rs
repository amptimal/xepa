//! Row/column aggregation reductions.
//!
//! This module implements:
//! - **Empty row removal**: Rows with no nonzeros that are feasible.
//! - **Singleton row removal**: Rows with exactly 1 nonzero -- derive a bound
//!   on the variable and remove the row.
//! - **Doubleton equation substitution**: Equality rows with exactly 2 nonzeros --
//!   substitute one variable out.
//! - **Free column singleton**: A column that appears in exactly one constraint
//!   and has no finite bounds -- the constraint determines the dual value and
//!   the column can be removed.

use crate::{BOUND_TOL, FEAS_TOL, PostsolveStep, PresolveError, PresolveProblem};

/// Remove rows that have no active nonzero entries.
///
/// An empty row `row_lower[i] <= 0 <= row_upper[i]` is redundant and can
/// be removed. If `0 < row_lower[i]` or `0 > row_upper[i]`, the problem
/// is infeasible.
///
/// Returns the number of rows removed.
pub fn remove_empty_rows(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;

    let mut cursor = crate::worklist::Cursor::default();
    while let Some(i) = cursor.row(pp, 0)? {
        // Row has no active nonzeros. Check feasibility: 0 must be in
        // [row_lower, row_upper].
        let lo = pp.row_lower[i];
        let hi = pp.row_upper[i];

        if lo > FEAS_TOL || hi < -FEAS_TOL {
            // 0 is not in [lo, hi] -- infeasible.
            return Err(PresolveError::Infeasible);
        }

        stack.push(PostsolveStep::EmptyRow { row: i });
        pp.delete_row(i);
        count += 1;
    }

    Ok(count)
}

/// Remove singleton rows (rows with exactly one nonzero entry).
///
/// A singleton row `row_lower[i] <= a_{ij} * x_j <= row_upper[i]` directly
/// implies bounds on `x_j`:
///
/// If `a_{ij} > 0`:
///   - `x_j >= row_lower[i] / a_{ij}` (if row_lower finite)
///   - `x_j <= row_upper[i] / a_{ij}` (if row_upper finite)
///
/// If `a_{ij} < 0`:
///   - `x_j <= row_lower[i] / a_{ij}` (if row_lower finite)
///   - `x_j >= row_upper[i] / a_{ij}` (if row_upper finite)
///
/// Returns the number of rows removed.
pub fn remove_singleton_rows(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;

    let mut cursor = crate::worklist::Cursor::default();
    while let Some(i) = cursor.row(pp, 1)? {
        let (col, aij) = pp.row_iter(i).next().unwrap();
        if aij.abs() < FEAS_TOL {
            continue;
        }

        let row_lo = pp.row_lower[i];
        let row_hi = pp.row_upper[i];

        let is_int = pp.integrality[col] != xepa_core::Integrality::Continuous;
        let (old_lower, old_upper) = (pp.col_lower[col], pp.col_upper[col]);
        // Derive implied bounds on x_col (snapping inward safely for integer variables).
        if aij > 0.0 {
            if row_lo.is_finite() {
                let mut implied_lo = row_lo / aij;
                if is_int && implied_lo.abs() < 1e12 {
                    implied_lo = (implied_lo - 1e-6).ceil();
                }
                if implied_lo > pp.col_lower[col] + BOUND_TOL {
                    pp.col_lower[col] = implied_lo;
                }
            }
            if row_hi.is_finite() {
                let mut implied_hi = row_hi / aij;
                if is_int && implied_hi.abs() < 1e12 {
                    implied_hi = (implied_hi + 1e-6).floor();
                }
                if implied_hi < pp.col_upper[col] - BOUND_TOL {
                    pp.col_upper[col] = implied_hi;
                }
            }
        } else {
            // aij < 0: division flips inequality
            if row_lo.is_finite() {
                let mut implied_hi = row_lo / aij;
                if is_int && implied_hi.abs() < 1e12 {
                    implied_hi = (implied_hi + 1e-6).floor();
                }
                if implied_hi < pp.col_upper[col] - BOUND_TOL {
                    pp.col_upper[col] = implied_hi;
                }
            }
            if row_hi.is_finite() {
                let mut implied_lo = row_hi / aij;
                if is_int && implied_lo.abs() < 1e12 {
                    implied_lo = (implied_lo - 1e-6).ceil();
                }
                if implied_lo > pp.col_lower[col] + BOUND_TOL {
                    pp.col_lower[col] = implied_lo;
                }
            }
        }

        // Check for infeasibility.
        if pp.col_lower[col] > pp.col_upper[col] + BOUND_TOL {
            return Err(PresolveError::Infeasible);
        }

        if (old_lower, old_upper) != (pp.col_lower[col], pp.col_upper[col]) {
            pp.bounds_changed(col);
        }
        stack.push(PostsolveStep::SingletonRow {
            old_lower,
            old_upper,
            row: i,
            col,
            coeff: aij,
        });

        pp.delete_row(i);
        count += 1;
    }

    Ok(count)
}

/// Remove doubleton equality constraints by variable substitution.
///
/// For an equality row `a1 * x1 + a2 * x2 = rhs`:
/// - Solve for x1: `x1 = (rhs - a2 * x2) / a1`
/// - Substitute x1 out of the problem: update cost, update all other
///   rows containing x1, update bounds
/// - Delete the equality row and column x1
///
/// We prefer to eliminate the variable with fewer constraint appearances
/// to minimize fill-in.
///
/// Returns the number of doubleton equations processed.
pub fn remove_doubleton_equations(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;

    let mut cursor = crate::worklist::Cursor::default();
    while let Some(i) = cursor.row(pp, 2)? {
        // Check if this is an equality row.
        let lo = pp.row_lower[i];
        let hi = pp.row_upper[i];
        if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > BOUND_TOL {
            continue;
        }
        let rhs = (lo + hi) * 0.5;

        let active = pp.active_row_entries(i);
        let (col1, a1) = active[0];
        let (col2, a2) = active[1];

        if a1.abs() < FEAS_TOL || a2.abs() < FEAS_TOL {
            continue;
        }

        // Choose which variable to eliminate while strictly preserving integrality:
        // - Always prefer eliminating a Continuous variable.
        // - If both variables are integer, only allow exact 1-to-1 copy/complement
        //   substitutions (|a1| == |a2| and rhs/a1 integer) so x_elim stays integer.
        let cont1 = pp.integrality[col1] == xepa_core::Integrality::Continuous;
        let cont2 = pp.integrality[col2] == xepa_core::Integrality::Continuous;
        let (col_elim, coeff_elim, col_kept, coeff_kept) = match (cont1, cont2) {
            (true, false) => (col1, a1, col2, a2),
            (false, true) => (col2, a2, col1, a1),
            (true, true) => {
                if pp.col_nnz(col1) <= pp.col_nnz(col2) {
                    (col1, a1, col2, a2)
                } else {
                    (col2, a2, col1, a1)
                }
            }
            (false, false) => {
                let same_mag =
                    (a1.abs() - a2.abs()).abs() <= 1e-12 * a1.abs().max(a2.abs()).max(1.0);
                let k = rhs / a1;
                if !same_mag || !k.is_finite() || (k - k.round()).abs() > 1e-9 {
                    continue;
                }
                if pp.col_nnz(col1) <= pp.col_nnz(col2) {
                    (col1, a1, col2, a2)
                } else {
                    (col2, a2, col1, a1)
                }
            }
        };

        // Reject a small pivot before it amplifies the eliminated column.
        if coeff_elim.abs() < 0.01 * coeff_kept.abs() {
            continue;
        }

        // Check that the substitution produces valid bounds on the kept variable.
        // x_elim = (rhs - coeff_kept * x_kept) / coeff_elim
        // For x_elim to be in [lo_elim, hi_elim], we need x_kept in a valid range.
        let lo_elim = pp.col_lower[col_elim];
        let hi_elim = pp.col_upper[col_elim];

        // Compute the implied bounds on x_kept from x_elim bounds.
        // coeff_elim * x_elim = rhs - coeff_kept * x_kept
        // x_elim = (rhs - coeff_kept * x_kept) / coeff_elim
        //
        // If coeff_kept / coeff_elim > 0 (same sign), then increasing x_kept
        // decreases x_elim, so:
        //   lo_elim <= (rhs - coeff_kept * x_kept) / coeff_elim
        //   => x_kept <= (rhs - coeff_elim * lo_elim) / coeff_kept
        //   => x_kept >= (rhs - coeff_elim * hi_elim) / coeff_kept
        //
        // If coeff_kept / coeff_elim < 0, the direction flips.

        let ratio = coeff_kept / coeff_elim;

        let mut new_lo_kept = pp.col_lower[col_kept];
        let mut new_hi_kept = pp.col_upper[col_kept];

        if ratio > 0.0 {
            // x_kept <= (rhs - coeff_elim * lo_elim) / coeff_kept
            if lo_elim.is_finite() {
                let ub = (rhs - coeff_elim * lo_elim) / coeff_kept;
                if ub < new_hi_kept - BOUND_TOL {
                    new_hi_kept = ub;
                }
            }
            // x_kept >= (rhs - coeff_elim * hi_elim) / coeff_kept
            if hi_elim.is_finite() {
                let lb = (rhs - coeff_elim * hi_elim) / coeff_kept;
                if lb > new_lo_kept + BOUND_TOL {
                    new_lo_kept = lb;
                }
            }
        } else {
            // ratio < 0
            if hi_elim.is_finite() {
                let ub = (rhs - coeff_elim * hi_elim) / coeff_kept;
                if ub < new_hi_kept - BOUND_TOL {
                    new_hi_kept = ub;
                }
            }
            if lo_elim.is_finite() {
                let lb = (rhs - coeff_elim * lo_elim) / coeff_kept;
                if lb > new_lo_kept + BOUND_TOL {
                    new_lo_kept = lb;
                }
            }
        }

        if pp.integrality[col_kept] != xepa_core::Integrality::Continuous {
            new_lo_kept = (new_lo_kept - 1e-7).ceil().max(pp.col_lower[col_kept]);
            new_hi_kept = (new_hi_kept + 1e-7).floor().min(pp.col_upper[col_kept]);
        }
        if new_lo_kept > new_hi_kept + BOUND_TOL {
            return Err(PresolveError::Infeasible);
        }

        // Record postsolve.
        let elim_rows = pp.active_col_entries(col_elim);
        let old_lower_kept = pp.col_lower[col_kept];
        let old_upper_kept = pp.col_upper[col_kept];

        // Update bounds on kept variable.
        pp.col_lower[col_kept] = new_lo_kept;
        pp.col_upper[col_kept] = new_hi_kept;
        pp.bounds_changed(col_kept);

        // Update cost: c_kept += c_elim * (-coeff_kept / coeff_elim)
        // Because x_elim = (rhs - coeff_kept * x_kept) / coeff_elim
        // obj contribution: c_elim * x_elim = c_elim * rhs / coeff_elim
        //                   - c_elim * coeff_kept / coeff_elim * x_kept
        pp.obj_offset += pp.cost[col_elim] * rhs / coeff_elim;
        pp.cost[col_kept] -= pp.cost[col_elim] * coeff_kept / coeff_elim;

        // Substitute x_elim out of all other rows.
        // For each row r != i that contains x_elim with coefficient a_re:
        //   x_elim = (rhs - coeff_kept * x_kept) / coeff_elim
        //   a_re * x_elim = a_re * rhs / coeff_elim - a_re * coeff_kept / coeff_elim * x_kept
        //
        // So: row r gets x_kept coefficient updated by -a_re * coeff_kept / coeff_elim
        //     row r bounds adjusted by -a_re * rhs / coeff_elim

        for &(row, a_re) in &elim_rows {
            if row == i {
                continue;
            }
            if pp.row_deleted[row] {
                continue;
            }

            let shift = a_re * rhs / coeff_elim;
            if pp.row_lower[row].is_finite() {
                pp.row_lower[row] -= shift;
            }
            if pp.row_upper[row].is_finite() {
                pp.row_upper[row] -= shift;
            }

            // Update or add coefficient for col_kept in this row.
            let added_coeff = -a_re * coeff_kept / coeff_elim;
            let mut found = false;

            // Search for existing entry for col_kept in this row.
            let mut cancel_eidx = None;
            for &eidx in &pp.row_entries[row] {
                if pp.entries[eidx].col == col_kept && !pp.col_deleted[col_kept] {
                    let old_val = pp.entries[eidx].val;
                    let raw = old_val + added_coeff;
                    let bounded = pp.col_lower[col_kept].is_finite()
                        && pp.col_upper[col_kept].is_finite()
                        && (pp.col_upper[col_kept] - pp.col_lower[col_kept]) <= 1e6;
                    let new_val =
                        if bounded && raw.abs() <= 1e-14 * old_val.abs().max(added_coeff.abs()) {
                            0.0
                        } else {
                            raw
                        };
                    pp.update_entry_val(eidx, new_val);
                    if new_val == 0. {
                        cancel_eidx = Some(eidx);
                    }
                    found = true;
                    break;
                }
            }
            if let Some(eidx) = cancel_eidx {
                pp.remove_entry_from_indices(eidx);
            }

            if !found && added_coeff != 0. {
                // Add a new entry.
                pp.add_entry(row, col_kept, added_coeff);
            }
        }

        stack.push(PostsolveStep::DoubletonEquation {
            old_lower_kept,
            old_upper_kept,
            row: i,
            col_elim,
            pivot_column: elim_rows,
            col_kept,
            coeff_elim,
            coeff_kept,
            rhs,
            cost_elim: pp.cost[col_elim],
            lower_elim: lo_elim,
            upper_elim: hi_elim,
        });
        // Delete the equality row and the eliminated column.
        pp.delete_row(i);
        pp.delete_col(col_elim);
        count += 1;
    }

    Ok(count)
}

// Substituting a singleton gives a linear objective in the row activity.
// Keep the same endpoint for the objective offset and the primal reconstruction.
fn singleton_activity(pp: &PresolveProblem, row: usize, slope: f64) -> f64 {
    let (lo, hi) = (pp.row_lower[row], pp.row_upper[row]);
    if slope == 0.0 {
        return lo.max(0.0).min(hi);
    }
    if (slope > 0.0) == (pp.obj_sense == xepa_core::ObjSense::Minimize) {
        lo
    } else {
        hi
    }
}

/// Remove free column singletons.
///
/// A "free column singleton" is a variable x_j that:
/// 1. Has no finite bounds (or very wide bounds)
/// 2. Appears in exactly one constraint row
///
/// If the variable has a cost coefficient, the constraint determines the
/// dual value. If the cost is zero, the variable can be used to satisfy
/// the constraint, making the constraint redundant.
///
/// For minimization with cost c_j and coefficient a_{ij} in row i:
/// - If c_j == 0: x_j can be set to make the row slack. Remove both.
/// - If c_j != 0 and the variable is free (no bounds): the constraint
///   determines the dual. We can remove both row and column.
///
/// Returns the number of free column singletons removed.
pub fn remove_free_col_singletons(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;

    let mut cursor = crate::worklist::Cursor::default();
    while let Some(j) = cursor.singleton(pp)? {
        let (row, aij) = pp.col_iter(j).next().unwrap();
        if aij.abs() < FEAS_TOL {
            continue;
        }

        // Variable must be free (no finite bounds).
        let lo = pp.col_lower[j];
        let hi = pp.col_upper[j];
        if lo.is_finite() || hi.is_finite() {
            continue;
        }

        if pp.integrality[j] != xepa_core::Integrality::Continuous {
            continue;
        }
        let cost_j = pp.cost[j];
        let slope = cost_j / aij;
        let rhs = singleton_activity(pp, row, slope);
        if !rhs.is_finite() {
            return Err(PresolveError::Unbounded);
        }
        let mut row_entries = pp.active_row_entries(row);
        row_entries.retain(|&(k, _)| k != j);
        for &(k, a_ik) in &row_entries {
            pp.cost[k] -= a_ik * slope;
        }
        pp.obj_offset += slope * rhs;
        stack.push(PostsolveStep::FreeColSingleton {
            col: j,
            row,
            coeff: aij,
            cost_j,
            rhs,
            row_entries,
        });

        pp.delete_col(j);
        pp.delete_row(row);
        count += 1;
    }

    Ok(count)
}

// A lower estimate of the row's activity span W. Excluding a singleton
// with contribution width w leaves an implied interval of width at least
// (W - w) / |a_ij|. If W > 3w (including a tolerance margin), that interval
// cannot fit inside its bounds. Keep the ordinary infeasibility check
// whenever the activity range might miss the row.
fn activity_span(pp: &PresolveProblem, row: usize) -> f64 {
    let mut min = 0f64;
    let mut max = 0f64;
    for (j, v) in pp.active_row_entries(row) {
        let (lo, hi) = (pp.col_lower[j], pp.col_upper[j]);
        if lo > hi || !v.is_finite() {
            return 0.;
        }
        let (l, h) = if v > 0. { (lo, hi) } else { (hi, lo) };
        min = v.mul_add(l, min).next_up();
        max = v.mul_add(h, max).next_down();
    }
    if min < pp.row_upper[row] && max > pp.row_lower[row] {
        (max - min).next_down()
    } else {
        0.
    }
}

/// Remove general singleton columns (columns that appear in exactly one row).
///
/// This handles three cases:
///
/// **Case A — Implied-free substitution** (most impactful):
/// If the row's other variables imply bounds on x_j that are within its
/// explicit bounds, x_j is "implied free" and can be substituted out just
/// like a free column singleton. Both the row and column are removed.
///
/// **Case B — Dual fixing**:
/// If x_j is not implied free but the reduced cost can be shown to have a
/// definite sign, fix x_j at the appropriate bound.
///
/// **Case C — Row bound tightening**:
/// If neither Case A nor B applies, tighten the row bounds by accounting
/// for x_j's range, which can cascade to create more singletons.
///
/// Returns `(removed, implied_free)` where `removed` is total singleton cols
/// handled and `implied_free` is the count of implied-free substitutions.
pub fn remove_singleton_columns(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<(usize, usize), PresolveError> {
    let mut spans = std::collections::HashMap::new();
    let mut removed = 0;
    let mut implied_free = 0;

    let mut cursor = crate::worklist::Cursor::default();
    while let Some(j) = cursor.singleton(pp)? {
        let (row, aij) = pp.col_iter(j).next().unwrap();
        if aij.abs() < FEAS_TOL {
            continue;
        }

        let col_lo = pp.col_lower[j];
        let col_hi = pp.col_upper[j];

        // Skip truly free columns — handled by remove_free_col_singletons.
        if !col_lo.is_finite() && !col_hi.is_finite() {
            continue;
        }

        let row_lo = pp.row_lower[row];
        let row_hi = pp.row_upper[row];

        // For long two-sided rows, rule out implied freedom in O(1)
        // after a single scan. This pass can only delete such a row,
        // never fix a variable in it and leave the row active.
        if col_lo.is_finite()
            && col_hi.is_finite()
            && row_lo.is_finite()
            && row_hi.is_finite()
            && pp.row_entries[row].len() >= 256
        {
            let span = *spans.entry(row).or_insert_with(|| activity_span(pp, row));
            let width = (col_hi - col_lo).next_up() + 32. * BOUND_TOL;
            if span > 3. * (aij.abs() * width).next_up() {
                continue;
            }
        }

        // Compute implied bounds on x_j from the row's other variables.
        // Compute activity bounds for all other variables in this row.
        let mut other_min = 0.0f64;
        let mut other_max = 0.0f64;
        let mut other_min_inf = false;
        let mut other_max_inf = false;

        for (col_k, a_ik) in pp.row_iter(row) {
            if col_k == j {
                continue;
            }
            let lo_k = pp.col_lower[col_k];
            let hi_k = pp.col_upper[col_k];

            // Min contribution of a_ik * x_k
            if a_ik > 0.0 {
                if PresolveProblem::is_neg_inf(lo_k) {
                    other_min_inf = true;
                } else {
                    other_min += a_ik * lo_k;
                }
            } else {
                if PresolveProblem::is_inf(hi_k) {
                    other_min_inf = true;
                } else {
                    other_min += a_ik * hi_k;
                }
            }

            // Max contribution of a_ik * x_k
            if a_ik > 0.0 {
                if PresolveProblem::is_inf(hi_k) {
                    other_max_inf = true;
                } else {
                    other_max += a_ik * hi_k;
                }
            } else {
                if PresolveProblem::is_neg_inf(lo_k) {
                    other_max_inf = true;
                } else {
                    other_max += a_ik * lo_k;
                }
            }
        }

        // Compute implied bounds on x_j from the row.
        // row_lo <= a_ij * x_j + other_activity <= row_hi
        // => (row_lo - other_max) / a_ij <= x_j <= (row_hi - other_min) / a_ij   (if a_ij > 0)
        // => (row_hi - other_min) / a_ij <= x_j <= (row_lo - other_max) / a_ij   (if a_ij < 0)
        let (implied_lo, implied_hi) = if aij > 0.0 {
            let ilo = if row_lo.is_finite() && !other_max_inf {
                (row_lo - other_max) / aij
            } else {
                f64::NEG_INFINITY
            };
            let ihi = if row_hi.is_finite() && !other_min_inf {
                (row_hi - other_min) / aij
            } else {
                f64::INFINITY
            };
            (ilo, ihi)
        } else {
            // a_ij < 0: division flips direction
            let ilo = if row_hi.is_finite() && !other_min_inf {
                (row_hi - other_min) / aij
            } else {
                f64::NEG_INFINITY
            };
            let ihi = if row_lo.is_finite() && !other_max_inf {
                (row_lo - other_max) / aij
            } else {
                f64::INFINITY
            };
            (ilo, ihi)
        };

        // Check for infeasibility: implied range doesn't intersect explicit bounds.
        if implied_lo > col_hi + BOUND_TOL || implied_hi < col_lo - BOUND_TOL {
            return Err(PresolveError::Infeasible);
        }

        // Case A: Implied-free substitution.
        // Column is implied free if implied bounds are within explicit bounds.
        let tol = BOUND_TOL * 10.0; // slightly relaxed for implied-free check
        let is_implied_free = (implied_lo >= col_lo - tol || !col_lo.is_finite())
            && (implied_hi <= col_hi + tol || !col_hi.is_finite());

        if is_implied_free {
            // Collect row entries for postsolve (excluding this column).
            let other_entries: Vec<(usize, f64)> =
                pp.row_iter(row).filter(|&(c, _)| c != j).collect();

            let slope = pp.cost[j] / aij;
            let rhs = singleton_activity(pp, row, slope);
            if !rhs.is_finite() || pp.integrality[j] != xepa_core::Integrality::Continuous {
                continue;
            }
            for &(k, a_ik) in &other_entries {
                pp.cost[k] -= a_ik * slope;
            }
            pp.obj_offset += slope * rhs;
            stack.push(PostsolveStep::SingletonColumn {
                col: j,
                row,
                coeff: aij,
                cost_j: pp.cost[j],
                col_lower: col_lo,
                col_upper: col_hi,
                row_entries: other_entries,
                row_lower: rhs,
                row_upper: rhs,
            });

            pp.delete_col(j);
            pp.delete_row(row);
            removed += 1;
            implied_free += 1;
            continue;
        }

        // Case B: Dual fixing.
        // For singleton column j in row i with cost c_j and coefficient a_ij:
        // The dual y_i is bounded by the row type:
        //   <= row (row_lo = -inf): y_i <= 0
        //   >= row (row_hi = +inf): y_i >= 0
        //   = row: y_i free
        //   range row: skip (can't determine sign)
        //
        // Reduced cost: d_j = c_j - a_ij * y_i
        // For minimization: if d_j >= 0 for all feasible y_i, fix x_j = col_lo
        //                   if d_j <= 0 for all feasible y_i, fix x_j = col_hi

        let is_le_row = !row_hi.is_finite() && row_lo.is_finite(); // >= row → y_i >= 0
        let is_ge_row = !row_lo.is_finite() && row_hi.is_finite(); // <= row → y_i <= 0

        // Only attempt dual fixing for one-sided constraints (minimization sign)
        if is_le_row || is_ge_row {
            let cost_j = if pp.obj_sense == xepa_core::ObjSense::Minimize {
                pp.cost[j]
            } else {
                -pp.cost[j]
            };

            // Determine the sign of reduced cost d_j = c_j - a_ij * y_i
            // for all feasible y_i values.
            let can_fix_lo;
            let can_fix_hi;

            if is_ge_row {
                // y_i <= 0, so -a_ij * y_i has sign of a_ij (negated y_i positive)
                // d_j = c_j - a_ij * y_i, with y_i <= 0
                // If a_ij > 0: -a_ij * y_i >= 0, so d_j >= c_j
                // If a_ij < 0: -a_ij * y_i <= 0, so d_j <= c_j
                // We need d_j >= 0 for all y_i <= 0 to fix at lower
                if aij > 0.0 {
                    can_fix_lo = cost_j >= -FEAS_TOL; // d_j >= c_j >= 0
                    can_fix_hi = false; // d_j can grow without bound
                } else {
                    can_fix_lo = false;
                    can_fix_hi = cost_j <= FEAS_TOL; // d_j <= c_j <= 0
                }
            } else {
                // y_i >= 0 (is_le_row)
                if aij > 0.0 {
                    can_fix_lo = false;
                    can_fix_hi = cost_j <= FEAS_TOL;
                } else {
                    can_fix_lo = cost_j >= -FEAS_TOL;
                    can_fix_hi = false;
                }
            }

            if can_fix_lo && col_lo.is_finite() {
                let fix_val = col_lo;
                stack.push(PostsolveStep::FixedVariable {
                    col: j,
                    value: fix_val,
                });

                // Adjust row bounds
                let shift = aij * fix_val;
                if pp.row_lower[row].is_finite() {
                    pp.row_lower[row] -= shift;
                }
                if pp.row_upper[row].is_finite() {
                    pp.row_upper[row] -= shift;
                }

                pp.obj_offset += pp.cost[j] * fix_val;
                pp.delete_col(j);
                removed += 1;
                continue;
            }

            if can_fix_hi && col_hi.is_finite() {
                let fix_val = col_hi;
                stack.push(PostsolveStep::FixedVariable {
                    col: j,
                    value: fix_val,
                });

                let shift = aij * fix_val;
                if pp.row_lower[row].is_finite() {
                    pp.row_lower[row] -= shift;
                }
                if pp.row_upper[row].is_finite() {
                    pp.row_upper[row] -= shift;
                }

                pp.obj_offset += pp.cost[j] * fix_val;
                pp.delete_col(j);
                removed += 1;
                continue;
            }
        }

        // Case C: Row bound tightening from the column's finite bounds.
        // This doesn't remove the column but can tighten the row, making
        // other columns become singletons → cascade.
        // (Handled by existing tighten_implied_bounds, so skip here.)
    }

    Ok((removed, implied_free))
}

/// Aggregate substitutions: generalized doubleton equation substitution for
/// equality rows with 3+ entries where the eliminated column is implied free.
///
/// This is the HiGHS-style "aggregator" that accounts for the majority of
/// reductions our presolve was missing compared to HiGHS.
///
/// # Algorithm
///
/// 1. For each equality row with 3+ entries, find columns that are implied
///    free from that row (their explicit bounds are not tighter than the
///    bounds implied by the row's other variables).
/// 2. Pick the best column per row: smallest `col_nnz` (least fill-in),
///    then largest `|coeff|` (stability).
/// 3. Sort candidates by estimated fill: `col_nnz * (row_nnz - 1)`.
/// 4. Limit gross fill to half the input size and net growth to 1% overall
///    and at most eight entries per substitution.
///
/// Returns the number of aggregation substitutions performed.
pub fn aggregate_substitutions(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    // Phase 1: Collect candidates — (row, col_elim, col_nnz, row_nnz, |coeff|)
    let mut candidates: Vec<(usize, usize, usize, usize, f64)> = Vec::new();

    for i in 0..pp.nrows {
        pp.check_time(i)?;
        if pp.row_deleted[i] {
            continue;
        }

        // Must be an equality row.
        let lo = pp.row_lower[i];
        let hi = pp.row_upper[i];
        if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > BOUND_TOL {
            continue;
        }

        let active = pp.active_row_entries(i);
        let row_nnz = active.len();
        if row_nnz < 3 {
            continue; // doubletons handled by remove_doubleton_equations
        }

        // Use finite totals and infinity counts as a cheap filter.
        // The selected pivot is rechecked by direct summation below.
        let mut min = 0.;
        let mut max = 0.;
        let mut nmin = 0;
        let mut nmax = 0;
        let bounds = |j: usize, a: f64| {
            let (l, u) = (pp.col_lower[j], pp.col_upper[j]);
            let (l, u) = if a > 0. { (l, u) } else { (u, l) };
            (
                (l.abs() < crate::INF_BOUND).then_some(a * l),
                (u.abs() < crate::INF_BOUND).then_some(a * u),
            )
        };
        for &(j, a) in &active {
            let (l, u) = bounds(j, a);
            if let Some(v) = l {
                min += v;
            } else {
                nmin += 1;
            }
            if let Some(v) = u {
                max += v;
            } else {
                nmax += 1;
            }
        }
        // Find the best implied-free column in this row.
        let mut best: Option<(usize, usize, f64)> = None; // (col, col_nnz, |coeff|)

        for &(col_j, aij) in &active {
            if pp.integrality[col_j] != xepa_core::Integrality::Continuous {
                continue; // never eliminate an integer variable via general aggregation
            }
            if aij.abs() < 1e-4 {
                continue; // pivot stability threshold
            }

            let col_lo = pp.col_lower[col_j];
            let col_hi = pp.col_upper[col_j];

            let (l, u) = bounds(col_j, aij);
            let other_min_inf = nmin > usize::from(l.is_none());
            let other_max_inf = nmax > usize::from(u.is_none());
            let other_min = min - l.unwrap_or(0.);
            let other_max = max - u.unwrap_or(0.);

            let rhs = (lo + hi) * 0.5;

            // Implied bounds on x_j:
            // rhs = a_ij * x_j + other_activity
            // x_j = (rhs - other_activity) / a_ij
            let (implied_lo, implied_hi) = if aij > 0.0 {
                let ilo = if !other_max_inf {
                    (rhs - other_max) / aij
                } else {
                    f64::NEG_INFINITY
                };
                let ihi = if !other_min_inf {
                    (rhs - other_min) / aij
                } else {
                    f64::INFINITY
                };
                (ilo, ihi)
            } else {
                let ilo = if !other_min_inf {
                    (rhs - other_min) / aij
                } else {
                    f64::NEG_INFINITY
                };
                let ihi = if !other_max_inf {
                    (rhs - other_max) / aij
                } else {
                    f64::INFINITY
                };
                (ilo, ihi)
            };

            // Check implied-free: implied bounds within explicit bounds.
            let tol = BOUND_TOL * 10.0;
            let is_implied_free = (implied_lo >= col_lo - tol || !col_lo.is_finite())
                && (implied_hi <= col_hi + tol || !col_hi.is_finite());

            if !is_implied_free {
                continue;
            }

            let cnnz = pp.col_nnz(col_j);
            let abs_coeff = aij.abs();

            // Pick best: smallest col_nnz, then largest |coeff|.
            let is_better = match best {
                None => true,
                Some((_, best_cnnz, best_abs)) => {
                    cnnz < best_cnnz || (cnnz == best_cnnz && abs_coeff > best_abs)
                }
            };
            if is_better {
                best = Some((col_j, cnnz, abs_coeff));
            }
        }

        if let Some((col_j, cnnz, abs_coeff)) = best {
            candidates.push((i, col_j, cnnz, row_nnz, abs_coeff));
        }
    }

    if candidates.is_empty() {
        return Ok(0);
    }

    // Phase 2: Sort by estimated fill-in ascending.
    // Fill estimate: (col_nnz - 1) * (row_nnz - 1) — each other row gets
    // (row_nnz - 1) new entries from the substitution.
    candidates
        .sort_by_key(|&(_, _, cnnz, rnnz, _)| cnnz.saturating_sub(1) * rnnz.saturating_sub(1));

    // Never spend more than one percent of the input on net
    // growth across all passes. Do not let one pivot create a dense row.
    let max_net_fill = pp.growth_left.min(8);
    let mut count = 0;

    // Phase 3: Apply substitutions.
    // Arena indices are stable across substitutions. Index wide rows once,
    // including cancelled entries so subsequent updates can revive them.
    // Use the first entry, matching the linear lookup on narrow rows.
    use std::collections::HashMap;
    let mut wide = HashMap::<usize, HashMap<usize, usize>>::new();
    for (step, (row_i, col_elim, _, _, _)) in candidates.into_iter().enumerate() {
        if step % 32 == 0 {
            pp.check_time(0)?;
        }
        // Re-check that row and col are still active (previous substitutions
        // may have deleted them).
        if pp.row_deleted[row_i] || pp.col_deleted[col_elim] {
            continue;
        }

        let lo = pp.row_lower[row_i];
        let hi = pp.row_upper[row_i];
        if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > BOUND_TOL {
            continue;
        }
        let rhs = (lo + hi) * 0.5;

        let active = pp.active_row_entries(row_i);
        if active.len() < 3 {
            continue; // may have shrunk
        }

        // Find the coefficient of col_elim in this row.
        let coeff_elim = match active.iter().find(|&&(c, _)| c == col_elim) {
            Some(&(_, a)) if a.abs() >= 1e-4 => a,
            _ => continue,
        };

        // Re-verify implied-free (bounds may have changed from earlier substitutions).
        {
            let col_lo = pp.col_lower[col_elim];
            let col_hi = pp.col_upper[col_elim];

            let mut other_min = 0.0f64;
            let mut other_max = 0.0f64;
            let mut other_min_inf = false;
            let mut other_max_inf = false;

            for &(col_k, a_ik) in &active {
                if col_k == col_elim {
                    continue;
                }
                let lo_k = pp.col_lower[col_k];
                let hi_k = pp.col_upper[col_k];

                if a_ik > 0.0 {
                    if PresolveProblem::is_neg_inf(lo_k) {
                        other_min_inf = true;
                    } else {
                        other_min += a_ik * lo_k;
                    }
                    if PresolveProblem::is_inf(hi_k) {
                        other_max_inf = true;
                    } else {
                        other_max += a_ik * hi_k;
                    }
                } else {
                    if PresolveProblem::is_inf(hi_k) {
                        other_min_inf = true;
                    } else {
                        other_min += a_ik * hi_k;
                    }
                    if PresolveProblem::is_neg_inf(lo_k) {
                        other_max_inf = true;
                    } else {
                        other_max += a_ik * lo_k;
                    }
                }
            }

            let (implied_lo, implied_hi) = if coeff_elim > 0.0 {
                let ilo = if !other_max_inf {
                    (rhs - other_max) / coeff_elim
                } else {
                    f64::NEG_INFINITY
                };
                let ihi = if !other_min_inf {
                    (rhs - other_min) / coeff_elim
                } else {
                    f64::INFINITY
                };
                (ilo, ihi)
            } else {
                let ilo = if !other_min_inf {
                    (rhs - other_min) / coeff_elim
                } else {
                    f64::NEG_INFINITY
                };
                let ihi = if !other_max_inf {
                    (rhs - other_max) / coeff_elim
                } else {
                    f64::INFINITY
                };
                (ilo, ihi)
            };

            let tol = BOUND_TOL * 10.0;
            let is_implied_free = (implied_lo >= col_lo - tol || !col_lo.is_finite())
                && (implied_hi <= col_hi + tol || !col_hi.is_finite());
            if !is_implied_free {
                continue;
            }
        }

        // Estimate actual fill-in: for each other row containing col_elim,
        // count how many of the pivot row's kept columns are NOT already present.
        let pivot_kept_cols: Vec<(usize, f64)> = active
            .iter()
            .filter(|&&(c, _)| c != col_elim)
            .copied()
            .collect();

        let elim_rows = pp.active_col_entries(col_elim);
        let mut actual_fill: usize = 0;
        for (idx, &(r, _)) in elim_rows.iter().enumerate() {
            if r == row_i {
                continue;
            }
            pp.check_time(idx)?;
            if pp.row_entries[r].len() >= 128 {
                let index = wide.entry(r).or_insert_with(|| {
                    let mut index = HashMap::with_capacity(pp.row_entries[r].len());
                    for &e in &pp.row_entries[r] {
                        index.entry(pp.entries[e].col).or_insert(e);
                    }
                    index
                });
                for &(col, _) in &pivot_kept_cols {
                    if !index.get(&col).is_some_and(|&e| pp.entries[e].val != 0.) {
                        actual_fill += 1;
                    }
                }
            } else {
                let row_cols: std::collections::HashSet<usize> =
                    pp.active_row_entries(r).iter().map(|&(c, _)| c).collect();
                for &(pk_col, _) in &pivot_kept_cols {
                    if !row_cols.contains(&pk_col) {
                        actual_fill += 1;
                    }
                }
            }
        }

        // The pivot row and eliminated column share exactly one entry.
        let removed = pivot_kept_cols.len() + elim_rows.len();
        let growth = actual_fill.saturating_sub(removed);
        if growth > max_net_fill.min(pp.growth_left) || actual_fill > pp.fill_left {
            continue; // skip if over budget
        }
        pp.fill_left -= actual_fill;
        pp.growth_left -= growth;

        // Update costs: cost[col_k] -= cost_elim * a_ik / coeff_elim
        let cost_elim = pp.cost[col_elim];
        pp.obj_offset += cost_elim * rhs / coeff_elim;
        for &(col_k, a_ik) in &pivot_kept_cols {
            pp.cost[col_k] -= cost_elim * a_ik / coeff_elim;
        }

        // Substitute col_elim out of all other rows.
        for &(row_r, a_re) in &elim_rows {
            if row_r == row_i || pp.row_deleted[row_r] {
                continue;
            }

            // Adjust row bounds: -= a_re * rhs / coeff_elim
            let shift = a_re * rhs / coeff_elim;
            if pp.row_lower[row_r].is_finite() {
                pp.row_lower[row_r] -= shift;
            }
            if pp.row_upper[row_r].is_finite() {
                pp.row_upper[row_r] -= shift;
            }

            let mut index = wide.get_mut(&row_r);
            for &(col_k, a_ik) in &pivot_kept_cols {
                let added_coeff = -a_re * a_ik / coeff_elim;
                let found = match &index {
                    Some(map) => map.get(&col_k).copied(),
                    None => pp.row_entries[row_r]
                        .iter()
                        .copied()
                        .find(|&e| pp.entries[e].col == col_k),
                };
                if let Some(e) = found {
                    let old_val = pp.entries[e].val;
                    let raw = old_val + added_coeff;
                    let bounded = pp.col_lower[col_k].is_finite()
                        && pp.col_upper[col_k].is_finite()
                        && (pp.col_upper[col_k] - pp.col_lower[col_k]) <= 1e6;
                    let new_val =
                        if bounded && raw.abs() <= 1e-14 * old_val.abs().max(added_coeff.abs()) {
                            0.0
                        } else {
                            raw
                        };
                    pp.update_entry_val(e, new_val);
                } else if added_coeff != 0. {
                    let e = pp.add_entry(row_r, col_k, added_coeff);
                    if let Some(map) = &mut index {
                        map.insert(col_k, e);
                    }
                }
            }
        }

        stack.push(PostsolveStep::Aggregation {
            col_elim,
            pivot_column: elim_rows,
            row: row_i,
            coeff_elim,
            rhs,
            cost_elim: pp.cost[col_elim],
            lower_elim: pp.col_lower[col_elim],
            upper_elim: pp.col_upper[col_elim],
            row_entries: pivot_kept_cols,
        });
        // Delete pivot row and eliminated column.
        pp.delete_row(row_i);
        pp.delete_col(col_elim);
        count += 1;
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
    fn long_row_keeps_small_singletons_and_eliminates_the_dominant_one() {
        let n = 300;
        let entries: Vec<_> = (0..n)
            .map(|j| (0, j, if j == 0 { -1. } else { 1. }))
            .collect();
        let mut lp = make_lp(
            1,
            n,
            &entries,
            vec![1.; n],
            vec![0.; n],
            vec![1.; n],
            vec![100.],
            vec![100.],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();
        assert!(activity_span(&pp, 0) > 299.);
        assert_eq!(
            remove_singleton_columns(&mut pp, &mut stack).unwrap(),
            (0, 0)
        );

        lp.row_lower[0] = 400.;
        lp.row_upper[0] = 400.;
        let mut pp = PresolveProblem::from_lp(&lp);
        assert_eq!(activity_span(&pp, 0), 0.);
        assert!(matches!(
            remove_singleton_columns(&mut pp, &mut stack),
            Err(PresolveError::Infeasible)
        ));

        lp.col_upper[n - 1] = 1_000.;
        let mut pp = PresolveProblem::from_lp(&lp);
        remove_singleton_columns(&mut pp, &mut stack).unwrap();
        assert!(pp.col_deleted[n - 1] && pp.row_deleted[0]);
        assert!(!pp.col_deleted[0]);
    }

    #[test]
    fn test_remove_empty_row_feasible() {
        // Row 0 has no entries, bounds [-inf, inf] => feasible empty row
        let lp = make_lp(
            2,
            1,
            &[(1, 0, 1.0)],
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![f64::INFINITY, 5.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_empty_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.row_deleted[0]);
        assert!(!pp.row_deleted[1]);
    }

    #[test]
    fn test_remove_empty_row_infeasible() {
        // Row 0 has no entries, bounds [5, 10] => infeasible (0 not in [5, 10])
        let lp = make_lp(
            1,
            1,
            &[],
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![5.0],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let result = remove_empty_rows(&mut pp, &mut stack);
        assert!(result.is_err());
    }

    #[test]
    fn test_remove_singleton_row_upper_bound() {
        // Row 0: 2*x0 <= 10 => x0 <= 5
        // x0 in [0, inf)
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 2.0)],
            vec![1.0],
            vec![0.0],
            vec![f64::INFINITY],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_singleton_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.row_deleted[0]);
        assert!((pp.col_upper[0] - 5.0).abs() < BOUND_TOL);
    }

    #[test]
    fn test_remove_singleton_row_lower_bound() {
        // Row 0: 3*x0 >= 9 => x0 >= 3
        // x0 in [0, 100]
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 3.0)],
            vec![1.0],
            vec![0.0],
            vec![100.0],
            vec![9.0],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_singleton_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!((pp.col_lower[0] - 3.0).abs() < BOUND_TOL);
    }

    #[test]
    fn test_remove_singleton_row_negative_coeff() {
        // Row 0: -2*x0 <= 6 => x0 >= -3
        // x0 in [-10, 10]
        let lp = make_lp(
            1,
            1,
            &[(0, 0, -2.0)],
            vec![1.0],
            vec![-10.0],
            vec![10.0],
            vec![f64::NEG_INFINITY],
            vec![6.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_singleton_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        // -2*x0 <= 6 => x0 >= -3
        assert!(
            (pp.col_lower[0] - (-3.0)).abs() < BOUND_TOL,
            "expected col_lower[0] = -3, got {}",
            pp.col_lower[0]
        );
    }

    #[test]
    fn test_remove_singleton_row_equality() {
        // Row 0: 1*x0 = 7 => x0 = 7
        // x0 in [0, 100]
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 1.0)],
            vec![1.0],
            vec![0.0],
            vec![100.0],
            vec![7.0],
            vec![7.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_singleton_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!((pp.col_lower[0] - 7.0).abs() < BOUND_TOL);
        assert!((pp.col_upper[0] - 7.0).abs() < BOUND_TOL);
    }

    #[test]
    fn test_doubleton_equation_basic() {
        // Row 0: x0 + x1 = 5
        // Row 1: x0 + 2*x1 <= 10
        // min x0 + x1
        // x0, x1 in [0, inf)
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 2.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY],
            vec![5.0, f64::NEG_INFINITY],
            vec![5.0, 10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_doubleton_equations(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        // One variable should be eliminated
        let deleted_cols: usize = pp.col_deleted.iter().filter(|&&d| d).count();
        assert_eq!(deleted_cols, 1);
        // Row 0 should be deleted
        assert!(pp.row_deleted[0]);
    }

    #[test]
    fn test_doubleton_equation_postsolve_consistency() {
        // x0 + 2*x1 = 10
        // x0, x1 in [0, inf)
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 2.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY],
            vec![10.0],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_doubleton_equations(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);

        // Check the postsolve step.
        assert_eq!(stack.len(), 1);
        match &stack[0] {
            PostsolveStep::DoubletonEquation {
                coeff_elim,
                coeff_kept,
                rhs,
                ..
            } => {
                assert!((rhs - 10.0).abs() < FEAS_TOL);
                assert!(coeff_elim.abs() > FEAS_TOL);
                assert!(coeff_kept.abs() > FEAS_TOL);
            }
            _ => panic!("expected DoubletonEquation postsolve step"),
        }
    }

    #[test]
    fn test_free_column_singleton_zero_cost() {
        // x0 free, appears only in row 0: x0 + x1 <= 10
        // cost = [0, 1]
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![0.0, 1.0],
            vec![f64::NEG_INFINITY, 0.0],
            vec![f64::INFINITY, 10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_free_col_singletons(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.col_deleted[0]);
        assert!(pp.row_deleted[0]);
    }

    #[test]
    fn singleton_postsolve_uses_optimal_activity() {
        use xepa_core::ObjSense::{Maximize, Minimize};
        // 4 <= -2x + 3y <= 10. For y = 2, x ranges from -2 to 1.
        // Test both the free-column path and the implied-free path.
        for limit in [f64::INFINITY, 20.0] {
            for (sense, cost, expected) in [
                (Minimize, 2.0, -2.0),
                (Maximize, 2.0, 1.0),
                (Minimize, -2.0, 1.0),
                (Maximize, -2.0, -2.0),
                (Minimize, 0.0, 1.0),
            ] {
                let mut lp = make_lp(
                    1,
                    2,
                    &[(0, 0, -2.0), (0, 1, 3.0)],
                    vec![cost, 7.0],
                    vec![-limit, 0.0],
                    vec![limit, 5.0],
                    vec![4.0],
                    vec![10.0],
                );
                lp.sense = sense;
                lp.offset = 5.0;
                let mut pp = PresolveProblem::from_lp(&lp);
                let mut stack = Vec::new();
                if limit.is_finite() {
                    assert_eq!(
                        remove_singleton_columns(&mut pp, &mut stack).unwrap(),
                        (1, 1)
                    );
                } else {
                    assert_eq!(remove_free_col_singletons(&mut pp, &mut stack).unwrap(), 1);
                }
                let ps = crate::PresolveResult {
                    orig_ncols: 2,
                    reduced: pp.to_lp(),
                    postsolve_stack: stack,
                    stats: Default::default(),
                    col_mapping: vec![1],
                    row_mapping: vec![],
                    infeasible: false,
                    unbounded: false,
                };
                assert_eq!(ps.postsolve(&[2.0]), vec![expected, 2.0]);
                assert_eq!(
                    ps.reduced.offset + 2.0 * ps.reduced.cost[0],
                    19.0 + cost * expected
                );
            }
        }
    }

    #[test]
    fn free_singleton_missing_improving_bound() {
        let lp = make_lp(
            1,
            2,
            &[(0, 0, -1.0), (0, 1, 1.0)],
            vec![1.0, 0.0],
            vec![f64::NEG_INFINITY, 0.0],
            vec![f64::INFINITY, 2.0],
            vec![3.0],
            vec![f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        assert!(matches!(
            remove_free_col_singletons(&mut pp, &mut Vec::new()),
            Err(PresolveError::Unbounded)
        ));
    }

    #[test]
    fn test_no_free_col_singleton_bounded() {
        // x0 has finite bounds -- not free
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![0.0, 1.0],
            vec![0.0, 0.0], // x0 has lower bound 0
            vec![10.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_free_col_singletons(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn test_no_singleton_for_multi_row_col() {
        // x0 appears in 2 rows -- not a singleton column
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0)],
            vec![0.0, 1.0],
            vec![f64::NEG_INFINITY, 0.0],
            vec![f64::INFINITY, 10.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![10.0, 5.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = remove_free_col_singletons(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0);
    }

    // -----------------------------------------------------------------------
    // Singleton column reduction tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_singleton_col_implied_free() {
        // x0 appears only in row 0: x0 + x1 + x2 = 5
        // x0 in [0, 10], x1 in [2, 3], x2 in [0, 10]
        // x1 and x2 appear in row 1 too (not singletons).
        // implied x0 from row: x0 = 5 - x1 - x2
        //   other_min = 2 + 0 = 2, other_max = 3 + 10 = 13
        //   implied_lo = (5 - 13) / 1 = -8, implied_hi = (5 - 2) / 1 = 3
        //   implied [-8, 3] within [0, 10]? No — -8 < 0.
        // Adjust: x2 in [1, 2]:
        //   other_min = 2 + 1 = 3, other_max = 3 + 2 = 5
        //   implied_lo = (5 - 5) / 1 = 0, implied_hi = (5 - 3) / 1 = 2
        //   implied [0, 2] within [0, 10] => implied free!
        let lp = make_lp(
            2,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
            ],
            vec![1.0, 2.0, 3.0],
            vec![0.0, 2.0, 1.0],
            vec![10.0, 3.0, 2.0],
            vec![5.0, f64::NEG_INFINITY],
            vec![5.0, 8.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let (removed, implied) = remove_singleton_columns(&mut pp, &mut stack).unwrap();
        assert!(
            removed >= 1,
            "expected at least 1 singleton col removed, got {removed}"
        );
        assert!(
            implied >= 1,
            "expected at least 1 implied-free, got {implied}"
        );
        assert!(pp.col_deleted[0], "x0 should be deleted");
        assert!(pp.row_deleted[0], "row 0 should be deleted");
    }

    #[test]
    fn test_singleton_col_not_implied_free() {
        // x0 appears only in row 0: x0 + x1 + x2 <= 10
        // x1 and x2 also in row 1 (not singletons).
        // x0 in [0, 5], x1 in [0, inf), x2 in [0, inf)
        // x0 not implied free (lower bound 0 is finite, implied lower is -inf)
        // <= row (row_lo=-inf, row_hi=10): is_ge_row = true
        // a_ij=1 > 0, cost_j=1 >= 0 → can_fix_lo = true → fix x0=0
        let lp = make_lp(
            2,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
            ],
            vec![1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![5.0, f64::INFINITY, f64::INFINITY],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![10.0, 20.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let (removed, implied) = remove_singleton_columns(&mut pp, &mut stack).unwrap();
        assert_eq!(removed, 1, "x0 should be dual-fixed at lower bound");
        assert_eq!(implied, 0, "not implied-free, it's dual-fixed");
        assert!(pp.col_deleted[0]);
        // Row should NOT be deleted (only column removed)
        assert!(!pp.row_deleted[0]);
    }

    #[test]
    fn test_singleton_col_dual_fix_upper() {
        // x0 appears only in row 0: x0 + x1 + x2 >= 3
        // x1 and x2 also in row 1 (not singletons).
        // x0 in [0, 10], x1 in [0, inf), x2 in [0, inf)
        // is_le_row = !row_hi.is_finite() && row_lo.is_finite() = true
        // For is_le_row (y_i >= 0): a_ij=1 > 0 → can_fix_hi = (cost_j <= 0)
        // cost_j = -1 <= 0 → fix x0 = col_hi = 10
        let lp = make_lp(
            2,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
            ],
            vec![-1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![10.0, f64::INFINITY, f64::INFINITY],
            vec![3.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, 20.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let (removed, _) = remove_singleton_columns(&mut pp, &mut stack).unwrap();
        assert_eq!(removed, 1);
        assert!(pp.col_deleted[0]);
        // Check that the variable was fixed at upper bound 10
        match &stack[0] {
            PostsolveStep::FixedVariable { col, value } => {
                assert_eq!(*col, 0);
                assert!((*value - 10.0).abs() < BOUND_TOL);
            }
            _ => panic!("expected FixedVariable postsolve step"),
        }
    }

    #[test]
    fn test_singleton_col_skip_truly_free() {
        // x0 free (no finite bounds), appears in one row — should be skipped
        // x1 and x2 also in row 1 (not singletons), so they don't cascade.
        let lp = make_lp(
            2,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
            ],
            vec![1.0, 2.0, 3.0],
            vec![f64::NEG_INFINITY, 0.0, 0.0],
            vec![f64::INFINITY, 10.0, 10.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![10.0, 20.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let (removed, _) = remove_singleton_columns(&mut pp, &mut stack).unwrap();
        assert_eq!(removed, 0, "truly free cols should be skipped");
    }

    #[test]
    fn test_singleton_col_infeasible() {
        // x0 in [20, 30], appears in row: x0 + x1 = 5
        // x1 in [0, 1] → implied x0 = 5 - x1 in [4, 5]
        // [4, 5] does NOT intersect [20, 30] → infeasible
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![20.0, 0.0],
            vec![30.0, 1.0],
            vec![5.0],
            vec![5.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let result = remove_singleton_columns(&mut pp, &mut stack);
        assert!(result.is_err(), "should detect infeasibility");
    }

    // -----------------------------------------------------------------------
    // Aggregation tests
    // -----------------------------------------------------------------------

    #[test]
    fn wide_row_index_tracks_new_and_cancelled_entries() {
        // x0 + x2 + x3 = 1, x1 + x2 - x3 = 2.
        // The long row contains x0+x1+x2. The first pivot cancels x2
        // and inserts -x3. The second must revive x2 and cancel x3.
        for n in [16, 160] {
            let mut entries = vec![
                (0, 0, 1.),
                (0, 2, 1.),
                (0, 3, 1.),
                (1, 1, 1.),
                (1, 2, 1.),
                (1, 3, -1.),
            ];
            entries.extend((0..n).filter(|&j| j != 3).map(|j| (2, j, 1.)));
            let mut lo = vec![0.; n];
            let mut hi = vec![10.; n];
            lo[..2].fill(f64::NEG_INFINITY);
            hi[..2].fill(f64::INFINITY);
            let lp = make_lp(
                3,
                n,
                &entries,
                vec![0.; n],
                lo,
                hi,
                vec![1., 2., f64::NEG_INFINITY],
                vec![1., 2., 10.],
            );
            let mut pp = PresolveProblem::from_lp(&lp);
            let mut stack = Vec::new();
            assert_eq!(aggregate_substitutions(&mut pp, &mut stack).unwrap(), 2);
            assert_eq!(pp.row_upper[2], 7.);
            assert_eq!(pp.active_col_entries(2), vec![(2, -1.)]);
            assert!(pp.active_col_entries(3).is_empty());
            assert_eq!(pp.row_entries[2].len(), n);
        }
    }

    #[test]
    fn dense_equality_keeps_unrestricted_pivot() {
        let n = 2100;
        let mut entries: Vec<_> = (0..n).map(|j| (0, j, 1.)).collect();
        entries.push((1, 1, 1.));
        let mut lo = vec![0.; n];
        let mut hi = vec![1.; n];
        lo[0] = f64::NEG_INFINITY;
        hi[0] = f64::INFINITY;
        let lp = make_lp(
            2,
            n,
            &entries,
            vec![1.; n],
            lo,
            hi,
            vec![2., f64::NEG_INFINITY],
            vec![2., 1.],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        assert_eq!(aggregate_substitutions(&mut pp, &mut vec![]).unwrap(), 1);
        assert!(pp.col_deleted[0]);
        assert_eq!(pp.obj_offset, 2.);
        assert!(pp.cost[1..].iter().all(|&c| c == 0.));
    }

    #[test]
    fn test_aggregation_3entry_equality() {
        // Row 0: x0 + x1 + x2 = 6 (equality, 3 entries)
        // Row 1: x0 + 2*x1 + x2 <= 10 (keeps problem non-trivial)
        // Row 2: x1 + x2 <= 8
        // min x0 + x1 + x2
        // x0 in [0, 10], x1 in [1, 3], x2 in [1, 3]
        // For x0: other_min = 1+1=2, other_max = 3+3=6
        // implied x0: lo = (6-6)/1 = 0, hi = (6-2)/1 = 4
        // implied [0, 4] within [0, 10] => implied free => can aggregate!
        let lp = make_lp(
            3,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 0, 1.0),
                (1, 1, 2.0),
                (1, 2, 1.0),
                (2, 1, 1.0),
                (2, 2, 1.0),
            ],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 1.0, 1.0],
            vec![10.0, 3.0, 3.0],
            vec![6.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![6.0, 10.0, 8.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = aggregate_substitutions(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1, "expected 1 aggregation, got {n}");
        assert!(pp.row_deleted[0], "pivot row should be deleted");
        assert!(pp.col_deleted[0], "x0 should be eliminated");
        // x1 and x2 should still be active
        assert!(!pp.col_deleted[1]);
        assert!(!pp.col_deleted[2]);

        // Check postsolve step
        assert_eq!(stack.len(), 1);
        match &stack[0] {
            PostsolveStep::Aggregation {
                col_elim,
                row,
                coeff_elim,
                rhs,
                row_entries,
                ..
            } => {
                assert_eq!(*col_elim, 0);
                assert_eq!(*row, 0);
                assert!((*coeff_elim - 1.0).abs() < FEAS_TOL);
                assert!((*rhs - 6.0).abs() < FEAS_TOL);
                assert_eq!(row_entries.len(), 2); // x1 and x2
            }
            _ => panic!("expected Aggregation postsolve step"),
        }
    }

    #[test]
    fn test_aggregation_postsolve_correctness() {
        // Same setup as above. After aggregation, solve for x1=2, x2=2.
        // Postsolve should give x0 = 6 - 2 - 2 = 2.
        let lp = make_lp(
            3,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 0, 1.0),
                (1, 1, 2.0),
                (1, 2, 1.0),
                (2, 1, 1.0),
                (2, 2, 1.0),
            ],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 1.0, 1.0],
            vec![10.0, 3.0, 3.0],
            vec![6.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![6.0, 10.0, 8.0],
        );
        // With sparsification, the second row becomes a singleton
        // before aggregation. Also exercise the original substitution path.
        let sparse = crate::presolve(&lp);
        assert_eq!(sparse.stats.sparsified_nonzeros, 2);
        let original = crate::Presolver {
            enable_bound_tightening: false,
            ..Default::default()
        }
        .presolve(&lp);
        assert!(original.stats.aggregations >= 1);

        for result in [sparse, original] {
            assert!(!result.infeasible && !result.unbounded);
            let full = result.postsolve(&result.project_point(&[2.; 3]));
            let mut activity = [0.; 3];
            lp.a_matrix.matvec(&full, &mut activity);
            assert_eq!(activity[0], 6.);
            assert!(activity[1] <= 10. && activity[2] <= 8.);
            for (j, x) in full.iter().enumerate() {
                assert!((lp.col_lower[j]..=lp.col_upper[j]).contains(x));
            }
        }
    }

    #[test]
    fn test_aggregation_skip_non_implied_free() {
        // Row 0: x0 + x1 + x2 = 10 (equality, 3 entries)
        // x0 in [0, 2], x1 in [0, 100], x2 in [0, 100]
        // other_min = 0, other_max = 200
        // implied x0: lo = (10-200)/1 = -190, hi = (10-0)/1 = 10
        // implied [-190, 10] NOT within [0, 2] (10 > 2) => NOT implied free
        let lp = make_lp(
            1,
            3,
            &[(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)],
            vec![1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![2.0, 100.0, 100.0],
            vec![10.0],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = aggregate_substitutions(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0, "no column should be implied-free");
    }

    #[test]
    fn test_aggregation_fill_budget_respected() {
        // Create a scenario where fill-in would be very high.
        // Row 0: x0 + x1 + x2 + x3 = 10 (4 entries)
        // x0 appears in rows 1, 2, 3, 4 as well (col_nnz=5)
        // Estimated fill: (5-1)*(4-1) = 12
        // With only 8 entries total, budget = 4. Should be skipped.
        let lp = make_lp(
            5,
            4,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (0, 3, 1.0),
                (1, 0, 1.0),
                (1, 1, 1.0),
                (2, 0, 1.0),
                (2, 2, 1.0),
                (3, 0, 1.0),
                (3, 3, 1.0),
                (4, 0, 1.0),
                (4, 1, 1.0),
            ],
            vec![1.0, 1.0, 1.0, 1.0],
            vec![0.0, 1.0, 1.0, 1.0],
            vec![100.0, 3.0, 3.0, 3.0],
            vec![
                10.0,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            vec![10.0, 20.0, 20.0, 20.0, 20.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = aggregate_substitutions(&mut pp, &mut stack).unwrap();
        // With budget = 12/2 = 6 and actual fill of ~12 (x0 in 4 other rows,
        // 3 new entries each), should be skipped.
        // Actually let's check: x0 has col_nnz=5. Row 0 has 4 entries.
        // Other rows (1,2,3,4) each get up to 3 new entries. Row 1 has x1 (already there),
        // so it gets x2, x3 = 2 new. Row 2 has x2, gets x1, x3 = 2. Row 3 has x3, gets x1, x2 = 2.
        // Row 4 has x1, gets x2, x3 = 2. Total fill = 8. Budget = 6. 8 > 6, so skip.
        assert_eq!(n, 0, "should skip due to fill budget");
    }

    #[test]
    fn test_aggregation_skips_doubleton() {
        // Row 0: x0 + x1 = 5 (only 2 entries — NOT eligible for aggregation)
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![5.0],
            vec![5.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = aggregate_substitutions(&mut pp, &mut stack).unwrap();
        assert_eq!(
            n, 0,
            "2-entry rows should be skipped (handled by doubleton)"
        );
    }
}
