//! Probing-based presolve reductions.
//!
//! This module implements:
//! - **Dominated column detection**: If a variable must be at one of its bounds
//!   in every optimal solution (based on the sign of its reduced cost and
//!   the structure of the constraints), fix it at that bound.
//! - **Parallel row detection**: If two rows are scalar multiples of each other,
//!   keep the tighter one and remove the other.

use crate::{BOUND_TOL, FEAS_TOL, PostsolveStep, PresolveError, PresolveProblem};
use std::collections::HashMap;
use xepa_core::Integrality;

/// Detect dominated columns and fix them at a bound.
///
/// A column j is "dominated" if:
/// - For minimization: the reduced cost is positive and the variable can be
///   fixed at its lower bound without violating any constraint.
/// - For minimization: the reduced cost is negative and the variable can be
///   fixed at its upper bound.
///
/// More precisely, if a column j appears only in constraints that are not
/// tight (have slack), and the cost pushes it to a bound, it can be fixed.
///
/// Here we implement a simpler version: if a column has no constraint entries
/// (empty column) and has a cost, fix it at the appropriate bound.
/// Also handles columns where all constraint coefficients agree in sign
/// with the cost direction.
///
/// Returns the number of dominated columns fixed.
pub fn detect_dominated_columns(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;
    let is_min = pp.obj_sense == xepa_core::ObjSense::Minimize;

    for j in 0..pp.ncols {
        pp.check_time(j)?;
        if pp.col_deleted[j] {
            continue;
        }

        let cost_j = pp.cost[j];

        // Case 1: Empty column (no constraint entries).
        // The variable only appears in the objective.
        if pp.col_nnz(j) == 0 {
            if cost_j == 0.0 {
                // Zero cost, no constraints -- fix at lower bound if finite, else upper.
                let fix_val = if pp.col_lower[j].is_finite() {
                    pp.col_lower[j]
                } else if pp.col_upper[j].is_finite() {
                    pp.col_upper[j]
                } else {
                    0.0 // Free variable with no cost and no constraints -- fix at 0.
                };

                stack.push(PostsolveStep::DominatedColumn {
                    col: j,
                    value: fix_val,
                });
                pp.obj_offset += cost_j * fix_val;
                pp.delete_col(j);
                count += 1;
                continue;
            }

            // Nonzero cost, no constraints: fix at the bound that minimizes cost.
            let want_lower = (is_min && cost_j > 0.0) || (!is_min && cost_j < 0.0);

            let fix_val = if want_lower {
                pp.col_lower[j]
            } else {
                pp.col_upper[j]
            };
            // An improving ray alone cannot establish primal feasibility.
            // Keep this column until the caller has checked a base point.
            if !fix_val.is_finite() {
                continue;
            }
            stack.push(PostsolveStep::DominatedColumn {
                col: j,
                value: fix_val,
            });
            pp.obj_offset += cost_j * fix_val;
            pp.delete_col(j);
            count += 1;
            continue;
        }

        // Case 2: Column with constraint entries.
        // Check if all constraints push the variable in the same direction
        // as the cost. This happens when fixing the variable at a bound
        // makes all constraints "easier" to satisfy.
        //
        // For minimization with cost > 0 (want x_j small = lower bound):
        //   For each row i with coefficient a_{ij}:
        //     If a_{ij} > 0 and the row has only an upper bound (<=), then
        //     decreasing x_j helps satisfy the constraint.
        //     If a_{ij} < 0 and the row has only a lower bound (>=), then
        //     decreasing x_j also helps.
        //   If ALL rows satisfy this pattern, the column is dominated at its lower bound.
        //
        // This is a simplified check -- more sophisticated analysis would
        // consider the full constraint structure.
        if cost_j.abs() < FEAS_TOL {
            continue;
        }

        let want_lower = (is_min && cost_j > 0.0) || (!is_min && cost_j < 0.0);
        let fix_bound = if want_lower {
            pp.col_lower[j]
        } else {
            pp.col_upper[j]
        };

        if !fix_bound.is_finite() {
            continue;
        }

        // Check if fixing at this bound is compatible with all constraints.
        let mut can_fix = true;
        for (row, aij) in pp.col_iter(j) {
            if pp.row_deleted[row] {
                continue;
            }

            let row_lo = pp.row_lower[row];
            let row_hi = pp.row_upper[row];
            let is_le_only = !row_lo.is_finite() && row_hi.is_finite();
            let is_ge_only = row_lo.is_finite() && !row_hi.is_finite();

            if want_lower {
                // Fixing at lower bound: we need decreasing x_j to help constraints.
                if aij > 0.0 && !is_le_only {
                    can_fix = false;
                    break;
                }
                if aij < 0.0 && !is_ge_only {
                    can_fix = false;
                    break;
                }
            } else {
                // Fixing at upper bound: we need increasing x_j to help constraints.
                if aij > 0.0 && !is_ge_only {
                    can_fix = false;
                    break;
                }
                if aij < 0.0 && !is_le_only {
                    can_fix = false;
                    break;
                }
            }
        }

        if can_fix {
            // Adjust row bounds before deleting.
            for (row, aij) in pp.active_col_entries(j) {
                if pp.row_deleted[row] {
                    continue;
                }
                let shift = aij * fix_bound;
                if pp.row_lower[row].is_finite() {
                    pp.row_lower[row] -= shift;
                }
                if pp.row_upper[row].is_finite() {
                    pp.row_upper[row] -= shift;
                }
            }

            stack.push(PostsolveStep::DominatedColumn {
                col: j,
                value: fix_bound,
            });
            pp.obj_offset += cost_j * fix_bound;
            pp.delete_col(j);
            count += 1;
        }
    }

    Ok(count)
}

/// Detect parallel rows (rows that are scalar multiples of each other)
/// and remove the redundant one.
///
/// Two rows i1 and i2 are parallel if there exists a scalar alpha such that
/// a_{i1,j} = alpha * a_{i2,j} for all j. In this case, one of the rows
/// is redundant (or the problem is infeasible if the bounds are inconsistent).
///
/// We keep the row with tighter bounds and remove the other.
///
/// Returns the number of rows removed.
pub fn detect_parallel_rows(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let mut count = 0;

    // Hash normalized coefficients as well as support. A different row
    // on the same support must not separate two proportional rows. Verify
    // each match on the actual coefficients before changing bounds.
    let scan = |range: std::ops::Range<usize>| -> Result<Vec<(u64, usize)>, PresolveError> {
        use std::hash::{DefaultHasher, Hasher};
        let mut signatures = Vec::with_capacity(range.len());
        let mut row = Vec::new();
        for i in range {
            pp.check_time(i)?;
            if pp.row_deleted[i] {
                continue;
            }
            row.clear();
            row.extend(pp.row_iter(i));
            if row.is_empty() {
                continue;
            }
            row.sort_unstable_by_key(|e| e.0);
            let scale = row[0].1;
            let mut hash = DefaultHasher::new();
            for &(j, v) in &row {
                hash.write_usize(j);
                // Division of decimal-scaled copies can differ by a few ulps.
                // Round the fingerprint only. Verify the full values below.
                let bits = (v / scale).to_bits();
                hash.write_u64(bits.wrapping_add(1 << 23) >> 24);
            }
            signatures.push((hash.finish(), i));
        }
        Ok(signatures)
    };
    let mut signatures = if pp.workers == 1 || pp.nrows == 0 {
        scan(0..pp.nrows)?
    } else {
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let chunk = pp.nrows.div_ceil(pp.workers);
            for start in (chunk..pp.nrows).step_by(chunk) {
                let end = (start + chunk).min(pp.nrows);
                handles.push(scope.spawn(move || scan(start..end)));
            }
            let mut signatures = scan(0..chunk)?;
            for handle in handles {
                signatures.extend(handle.join().expect("presolve worker panicked")?);
            }
            Ok::<_, PresolveError>(signatures)
        })?
    };
    let mut row = Vec::new();
    signatures.sort_unstable();
    let mut other = Vec::new();
    // A signature is a filter, never a proof. Keep every surviving
    // representative, including incomparable rows in the same bucket.
    let mut bucket = Vec::<usize>::new();
    let mut previous = None;
    for (idx, (hash, i2)) in signatures.into_iter().enumerate() {
        pp.check_time(idx)?;
        if previous.replace(hash) != Some(hash) {
            bucket.clear();
        }
        if bucket.is_empty() {
            bucket.push(i2);
            continue;
        }
        other.clear();
        other.extend(pp.row_iter(i2));
        other.sort_unstable_by_key(|e| e.0);
        for (k, &i1) in bucket.iter().enumerate() {
            pp.check_time(k + 1)?;
            row.clear();
            row.extend(pp.row_iter(i1));
            row.sort_unstable_by_key(|e| e.0);
            if row.len() != other.len() || row.iter().zip(&other).any(|(x, y)| x.0 != y.0) {
                continue;
            }
            // Near-parallel cost segments often differ by a few ulps on a
            // nonnegative column. Discard the weaker inequality only if the
            // sign of every term proves dominance on the whole domain.
            let dominates = |a: usize, b: usize, left: &[(usize, f64)], right: &[(usize, f64)]| {
                let lower = pp.row_upper[b] == f64::INFINITY && pp.row_lower[a] >= pp.row_lower[b];
                let upper =
                    pp.row_lower[b] == f64::NEG_INFINITY && pp.row_upper[a] <= pp.row_upper[b];
                (lower || upper)
                    && left.iter().zip(right).all(|(&(j, x), &(_, y))| {
                        x == y
                            || ((x < y) == lower && pp.col_lower[j] >= 0.)
                            || ((x > y) == lower && pp.col_upper[j] <= 0.)
                    })
            };
            let alpha = row[0].1 / other[0].1;
            if !alpha.is_finite()
                || alpha == 0.
                || row.iter().zip(&other).any(|(&(_, x), &(_, y))| {
                    !exact_product_resolution(alpha, y) || alpha.mul_add(y, -x) != 0.
                })
            {
                let remove = if dominates(i2, i1, &other, &row)
                    || implied_by_scaled_row(pp, i1, i2, &row, &other)
                {
                    i1
                } else if dominates(i1, i2, &row, &other)
                    || implied_by_scaled_row(pp, i2, i1, &other, &row)
                {
                    i2
                } else {
                    continue;
                };
                stack.push(PostsolveStep::RedundantRow { row: remove });
                pp.delete_row(remove);
                count += 1;
                if remove == i2 {
                    break;
                }
                continue;
            }

            // Rows are parallel: row1 = alpha * row2.
            // The constraints are:
            //   row1: lo1 <= sum(a1_j * x_j) <= hi1
            //   row2: lo2 <= sum(a2_j * x_j) <= hi2
            //
            // Since sum(a1_j * x_j) = alpha * sum(a2_j * x_j), row1 becomes:
            //   lo1 <= alpha * sum(a2_j * x_j) <= hi1
            //
            // If alpha > 0:
            //   lo1/alpha <= sum(a2_j * x_j) <= hi1/alpha
            //   Combined with row2: max(lo2, lo1/alpha) <= ... <= min(hi2, hi1/alpha)
            //
            // If alpha < 0:
            //   hi1/alpha <= sum(a2_j * x_j) <= lo1/alpha  (flipped)
            //   Combined with row2: max(lo2, hi1/alpha) <= ... <= min(hi2, lo1/alpha)

            let lo1 = pp.row_lower[i1];
            let hi1 = pp.row_upper[i1];
            let lo2 = pp.row_lower[i2];
            let hi2 = pp.row_upper[i2];

            let (merged_lo, merged_hi) = if alpha > 0.0 {
                let lo1_scaled = if lo1.is_finite() {
                    lo1 / alpha
                } else {
                    f64::NEG_INFINITY
                };
                let hi1_scaled = if hi1.is_finite() {
                    hi1 / alpha
                } else {
                    f64::INFINITY
                };
                (
                    if lo2.is_finite() && lo1_scaled.is_finite() {
                        lo2.max(lo1_scaled)
                    } else if lo2.is_finite() {
                        lo2
                    } else {
                        lo1_scaled
                    },
                    if hi2.is_finite() && hi1_scaled.is_finite() {
                        hi2.min(hi1_scaled)
                    } else if hi2.is_finite() {
                        hi2
                    } else {
                        hi1_scaled
                    },
                )
            } else {
                // alpha < 0: division flips
                let lo1_scaled = if hi1.is_finite() {
                    hi1 / alpha
                } else {
                    f64::NEG_INFINITY
                };
                let hi1_scaled = if lo1.is_finite() {
                    lo1 / alpha
                } else {
                    f64::INFINITY
                };
                (
                    if lo2.is_finite() && lo1_scaled.is_finite() {
                        lo2.max(lo1_scaled)
                    } else if lo2.is_finite() {
                        lo2
                    } else {
                        lo1_scaled
                    },
                    if hi2.is_finite() && hi1_scaled.is_finite() {
                        hi2.min(hi1_scaled)
                    } else if hi2.is_finite() {
                        hi2
                    } else {
                        hi1_scaled
                    },
                )
            };

            // Check feasibility.
            if merged_lo > merged_hi + BOUND_TOL {
                return Err(PresolveError::Infeasible);
            }

            // Keep row2 with merged bounds, remove row1.
            if let Some(dirty) = &mut pp.dirty {
                dirty.push(i2);
            }
            pp.row_lower[i2] = merged_lo;
            pp.row_upper[i2] = merged_hi;

            stack.push(PostsolveStep::ParallelRow {
                row_removed: i1,
                row_kept: i2,
                scale: alpha,
                lower_from_removed: merged_lo > lo2,
                upper_from_removed: merged_hi < hi2,
            });

            pp.delete_row(i1);
            count += 1;
        }
        bucket.retain(|&i| !pp.row_deleted[i]);
        if !pp.row_deleted[i2] {
            bucket.push(i2);
        }
    }

    Ok(count)
}

/// Native closed-loop binary probing inside presolve:
/// Probes up to 256 high-degree unfixed binary variables (`x_j = 0` vs `x_j = 1`)
/// using outward-rounded row activities. If one branch is infeasible, fixes `x_j`
/// to the surviving value; if both branches tighten a neighbor's bound, installs
/// the globally valid `max(ub0, ub1)` / `min(lb0, lb1)` tightening.
pub fn probe_binaries(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    if pp.ncols > 200_000 || pp.entries.len() > 2_000_000 {
        return Ok(0);
    }
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for j in 0..pp.ncols {
        if pp.col_deleted[j] || pp.integrality[j] == Integrality::Continuous {
            continue;
        }
        if (pp.col_lower[j] - 0.0).abs() <= 1e-9 && (pp.col_upper[j] - 1.0).abs() <= 1e-9 {
            let deg = pp.col_nnz(j);
            if deg >= 2 && deg <= 128 {
                candidates.push((deg, j));
            }
        }
    }
    if candidates.is_empty() {
        return Ok(0);
    }
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    candidates.truncate(256);

    let mut changes = 0usize;
    let mut work_rows: Vec<(usize, f64)> = Vec::with_capacity(64);
    let mut ub0_map: HashMap<usize, f64> = HashMap::new();
    let mut lb0_map: HashMap<usize, f64> = HashMap::new();

    for &(_, j) in &candidates {
        pp.check_time(j)?;
        if pp.col_deleted[j] || (pp.col_upper[j] - pp.col_lower[j]) <= 1e-9 {
            continue;
        }
        work_rows.clear();
        for (r, a) in pp.col_iter(j) {
            if !pp.row_deleted[r] && a != 0.0 && pp.row_nnz(r) <= 64 {
                work_rows.push((r, a));
            }
        }
        if work_rows.is_empty() {
            continue;
        }

        // Check feasibility of x_j = 0 and x_j = 1 against incident row activities.
        let mut feas = [true; 2];
        for side in 0..2usize {
            let val = side as f64;
            for &(r, a) in &work_rows {
                let (min_act, max_act) = pp.activity(r);
                // Contribution of x_j in [0, 1] to min_act is min(0, a), to max_act is max(0, a).
                let adj_min = if min_act.is_finite() {
                    min_act + a * val - a.min(0.0)
                } else {
                    min_act
                };
                let adj_max = if max_act.is_finite() {
                    max_act + a * val - a.max(0.0)
                } else {
                    max_act
                };
                if (pp.row_upper[r].is_finite() && adj_min > pp.row_upper[r] + 1e-6)
                    || (pp.row_lower[r].is_finite() && adj_max < pp.row_lower[r] - 1e-6)
                {
                    feas[side] = false;
                    break;
                }
            }
        }
        if !feas[0] && !feas[1] {
            return Err(PresolveError::Infeasible);
        }
        if !feas[0] || !feas[1] {
            let fixed = if feas[0] { 0.0 } else { 1.0 };
            let (old_lower, old_upper) = (pp.col_lower[j], pp.col_upper[j]);
            pp.col_lower[j] = fixed;
            pp.col_upper[j] = fixed;
            pp.bounds_changed(j);
            stack.push(PostsolveStep::CliqueFix {
                col: j,
                row: work_rows[0].0,
                old_lower,
                old_upper,
            });
            changes += 1;
            continue;
        }

        // Both sides feasible: look for common bound tightenings on neighbor variables.
        ub0_map.clear();
        lb0_map.clear();
        for &(r, a_j) in &work_rows {
            let (min_act, max_act) = pp.activity(r);
            let adj_min0 = if min_act.is_finite() {
                min_act - a_j.min(0.0)
            } else {
                continue;
            };
            let adj_max0 = if max_act.is_finite() {
                max_act - a_j.max(0.0)
            } else {
                f64::INFINITY
            };
            for (k, a_k) in pp.row_iter(r) {
                if k == j || pp.col_deleted[k] || a_k.abs() < 1e-12 {
                    continue;
                }
                let (lk, uk) = (pp.col_lower[k], pp.col_upper[k]);
                if !lk.is_finite() || !uk.is_finite() || uk - lk <= 1e-9 {
                    continue;
                }
                if pp.row_upper[r].is_finite() && adj_min0.is_finite() {
                    let slack = pp.row_upper[r] - adj_min0;
                    if a_k > 0.0 {
                        let mut cand = lk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand + 1e-6).floor();
                        }
                        if cand < uk - 1e-6 {
                            ub0_map
                                .entry(k)
                                .and_modify(|v| *v = v.min(cand))
                                .or_insert(cand);
                        }
                    } else {
                        let mut cand = uk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand - 1e-6).ceil();
                        }
                        if cand > lk + 1e-6 {
                            lb0_map
                                .entry(k)
                                .and_modify(|v| *v = v.max(cand))
                                .or_insert(cand);
                        }
                    }
                }
                if pp.row_lower[r].is_finite() && adj_max0.is_finite() {
                    let slack = pp.row_lower[r] - adj_max0;
                    if a_k > 0.0 {
                        let mut cand = uk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand - 1e-6).ceil();
                        }
                        if cand > lk + 1e-6 {
                            lb0_map
                                .entry(k)
                                .and_modify(|v| *v = v.max(cand))
                                .or_insert(cand);
                        }
                    } else {
                        let mut cand = lk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand + 1e-6).floor();
                        }
                        if cand < uk - 1e-6 {
                            ub0_map
                                .entry(k)
                                .and_modify(|v| *v = v.min(cand))
                                .or_insert(cand);
                        }
                    }
                }
            }
        }
        if ub0_map.is_empty() && lb0_map.is_empty() {
            continue;
        }
        let mut ub1_map: HashMap<usize, f64> = HashMap::new();
        let mut lb1_map: HashMap<usize, f64> = HashMap::new();
        for &(r, a_j) in &work_rows {
            let (min_act, max_act) = pp.activity(r);
            let adj_min1 = if min_act.is_finite() {
                min_act + a_j - a_j.min(0.0)
            } else {
                continue;
            };
            let adj_max1 = if max_act.is_finite() {
                max_act + a_j - a_j.max(0.0)
            } else {
                f64::INFINITY
            };
            for (k, a_k) in pp.row_iter(r) {
                if k == j || pp.col_deleted[k] || a_k.abs() < 1e-12 {
                    continue;
                }
                if !ub0_map.contains_key(&k) && !lb0_map.contains_key(&k) {
                    continue;
                }
                let (lk, uk) = (pp.col_lower[k], pp.col_upper[k]);
                if pp.row_upper[r].is_finite() && adj_min1.is_finite() {
                    let slack = pp.row_upper[r] - adj_min1;
                    if a_k > 0.0 && ub0_map.contains_key(&k) {
                        let mut cand = lk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand + 1e-6).floor();
                        }
                        ub1_map
                            .entry(k)
                            .and_modify(|v| *v = v.min(cand))
                            .or_insert(cand);
                    } else if a_k < 0.0 && lb0_map.contains_key(&k) {
                        let mut cand = uk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand - 1e-6).ceil();
                        }
                        lb1_map
                            .entry(k)
                            .and_modify(|v| *v = v.max(cand))
                            .or_insert(cand);
                    }
                }
                if pp.row_lower[r].is_finite() && adj_max1.is_finite() {
                    let slack = pp.row_lower[r] - adj_max1;
                    if a_k > 0.0 && lb0_map.contains_key(&k) {
                        let mut cand = uk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand - 1e-6).ceil();
                        }
                        lb1_map
                            .entry(k)
                            .and_modify(|v| *v = v.max(cand))
                            .or_insert(cand);
                    } else if a_k < 0.0 && ub0_map.contains_key(&k) {
                        let mut cand = lk + slack / a_k;
                        if pp.integrality[k] != Integrality::Continuous {
                            cand = (cand + 1e-6).floor();
                        }
                        ub1_map
                            .entry(k)
                            .and_modify(|v| *v = v.min(cand))
                            .or_insert(cand);
                    }
                }
            }
        }
        for (k, ub0) in &ub0_map {
            if let Some(&ub1) = ub1_map.get(k) {
                let new_ub = ub0.max(ub1);
                if new_ub < pp.col_upper[*k] - 1e-6 {
                    if new_ub < pp.col_lower[*k] - 1e-6 {
                        return Err(PresolveError::Infeasible);
                    }
                    let old_lo = pp.col_lower[*k];
                    let old_hi = pp.col_upper[*k];
                    pp.col_upper[*k] = new_ub.max(old_lo);
                    pp.bounds_changed(*k);
                    stack.push(PostsolveStep::CliqueFix {
                        col: *k,
                        row: work_rows[0].0,
                        old_lower: old_lo,
                        old_upper: old_hi,
                    });
                    changes += 1;
                }
            }
        }
        for (k, lb0) in &lb0_map {
            if let Some(&lb1) = lb1_map.get(k) {
                let new_lb = lb0.min(lb1);
                if new_lb > pp.col_lower[*k] + 1e-6 {
                    if new_lb > pp.col_upper[*k] + 1e-6 {
                        return Err(PresolveError::Infeasible);
                    }
                    let old_lo = pp.col_lower[*k];
                    let old_hi = pp.col_upper[*k];
                    pp.col_lower[*k] = new_lb.min(old_hi);
                    pp.bounds_changed(*k);
                    stack.push(PostsolveStep::CliqueFix {
                        col: *k,
                        row: work_rows[0].0,
                        old_lower: old_lo,
                        old_upper: old_hi,
                    });
                    changes += 1;
                }
            }
        }
    }
    Ok(changes)
}

#[inline]
fn clique_lists_intersect(a: &[usize], b: &[usize]) -> bool {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    !large.is_empty()
        && small
            .iter()
            .take(32)
            .any(|id| large.binary_search(id).is_ok())
}

/// Mixed-integer clique-activity fixing (HiGHS/SCIP-style clique probing).
///
/// Extracts binary cliques (`sum w_k lit_k <= cap` where `min1 + min2 > cap`)
/// from set-packing / set-partitioning / knapsack rows up to 2048 nonzeros,
/// then scans all rows (including mixed-integer big-M / time-window rows with
/// continuous variables) up to 64 nonzeros. For each unfixed binary literal
/// `lit_q` in row `r`, setting `lit_q = 1` forces every conflicting literal
/// `lit_p` in the same row to `0`; if the resulting row activity bound
/// violates `row_lower[r]` or `row_upper[r]`, `lit_q` is fixed to `0`.
pub fn clique_activity_fixings(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    if pp.ncols > 200_000 || pp.entries.len() > 2_000_000 {
        return Ok(0);
    }

    // 1. Collect binary cliques across rows up to 2048 nonzeros.
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); 2 * pp.ncols];
    let mut lits: Vec<(usize, f64)> = Vec::with_capacity(64);
    let mut num_cliques = 0usize;

    for i in 0..pp.nrows {
        pp.check_time(i)?;
        let nnz = pp.row_nnz(i);
        if pp.row_deleted[i] || !(2..=2048).contains(&nnz) {
            continue;
        }
        for sign in [1.0_f64, -1.0_f64] {
            let rhs = if sign > 0.0 {
                pp.row_upper[i]
            } else {
                -pp.row_lower[i]
            };
            if !rhs.is_finite() {
                continue;
            }
            lits.clear();
            let mut cap = rhs;
            let mut ok = true;
            let mut first = f64::INFINITY;
            let mut second = f64::INFINITY;
            for (j, a) in pp.row_iter(i) {
                if pp.col_deleted[j] || a == 0.0 {
                    continue;
                }
                if pp.integrality[j] == Integrality::Continuous
                    || pp.col_lower[j] < -1e-9
                    || pp.col_upper[j] > 1.0 + 1e-9
                    || !a.is_finite()
                {
                    ok = false;
                    break;
                }
                if pp.col_upper[j] - pp.col_lower[j] <= 1e-9 {
                    // Fixed binary: fold into RHS.
                    cap -= sign * a * pp.col_lower[j];
                    continue;
                }
                let neg = sign * a < 0.0;
                let w = a.abs();
                if neg {
                    cap += w;
                }
                if w < first {
                    second = first;
                    first = w;
                } else if w < second {
                    second = w;
                }
                lits.push((2 * j + usize::from(neg), w));
            }
            if !ok || lits.len() < 2 {
                continue;
            }
            let tol = 1e-6 * cap.abs().max(first).max(1.0);
            if first + second > cap + tol {
                for &(lit, _) in &lits {
                    groups[lit].push(num_cliques);
                }
                num_cliques += 1;
            }
        }
    }

    if num_cliques == 0 {
        return Ok(0);
    }

    // 2. Scan mixed-integer rows and fix binaries whose clique implications
    //    make the row infeasible.
    let mut changes = 0usize;
    let mut bins: Vec<(usize, f64)> = Vec::with_capacity(32);

    for r in 0..pp.nrows {
        pp.check_time(r)?;
        let nnz = pp.row_nnz(r);
        if pp.row_deleted[r] || !(2..=64).contains(&nnz) {
            continue;
        }
        let row_lo = pp.row_lower[r];
        let row_hi = pp.row_upper[r];
        if !row_lo.is_finite() && !row_hi.is_finite() {
            continue;
        }
        bins.clear();
        for (j, a) in pp.row_iter(r) {
            if !pp.col_deleted[j]
                && a != 0.0
                && pp.integrality[j] != Integrality::Continuous
                && (pp.col_lower[j] - 0.0).abs() <= 1e-9
                && (pp.col_upper[j] - 1.0).abs() <= 1e-9
            {
                bins.push((j, a));
            }
        }
        if bins.len() < 2 {
            continue;
        }

        let (mut min_act, mut max_act) = pp.activity(r);
        if !min_act.is_finite() && !max_act.is_finite() {
            continue;
        }

        for idx in 0..bins.len() {
            let (q, a_q) = bins[idx];
            if pp.col_deleted[q] || (pp.col_upper[q] - pp.col_lower[q]) <= 1e-9 {
                continue;
            }
            for side in 0..2usize {
                // side == 0 -> test x_q = 1 (lit = 2*q); side == 1 -> test x_q = 0 (lit = 2*q + 1)
                let lit_q = 2 * q + side;
                if groups[lit_q].is_empty() {
                    continue;
                }
                let val_q = if side == 0 { 1.0 } else { 0.0 };
                let mut adj_max = if max_act.is_finite() {
                    max_act + a_q * val_q - a_q.max(0.0)
                } else {
                    max_act
                };
                let mut adj_min = if min_act.is_finite() {
                    min_act + a_q * val_q - a_q.min(0.0)
                } else {
                    min_act
                };
                let mut contradiction = false;
                let mut touched_neighbor = false;

                for &(p, a_p) in &bins {
                    if p == q || pp.col_deleted[p] || (pp.col_upper[p] - pp.col_lower[p]) <= 1e-9 {
                        continue;
                    }
                    let forbid_1 = clique_lists_intersect(&groups[lit_q], &groups[2 * p]);
                    let forbid_0 = clique_lists_intersect(&groups[lit_q], &groups[2 * p + 1]);
                    if forbid_1 && forbid_0 {
                        contradiction = true;
                        break;
                    } else if forbid_1 {
                        // x_p forced to 0
                        touched_neighbor = true;
                        if adj_max.is_finite() {
                            adj_max -= a_p.max(0.0);
                        }
                        if adj_min.is_finite() {
                            adj_min -= a_p.min(0.0);
                        }
                    } else if forbid_0 {
                        // x_p forced to 1
                        touched_neighbor = true;
                        if adj_max.is_finite() {
                            adj_max += a_p - a_p.max(0.0);
                        }
                        if adj_min.is_finite() {
                            adj_min += a_p - a_p.min(0.0);
                        }
                    }
                }

                if !contradiction && !touched_neighbor {
                    continue;
                }

                let lo_tol = 1e-5 * row_lo.abs().max(max_act.abs()).max(1.0);
                let hi_tol = 1e-5 * row_hi.abs().max(min_act.abs()).max(1.0);
                let infeas = contradiction
                    || (row_lo.is_finite() && adj_max.is_finite() && adj_max < row_lo - lo_tol)
                    || (row_hi.is_finite() && adj_min.is_finite() && adj_min > row_hi + hi_tol);
                if infeas {
                    let fixed = if side == 0 { 0.0 } else { 1.0 };
                    if fixed < pp.col_lower[q] - 1e-9 || fixed > pp.col_upper[q] + 1e-9 {
                        return Err(PresolveError::Infeasible);
                    }
                    let (old_lower, old_upper) = (pp.col_lower[q], pp.col_upper[q]);
                    pp.col_lower[q] = fixed;
                    pp.col_upper[q] = fixed;
                    pp.bounds_changed(q);
                    stack.push(PostsolveStep::CliqueFix {
                        col: q,
                        row: r,
                        old_lower,
                        old_upper,
                    });
                    changes += 1;
                    let (new_min, new_max) = pp.activity(r);
                    min_act = new_min;
                    max_act = new_max;
                    break;
                }
            }
        }
    }

    Ok(changes)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Certify target = scale * source + residual. A relative tolerance
/// identifies candidates only. A small residual on an unbounded column
/// can change feasibility by an arbitrary amount.
fn implied_by_scaled_row(
    pp: &PresolveProblem,
    target: usize,
    source: usize,
    row: &[(usize, f64)],
    other: &[(usize, f64)],
) -> bool {
    let scale = row[0].1 / other[0].1;
    if !scale.is_normal() {
        return false;
    }
    let (lo, hi) = if scale > 0. {
        (pp.row_lower[source], pp.row_upper[source])
    } else {
        (pp.row_upper[source], pp.row_lower[source])
    };
    let mut lower = (lo * scale).next_down();
    let mut upper = (hi * scale).next_up();
    for (&(j, x), &(_, y)) in row.iter().zip(other) {
        let diff = (-scale).mul_add(y, x);
        if !diff.is_finite() || diff.abs() > 1e-12 * x.abs() {
            return false;
        }
        // If the product of the two least significant bits is at least
        // one subnormal unit, a zero fused residual is exact.
        if diff == 0. && exact_product_resolution(scale, y) {
            continue;
        }
        let l = pp.col_lower[j];
        let u = pp.col_upper[j];
        if !l.is_finite() || !u.is_finite() {
            return false;
        }
        let a = diff.next_down();
        let b = diff.next_up();
        let terms = [a * l, a * u, b * l, b * u];
        if terms.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let min = terms.into_iter().fold(f64::INFINITY, f64::min);
        let max = terms.into_iter().fold(f64::NEG_INFINITY, f64::max);
        lower = (lower + min.next_down()).next_down();
        upper = (upper + max.next_up()).next_up();
    }
    lower >= pp.row_lower[target] && upper <= pp.row_upper[target]
}

fn exact_product_resolution(a: f64, b: f64) -> bool {
    let exponent = |v: f64| ((v.to_bits() >> 52) & 0x7ff).max(1) as i32 - 1023 - 52;
    exponent(a) + exponent(b) >= -1074
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PresolveProblem;
    use crate::tests::make_lp;

    #[test]
    fn near_parallel_requires_a_valid_whole_box_enclosure() {
        for scale in [2., -2.] {
            for (radius, expected) in [(1., 1), (1e12, 0), (f64::INFINITY, 0)] {
                let p = make_lp(
                    2,
                    2,
                    &[
                        (0, 0, 1.),
                        (0, 1, 1.),
                        (1, 0, scale),
                        (1, 1, scale * 1.0000000000005),
                    ],
                    vec![0.; 2],
                    vec![-radius; 2],
                    vec![radius; 2],
                    vec![-1., -2.01],
                    vec![1., 2.01],
                );
                let mut pp = PresolveProblem::from_lp(&p);
                let mut log = vec![];
                assert_eq!(
                    detect_parallel_rows(&mut pp, &mut log).unwrap(),
                    expected,
                    "radius={radius} scale={scale}"
                );
                if expected == 1 {
                    assert!(pp.row_deleted[1] && !pp.row_deleted[0]);
                }
            }
        }
    }

    #[test]
    fn proportional_rows_separated_by_a_near_collision() {
        // Unbounded domains make even a tiny coefficient error material.
        let lp = make_lp(
            3,
            2,
            &[
                (0, 0, 1.),
                (0, 1, 1.),
                (1, 0, 1.),
                (1, 1, 1. + 1e-12),
                (2, 0, 2.),
                (2, 1, 2.),
            ],
            vec![0.; 2],
            vec![f64::NEG_INFINITY; 2],
            vec![f64::INFINITY; 2],
            vec![1., 0., 0.],
            vec![5., 4., 8.],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        assert_eq!(detect_parallel_rows(&mut pp, &mut Vec::new()).unwrap(), 1);
        assert!(!pp.row_deleted[1]);
        assert_eq!((pp.row_lower[2], pp.row_upper[2]), (2., 8.));
    }

    #[test]
    fn test_dominated_empty_column_positive_cost() {
        // x0 has no constraints, cost = 5 (minimize => fix at lower bound)
        // x1 has a constraint
        let lp = make_lp(
            1,
            2,
            &[(0, 1, 1.0)], // only x1 in constraint
            vec![5.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_dominated_columns(&mut pp, &mut stack).unwrap();
        assert!(n >= 1);
        assert!(pp.col_deleted[0]);
        // Should be fixed at lower bound 0
        match &stack[0] {
            PostsolveStep::DominatedColumn { col, value } => {
                assert_eq!(*col, 0);
                assert!((value - 0.0).abs() < FEAS_TOL);
            }
            _ => panic!("expected DominatedColumn"),
        }
    }

    #[test]
    fn test_dominated_empty_column_negative_cost() {
        // x0 has no constraints, cost = -3 (minimize => fix at upper bound)
        let lp = make_lp(
            1,
            2,
            &[(0, 1, 1.0)],
            vec![-3.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_dominated_columns(&mut pp, &mut stack).unwrap();
        assert!(n >= 1);
        assert!(pp.col_deleted[0]);
        match &stack[0] {
            PostsolveStep::DominatedColumn { col, value } => {
                assert_eq!(*col, 0);
                assert!((value - 10.0).abs() < FEAS_TOL);
            }
            _ => panic!("expected DominatedColumn"),
        }
    }

    #[test]
    fn tiny_cost_can_have_large_or_unbounded_effect() {
        for upper in [1e16, f64::INFINITY] {
            let lp = make_lp(
                0,
                1,
                &[],
                vec![-1e-12],
                vec![0.],
                vec![upper],
                vec![],
                vec![],
            );
            let mut pp = PresolveProblem::from_lp(&lp);
            let mut stack = Vec::new();
            detect_dominated_columns(&mut pp, &mut stack).unwrap();
            if upper.is_finite() {
                assert_eq!(pp.obj_offset, -10000.);
                assert!(pp.col_deleted[0]);
            } else {
                assert!(!pp.col_deleted[0]);
                assert!(stack.is_empty());
            }
        }
    }

    #[test]
    fn test_dominated_empty_column_zero_cost() {
        // x0 has no constraints, cost = 0 => fix at lower bound
        let lp = make_lp(
            1,
            2,
            &[(0, 1, 1.0)],
            vec![0.0, 1.0],
            vec![2.0, 0.0],
            vec![10.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_dominated_columns(&mut pp, &mut stack).unwrap();
        assert!(n >= 1);
        assert!(pp.col_deleted[0]);
    }

    #[test]
    fn price_follows_the_binding_side_through_scaled_parallel_merges() {
        // For a = x + y, intersect 2a in [4, 20], -3a in [-18, 0],
        // and a in [0, 9]. The effective interval is [2, 6].
        let lp = make_lp(
            3,
            2,
            &[
                (0, 0, 2.),
                (0, 1, 2.),
                (1, 0, -3.),
                (1, 1, -3.),
                (2, 0, 1.),
                (2, 1, 1.),
            ],
            vec![1., 1.],
            vec![0., 0.],
            vec![20., 20.],
            vec![4., -18., 0.],
            vec![20., 0., 9.],
        );
        let ps = crate::Presolver {
            max_passes: 1,
            enable_bound_tightening: false,
            enable_dominated: false,
            enable_doubletons: false,
            enable_redundant_rows: false,
        }
        .presolve(&lp);
        assert_eq!(ps.reduced.num_rows, 1);
        let scale = ps.reduced.a_matrix.col_slice(0).1[0];
        for (price, expected) in [(6., [3., 0., 0.]), (-6., [0., 2., 0.])] {
            let v = price / scale;
            let y = ps.standard_price_hint(3, &[v.min(0.), -v.max(0.)]).unwrap();
            assert_eq!(y, expected);
        }
    }

    #[test]
    fn test_parallel_rows_basic() {
        // Row 0: x0 + x1 <= 10
        // Row 1: 2*x0 + 2*x1 <= 30 (parallel, row1 = 2 * row0 scaled => row0 is tighter)
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![100.0, 100.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![10.0, 30.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_parallel_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        // One row should be removed.
        let deleted: usize = pp.row_deleted.iter().filter(|&&d| d).count();
        assert_eq!(deleted, 1);
    }

    #[test]
    fn test_parallel_rows_infeasible() {
        // Row 0: x0 + x1 <= 5
        // Row 1: 2*x0 + 2*x1 >= 20 => x0 + x1 >= 10
        // Combined: 10 <= x0 + x1 <= 5 => infeasible
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 2.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![100.0, 100.0],
            vec![f64::NEG_INFINITY, 20.0],
            vec![5.0, f64::INFINITY],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let result = detect_parallel_rows(&mut pp, &mut stack);
        assert!(result.is_err());
    }

    #[test]
    fn test_no_parallel_rows() {
        // Two non-parallel rows
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 2.0), (1, 0, 3.0), (1, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![100.0, 100.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![10.0, 10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_parallel_rows(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn test_dominated_col_with_compatible_constraints() {
        // x0 with cost=1 (minimize, want lower bound=0)
        // Row 0: x0 <= 10 (only upper bound, positive coeff -> decreasing x0 helps)
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 1.0)],
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_dominated_columns(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert!(pp.col_deleted[0]);
    }

    #[test]
    fn test_dominated_col_not_fixable_with_equality() {
        // x0 with cost=1 (minimize, want lower bound)
        // Row 0: x0 = 5 (equality -- can't just fix at 0)
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 1.0)],
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![5.0],
            vec![5.0],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();

        let n = detect_dominated_columns(&mut pp, &mut stack).unwrap();
        // Should NOT fix because the row is an equality (has both finite bounds)
        assert_eq!(n, 0);
    }

    #[test]
    fn test_clique_activity_fixings_mixed_integer_row() {
        // Row 0 (clique): x0 + x1 <= 1  (x0, x1 binary)
        // Row 1 (mixed-integer big-M): 20*x0 - 60*x1 - t0 + t1 >= -35
        //   with t0 in [25, 35], t1 in [20, 27]
        // Naive max_act = 20 - 0 - 25 + 27 = 22 >= -35 (cannot fix x1 without clique).
        // With clique x0 + x1 <= 1: x1 = 1 forces x0 = 0 => max_act = -60 - 25 + 27 = -58 < -35
        // => x1 MUST be 0!
        let mut lp = make_lp(
            2,
            4,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (1, 0, 20.0),
                (1, 1, -60.0),
                (1, 2, -1.0),
                (1, 3, 1.0),
            ],
            vec![1.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 25.0, 20.0],
            vec![1.0, 1.0, 35.0, 27.0],
            vec![f64::NEG_INFINITY, -35.0],
            vec![1.0, f64::INFINITY],
        );
        lp.integrality = vec![
            Integrality::Binary,
            Integrality::Binary,
            Integrality::Continuous,
            Integrality::Continuous,
        ];
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();
        let n = clique_activity_fixings(&mut pp, &mut stack).unwrap();
        assert_eq!(n, 1);
        assert_eq!(pp.col_lower[1], 0.0);
        assert_eq!(pp.col_upper[1], 0.0);
        // x0 remains free in [0, 1]
        assert_eq!(pp.col_lower[0], 0.0);
        assert_eq!(pp.col_upper[0], 1.0);
    }
}
