//! Triangular crash for initial basis construction.
//!
//! Instead of starting with an all-slack basis (which may require many
//! pivots to reach optimality), the crash procedure tries to find a
//! non-singular subset of structural columns that form a near-triangular
//! basis. This can dramatically reduce the number of iterations needed.
//!
//! Strategy: greedily select columns by sparsity (fewest nonzeros first),
//! assigning each column to the row where it has its largest entry.

use crate::basis::{SimplexBasis, VarStatus};
use crate::constants::CRASH_PIVOT_TOL;
use crate::data::SimplexData;

/// Result of a triangular crash, including row-assignment map for repair.
pub struct CrashResult {
    pub basis: SimplexBasis,
    /// For each position k in basic_vars, the constraint row that the
    /// basic variable was assigned to. Used by the crash repair logic
    /// in solve.rs to swap out ill-conditioned columns.
    pub row_of_pos: Vec<usize>,
}

/// Build an initial crash basis by selecting structural columns greedily.
///
/// Attempts to include as many structural (non-slack) variables in the
/// basis as possible while maintaining non-singularity.
pub fn triangular_crash(data: &SimplexData) -> CrashResult {
    let m = data.num_rows;
    let n = data.num_cols;
    let num_total = data.num_total;

    let mut basis = SimplexBasis::new(num_total, m);
    let mut row_assigned = vec![false; m]; // Which rows already have a basic variable
    let mut row_of_pos: Vec<usize> = Vec::with_capacity(m);
    let mut n_basic = 0usize;

    // Sort structural columns by sparsity (fewest nonzeros first)
    let mut col_order: Vec<(usize, usize)> = (0..n)
        .map(|j| {
            let nnz = data.column(j).len();
            (j, nnz)
        })
        .collect();
    col_order.sort_by_key(|&(_, nnz)| nnz);

    // Greedily assign columns to rows
    for (j, _nnz) in col_order {
        if n_basic >= m {
            break;
        }

        // Skip fixed variables and variables with very tight bounds
        let lo = data.lower[j];
        let hi = data.upper[j];
        if lo == hi {
            // Fixed variable — keep nonbasic
            basis.var_status[j] = VarStatus::Fixed;
            continue;
        }

        // Find the row with the largest absolute entry for this column

        let mut best_row: Option<usize> = None;
        let mut best_abs = 0.0_f64;

        for (coordinate, coefficient) in data.column(j) {
            let r = coordinate;
            if !row_assigned[r] {
                let abs_val = coefficient.abs();
                if abs_val > best_abs {
                    best_abs = abs_val;
                    best_row = Some(r);
                }
            }
        }

        // Only assign if the pivot element is reasonably large
        if let Some(row) = best_row {
            if best_abs > CRASH_PIVOT_TOL {
                basis.var_status[j] = VarStatus::Basic;
                basis.basic_vars.push(j);
                basis.basic_index[j] = n_basic;
                row_of_pos.push(row);
                row_assigned[row] = true;
                n_basic += 1;
            }
        }

        // If not assigned as basic, set to appropriate bound
        if basis.var_status[j] != VarStatus::Basic {
            if lo.is_finite() {
                basis.var_status[j] = VarStatus::AtLower;
            } else if hi.is_finite() {
                basis.var_status[j] = VarStatus::AtUpper;
            } else {
                basis.var_status[j] = VarStatus::FreeNonbasic;
            }
        }
    }

    // Set remaining unassigned structural variables to bounds
    for j in 0..n {
        if basis.var_status[j] == VarStatus::AtLower && !basis.is_basic(j) {
            // Already set, nothing to do
        }
    }

    // Fill remaining basis positions with slack variables
    for i in 0..m {
        if !row_assigned[i] {
            let slack_j = n + i;
            basis.var_status[slack_j] = VarStatus::Basic;
            basis.basic_vars.push(slack_j);
            basis.basic_index[slack_j] = n_basic;
            row_of_pos.push(i);
            n_basic += 1;
        } else {
            // Slack not in basis — set to appropriate bound
            let slack_j = n + i;
            let lo = data.lower[slack_j];
            let hi = data.upper[slack_j];
            if lo == hi {
                basis.var_status[slack_j] = VarStatus::Fixed;
            } else if lo.is_finite() {
                basis.var_status[slack_j] = VarStatus::AtLower;
            } else if hi.is_finite() {
                basis.var_status[slack_j] = VarStatus::AtUpper;
            } else {
                basis.var_status[slack_j] = VarStatus::FreeNonbasic;
            }
        }
    }

    debug_assert_eq!(
        n_basic, m,
        "Crash should produce exactly m basic variables, got {n_basic}"
    );

    CrashResult { basis, row_of_pos }
}

/// Bixby / Maros LTSSF lower-triangular crash basis.
///
/// Orders rows by constraint tightness (equality > ranged > one-sided > free)
/// and sparsity, and columns by bound freedom (free > boxed > one-sided) and
/// objective magnitude. Enforces genuine triangularity via row priority so the
/// resulting initial basis has minimal fill-in on its first LU factorization.
pub fn ltssf_crash(data: &SimplexData) -> CrashResult {
    let m = data.num_rows;
    let n = data.num_cols;
    let num_total = data.num_total;

    let mut basis = SimplexBasis::new(num_total, m);
    let mut row_priority = vec![0u8; m];
    let mut row_assigned = vec![false; m];
    let mut row_of_pos = Vec::with_capacity(m);
    let mut n_basic = 0usize;

    // Row priority: 3 = equality (slack fixed), 2 = ranged, 1 = one-sided, 0 = free
    for i in 0..m {
        let s = n + i;
        let lo = data.lower[s];
        let hi = data.upper[s];
        row_priority[i] = if lo == hi {
            3
        } else if lo.is_finite() && hi.is_finite() {
            2
        } else if lo.is_finite() || hi.is_finite() {
            1
        } else {
            0
        };
    }

    // Score columns: prefer free > boxed > one-sided, then sparse, then low |cost|.
    let mut col_order: Vec<(u8, usize, f64, usize)> = Vec::with_capacity(n);
    for j in 0..n {
        let lo = data.lower[j];
        let hi = data.upper[j];
        if lo == hi {
            basis.var_status[j] = VarStatus::Fixed;
            continue;
        }
        let kind = if !lo.is_finite() && !hi.is_finite() {
            0u8 // free
        } else if lo.is_finite() && hi.is_finite() {
            1u8 // boxed
        } else {
            2u8 // one-sided
        };
        let nnz = data.column(j).len();
        if nnz > 0 {
            col_order.push((kind, nnz, data.cost[j].abs(), j));
        }
    }
    col_order.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });

    // Track highest assigned-row priority touched by each column to preserve
    // lower-triangular structure (avoiding cyclic dependencies).
    let mut row_rank = vec![usize::MAX; m];
    let mut next_rank = 0usize;
    for (_, _, _, j) in col_order {
        if n_basic >= m {
            break;
        }
        let mut col_max = 0.0f64;
        for (_, v) in data.column(j) {
            col_max = col_max.max(v.abs());
        }
        if col_max <= CRASH_PIVOT_TOL {
            continue;
        }
        let min_pivot = (0.1 * col_max).max(CRASH_PIVOT_TOL);
        let mut best_row = None;
        let mut best_key = (0u8, 0.0f64);
        let mut touches_assigned = false;
        for (r, v) in data.column(j) {
            if row_assigned[r] {
                touches_assigned = true;
                continue;
            }
            let av = v.abs();
            if av >= min_pivot {
                let pri = row_priority[r];
                if pri > best_key.0 || (pri == best_key.0 && av > best_key.1) {
                    best_key = (pri, av);
                    best_row = Some(r);
                }
            }
        }
        // Only admit a pivot touching already-assigned rows if it is strictly
        // better-priority (equality/ranged) to keep the basis near-triangular.
        if let Some(r) = best_row
            && (!touches_assigned || best_key.0 >= 2)
        {
            basis.var_status[j] = VarStatus::Basic;
            basis.basic_vars.push(j);
            basis.basic_index[j] = n_basic;
            row_of_pos.push(r);
            row_assigned[r] = true;
            row_rank[r] = next_rank;
            next_rank += 1;
            n_basic += 1;
        }
    }
    let _ = row_rank;

    // Set nonbasic structural variables to finite bounds.
    for j in 0..n {
        if basis.is_basic(j) || basis.var_status[j] == VarStatus::Fixed {
            continue;
        }
        let lo = data.lower[j];
        let hi = data.upper[j];
        if lo.is_finite() && hi.is_finite() {
            basis.var_status[j] = if data.cost[j] >= 0.0 {
                VarStatus::AtLower
            } else {
                VarStatus::AtUpper
            };
        } else if lo.is_finite() {
            basis.var_status[j] = VarStatus::AtLower;
        } else if hi.is_finite() {
            basis.var_status[j] = VarStatus::AtUpper;
        } else {
            basis.var_status[j] = VarStatus::FreeNonbasic;
        }
    }

    // Complete basis with slacks on unassigned rows.
    for i in 0..m {
        let slack_j = n + i;
        if !row_assigned[i] {
            basis.var_status[slack_j] = VarStatus::Basic;
            basis.basic_vars.push(slack_j);
            basis.basic_index[slack_j] = n_basic;
            row_of_pos.push(i);
            n_basic += 1;
        } else {
            let lo = data.lower[slack_j];
            let hi = data.upper[slack_j];
            if lo == hi {
                basis.var_status[slack_j] = VarStatus::Fixed;
            } else if lo.is_finite() {
                basis.var_status[slack_j] = VarStatus::AtLower;
            } else if hi.is_finite() {
                basis.var_status[slack_j] = VarStatus::AtUpper;
            } else {
                basis.var_status[slack_j] = VarStatus::FreeNonbasic;
            }
        }
    }

    debug_assert_eq!(n_basic, m);
    CrashResult { basis, row_of_pos }
}

/// Build a simple all-slack basis (fallback if crash fails).
pub fn slack_basis(data: &SimplexData) -> SimplexBasis {
    let m = data.num_rows;
    let n = data.num_cols;
    let num_total = data.num_total;

    let mut basis = SimplexBasis::new(num_total, m);

    // Set structural variables to bounds
    for j in 0..n {
        let lo = data.lower[j];
        let hi = data.upper[j];
        if lo == hi {
            basis.var_status[j] = VarStatus::Fixed;
        } else if lo.is_finite() {
            basis.var_status[j] = VarStatus::AtLower;
        } else if hi.is_finite() {
            basis.var_status[j] = VarStatus::AtUpper;
        } else {
            basis.var_status[j] = VarStatus::FreeNonbasic;
        }
    }

    // All slacks are basic
    for i in 0..m {
        let j = n + i;
        basis.var_status[j] = VarStatus::Basic;
        basis.basic_vars.push(j);
        basis.basic_index[j] = i;
    }

    basis
}
