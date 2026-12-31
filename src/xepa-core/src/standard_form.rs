//! Standard form conversion for LP problems.
//!
//! Converts a general [`LpProblem`] (with inequalities, variable bounds, free
//! variables) into standard form: `min c^T x, Ax = b, x >= 0`.
//!
//! This module is used by both the IPM solver (for direct LP solving) and the
//! MIP solver (for LP relaxation solving at each branch-and-bound node).

use crate::lp::{LpProblem, ObjSense};
use crate::sparse::CscMatrix;

/// A linear program in standard form: min c^T x, Ax = b, x >= 0.
///
/// Produced by [`to_standard_form`] from a general [`LpProblem`] that may have
/// inequality constraints and arbitrary variable bounds.
pub struct StandardFormLP<M = CscMatrix> {
    /// Constraint matrix with slack/surplus columns appended.
    pub a: M,
    /// Right-hand side (equality constraints).
    pub b: Vec<f64>,
    /// Objective coefficients (extended with zeros for slack/split variables).
    pub c: Vec<f64>,
    /// Shift applied to each original variable: x_orig = x_std + shift.
    pub var_shift: Vec<f64>,
    /// Constant added to the objective due to variable shifting: c^T * shift.
    pub obj_offset: f64,
    /// Number of original variables (before slacks / splits).
    pub n_original: usize,
    /// For each original variable, how it was mapped:
    ///   Some((idx_plus, idx_minus)) for free-variable splits,
    ///   None for shifted variables (standard-form index == original index).
    pub free_split: Vec<Option<(usize, usize)>>,
    /// Whether the objective was negated (maximize -> minimize).
    pub negated_obj: bool,
}

impl<M> StandardFormLP<M> {
    /// Transfer the matrix into a solver representation, keeping all
    /// variable and objective recovery metadata attached to the same LP.
    pub fn into_matrix<N: From<M>>(self) -> StandardFormLP<N> {
        StandardFormLP {
            a: N::from(self.a),
            b: self.b,
            c: self.c,
            var_shift: self.var_shift,
            obj_offset: self.obj_offset,
            n_original: self.n_original,
            free_split: self.free_split,
            negated_obj: self.negated_obj,
        }
    }

    /// Recover the original-space solution from a standard-form solution vector.
    pub fn recover_original_solution(&self, x_std: &[f64]) -> Vec<f64> {
        let mut x_orig = vec![0.0_f64; self.n_original];
        for j in 0..self.n_original {
            if let Some((plus, minus)) = self.free_split[j] {
                x_orig[j] = x_std[plus] - x_std[minus];
            } else {
                x_orig[j] = x_std[j] + self.var_shift[j];
            }
        }
        x_orig
    }

    /// Compute the original-space objective from a standard-form primal objective.
    ///
    /// Given `primal_obj = c_std^T x_std`, this returns the objective in the
    /// original problem space (accounting for shift offset, negation, and problem offset).
    pub fn recover_original_objective(&self, primal_obj: f64, problem_offset: f64) -> f64 {
        let mut obj = primal_obj + self.obj_offset;
        if self.negated_obj {
            obj = -obj;
        }
        obj + problem_offset
    }
}

/// Convert a general [`LpProblem`] to standard form for the IPM solver.
///
/// The conversion handles:
/// 1. **Variable shifts**: if col_lower > -inf and != 0, shift x' = x - lb so x' >= 0.
/// 2. **Free variables**: if col_lower == -inf, split x = x+ - x-, both >= 0.
/// 3. **Finite upper bounds**: add constraint x' + s = ub' (with slack s >= 0).
/// 4. **Inequality constraints**: add slack variables to convert <= and >= to =.
/// 5. **Ranged constraints**: split into upper-bound and lower-bound rows.
/// 6. **Maximize**: negate objective to convert to minimization.
pub fn to_standard_form(problem: &LpProblem) -> StandardFormLP {
    to_standard_form_with_bounds(problem, &problem.col_lower, &problem.col_upper)
}

/// Convert to standard form with custom variable bounds.
///
/// This variant allows overriding the variable bounds from the problem,
/// which is used by the MIP solver to apply branching bound changes.
pub fn to_standard_form_with_bounds(
    problem: &LpProblem,
    col_lower: &[f64],
    col_upper: &[f64],
) -> StandardFormLP {
    let n = problem.num_cols;
    let mut shift = vec![0.; n];
    let mut free_split = vec![None; n];
    let mut c = Vec::with_capacity(n);
    let mut obj_offset = 0.;
    let negated_obj = problem.sense == ObjSense::Maximize;
    let sign = if negated_obj { -1. } else { 1. };
    for j in 0..n {
        let cost = sign * problem.cost[j];
        c.push(cost);
        if col_lower[j].is_finite() {
            shift[j] = col_lower[j];
            if shift[j] != 0. {
                obj_offset += cost * shift[j];
            }
        }
    }
    // Keep the positive part in its original column. Append negative
    // parts in original order, before all row and variable slacks.
    for j in 0..n {
        if !col_lower[j].is_finite() {
            free_split[j] = Some((j, c.len()));
            c.push(-c[j]);
        }
    }

    // Record the destination of each row once. A range contributes
    // the upper side followed by the negated lower side. This ordering
    // also defines the dual map used by postsolve.
    struct Expansion {
        start: usize,
        upper: bool,
        lower: bool,
    }
    let a = &problem.a_matrix;
    let mut activity = vec![0.; problem.num_rows];
    if shift.iter().any(|&v| v != 0.) {
        a.matvec(&shift, &mut activity);
    }
    let mut b = Vec::with_capacity(problem.num_rows);
    let mut slack_rows = Vec::new();
    let mut rows = Vec::with_capacity(problem.num_rows);
    for (i, ax) in activity.into_iter().enumerate() {
        let lo = problem.row_lower[i];
        let hi = problem.row_upper[i];
        let equality = hi.is_finite() && lo.is_finite() && (hi - lo).abs() < 1e-15;
        let upper = hi.is_finite();
        let lower = lo.is_finite() && !equality;
        rows.push(Expansion {
            start: b.len(),
            upper,
            lower,
        });
        if upper {
            if !equality {
                slack_rows.push(b.len());
            }
            b.push(hi - ax);
        }
        if lower {
            slack_rows.push(b.len());
            b.push(-lo + ax);
        }
    }
    let first_bound = b.len();
    for j in 0..n {
        if col_upper[j].is_finite() {
            slack_rows.push(b.len());
            b.push(col_upper[j] - shift[j]);
        }
    }

    // Allocate the final CSC arrays directly. Counting first avoids
    // doubling peak storage on large ranged or free-variable problems.
    let mut entries = slack_rows.len();
    for j in 0..n {
        let mut length = usize::from(col_upper[j].is_finite());
        for &i in a.col_slice(j).0 {
            length += usize::from(rows[i].upper) + usize::from(rows[i].lower);
        }
        entries += length * (1 + usize::from(free_split[j].is_some()));
    }
    let mut ids = Vec::with_capacity(entries);
    let mut values = Vec::with_capacity(entries);
    let mut ptr = Vec::with_capacity(c.len() + slack_rows.len() + 1);
    ptr.push(0);
    let mut bound_row = first_bound;
    for j in 0..n {
        let (indices, coefficients) = a.col_slice(j);
        for (&i, &v) in indices.iter().zip(coefficients) {
            let r = &rows[i];
            if r.upper {
                ids.push(r.start);
                values.push(v);
            }
            if r.lower {
                ids.push(r.start + usize::from(r.upper));
                values.push(-v);
            }
        }
        if col_upper[j].is_finite() {
            ids.push(bound_row);
            values.push(1.);
            bound_row += 1;
        }
        ptr.push(ids.len());
    }
    for &(j, minus) in free_split.iter().flatten() {
        debug_assert_eq!(ptr.len(), minus + 1);
        for k in ptr[j]..ptr[j + 1] {
            ids.push(ids[k]);
            values.push(-values[k]);
        }
        ptr.push(ids.len());
    }
    c.resize(c.len() + slack_rows.len(), 0.);
    for i in slack_rows {
        ids.push(i);
        values.push(1.);
        ptr.push(ids.len());
    }
    debug_assert_eq!(entries, ids.len());
    debug_assert_eq!(ptr.len(), c.len() + 1);
    StandardFormLP {
        a: CscMatrix::compact_columns(ptr, ids, values, b.len()),
        b,
        c,
        var_shift: shift,
        obj_offset,
        n_original: n,
        free_split,
        negated_obj,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::CscMatrix;

    /// Simple LP: min x0 + x1, s.t. x0 + x1 <= 5, x0 >= 0, x1 >= 0
    fn simple_lp() -> LpProblem {
        let rows = vec![0, 0];
        let cols = vec![0, 1];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 2);

        LpProblem {
            name: "simple_lp".to_string(),
            num_rows: 1,
            num_cols: 2,
            a_matrix,
            cost: vec![1.0, 1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![10.0, 10.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![5.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["c0".into()],
            integrality: vec![
                crate::lp::Integrality::Continuous,
                crate::lp::Integrality::Continuous,
            ],
        }
    }

    #[test]
    fn free_column_range_and_shift_keep_original_dual_order() {
        let mut p = simple_lp();
        p.sense = ObjSense::Maximize;
        p.num_rows = 5;
        p.col_lower = vec![f64::NEG_INFINITY, -2.];
        p.col_upper = vec![7., f64::INFINITY];
        p.row_lower = vec![-1., 3., f64::NEG_INFINITY, 2., f64::NEG_INFINITY];
        p.row_upper = vec![5., 3., 6., f64::INFINITY, f64::INFINITY];
        p.a_matrix = CscMatrix::from_coo(
            &[0, 1, 2, 3, 4, 0, 1],
            &[0, 0, 0, 0, 0, 1, 1],
            &[2., 1., 3., 4., 9., 1., -1.],
            5,
            2,
        );
        let sf = to_standard_form(&p);
        assert_eq!(sf.b, [7., -1., 1., 6., -2., 7.]);
        assert_eq!(sf.c, [-1., -1., 1., 0., 0., 0., 0., 0.]);
        assert_eq!(sf.a.col_slice(0).1, [2., -2., 1., 3., -4., 1.]);
        assert_eq!(sf.a.col_slice(2).1, [-2., 2., -1., -3., 4., -1.]);
        for (j, row) in (3..8).zip([0, 1, 3, 4, 5]) {
            assert_eq!(sf.a.col_slice(j).0, [row]);
            assert_eq!(sf.a.col_slice(j).1, [1.]);
        }
        assert_eq!(sf.recover_original_solution(&[2., 3., 4.]), [-2., 1.]);
        assert_eq!(sf.recover_original_objective(-1., 0.), -1.);
    }

    #[test]
    fn standard_form_dimensions() {
        let lp = simple_lp();
        let sf = to_standard_form(&lp);

        // 2 original variables + 0 free splits + 1 row slack + 2 UB slacks = 5 vars
        assert_eq!(sf.c.len(), 5);
        // 1 constraint row + 2 UB rows = 3 rows
        assert_eq!(sf.b.len(), 3);
        assert_eq!(sf.n_original, 2);
        assert!(!sf.negated_obj);
    }

    #[test]
    fn standard_form_with_custom_bounds() {
        let lp = simple_lp();
        // Tighten x0 to [1, 3]
        let col_lower = vec![1.0, 0.0];
        let col_upper = vec![3.0, 10.0];
        let sf = to_standard_form_with_bounds(&lp, &col_lower, &col_upper);

        // var_shift[0] should be 1.0 (shifted to x' = x - 1)
        assert!((sf.var_shift[0] - 1.0).abs() < 1e-12);
        assert_eq!(sf.n_original, 2);
    }

    #[test]
    fn recover_solution_identity() {
        let lp = simple_lp();
        let sf = to_standard_form(&lp);

        // Standard-form solution [0, 0, slack1, slack2, slack3]
        // should recover to [0, 0] in original space
        let x_std = vec![0.0; sf.c.len()];
        let x_orig = sf.recover_original_solution(&x_std);
        assert_eq!(x_orig.len(), 2);
        assert!((x_orig[0]).abs() < 1e-12);
        assert!((x_orig[1]).abs() < 1e-12);
    }
}
