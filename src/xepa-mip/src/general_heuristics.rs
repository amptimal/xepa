//! General primal MILP heuristics (Q3D):
//! - **ZI-Rounding** (Wallace 2010): zero-infeasibility slack-bounded iterative rounding.
//! - **Shift-and-Propagate** (Berthold–Hendel): lock-initialized violation-minimizing
//!   integer coordinate shifts with continuous LP recourse repair.
//! - **Zero-Objective Feasibility** (`c = 0` LP + ZI-Rounding/Shift-and-Propagate)
//!   for finding first feasible incumbents on feasibility-hard MIPs.

use super::heuristics::{PrimalHeuristic, is_integer_feasible};
use xepa_core::{Integrality, LpProblem, ObjSense};

const INT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;

/// Wallace (2010) Zero-Infeasibility (ZI) Rounding heuristic.
///
/// Shifts fractional integer variables toward `floor(x_j)` or `ceil(x_j)` while
/// keeping every single constraint strictly within `[row_lower, row_upper]` using
/// exact incremental slack bounds `O(nnz)` per pass.
pub struct ZiRoundingHeuristic;

impl ZiRoundingHeuristic {
    pub fn new() -> Self {
        Self
    }
}

impl PrimalHeuristic for ZiRoundingHeuristic {
    fn name(&self) -> &str {
        "ZI-Rounding"
    }

    fn priority(&self) -> i32 {
        95
    }

    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        _incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let (m, n) = (problem.num_rows, problem.num_cols);
        if n == 0 || lp_solution.len() != n || problem.a_matrix.nnz() > 1_000_000 {
            return None;
        }
        let mut x = lp_solution.to_vec();
        let mut activity = vec![0.0_f64; m];
        problem.a_matrix.matvec(&x, &mut activity);

        // Verify LP starting point is row-feasible before slack-preserving shifts.
        for i in 0..m {
            if activity[i] < problem.row_lower[i] - FEAS_TOL
                || activity[i] > problem.row_upper[i] + FEAS_TOL
            {
                return None;
            }
        }

        // Collect fractional integer columns sorted by closeness to an integer.
        let mut frac_cols: Vec<usize> = (0..n)
            .filter(|&j| {
                problem.integrality[j] != Integrality::Continuous
                    && (x[j] - x[j].round()).abs() > INT_TOL
            })
            .collect();
        if frac_cols.is_empty() {
            return is_integer_feasible(problem, &x).then_some(x);
        }
        let obj_sign = if problem.sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };

        for _pass in 0..4 {
            frac_cols.sort_by(|&a, &b| {
                let fa = (x[a] - x[a].round()).abs();
                let fb = (x[b] - x[b].round()).abs();
                fa.total_cmp(&fb)
            });
            let mut moved = false;
            for &j in &frac_cols {
                let xj = x[j];
                let lo_target = xj.floor().max(problem.col_lower[j]);
                let hi_target = xj.ceil().min(problem.col_upper[j]);
                if (xj - xj.round()).abs() <= INT_TOL {
                    continue;
                }
                // Maximum safe upward (`delta_up >= 0`) and downward (`delta_dn >= 0`)
                // shift preserving all incident row bounds.
                let mut max_up = hi_target - xj;
                let mut max_dn = xj - lo_target;
                let (rows, vals) = problem.a_matrix.col_slice(j);
                for (&i, &a) in rows.iter().zip(vals.iter()) {
                    if a.abs() <= 1e-12 {
                        continue;
                    }
                    let slack_hi = (problem.row_upper[i] - activity[i]).max(0.0);
                    let slack_lo = (activity[i] - problem.row_lower[i]).max(0.0);
                    if a > 0.0 {
                        if problem.row_upper[i].is_finite() {
                            max_up = max_up.min(slack_hi / a);
                        }
                        if problem.row_lower[i].is_finite() {
                            max_dn = max_dn.min(slack_lo / a);
                        }
                    } else {
                        let a_abs = -a;
                        if problem.row_lower[i].is_finite() {
                            max_up = max_up.min(slack_lo / a_abs);
                        }
                        if problem.row_upper[i].is_finite() {
                            max_dn = max_dn.min(slack_hi / a_abs);
                        }
                    }
                }
                let can_up = max_up >= (hi_target - xj) - 1e-9;
                let can_dn = max_dn >= (xj - lo_target) - 1e-9;
                let delta = if can_up && can_dn {
                    // Both integer endpoints are zero-infeasibility safe: pick objective-improving one.
                    if obj_sign * problem.cost[j] < 0.0 {
                        hi_target - xj
                    } else {
                        lo_target - xj
                    }
                } else if can_up {
                    hi_target - xj
                } else if can_dn {
                    lo_target - xj
                } else if max_up > 1e-7 || max_dn > 1e-7 {
                    // Partial ZI shift toward whichever side makes more progress toward integrality.
                    if max_up >= max_dn {
                        max_up * 0.999999
                    } else {
                        -max_dn * 0.999999
                    }
                } else {
                    0.0
                };
                if delta.abs() > 1e-9 {
                    x[j] = (xj + delta).clamp(problem.col_lower[j], problem.col_upper[j]);
                    for (&i, &a) in rows.iter().zip(vals.iter()) {
                        activity[i] += a * delta;
                    }
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        // Final snap of near-integers and exact feasibility verification.
        for j in 0..n {
            if problem.integrality[j] != Integrality::Continuous
                && (x[j] - x[j].round()).abs() <= 1e-5
            {
                x[j] = x[j]
                    .round()
                    .clamp(problem.col_lower[j], problem.col_upper[j]);
            }
        }
        is_integer_feasible(problem, &x).then_some(x)
    }
}

/// Berthold–Hendel Shift-and-Propagate heuristic.
///
/// Initializes integer variables at their lock-favorable finite bound (or LP
/// rounded value) and greedily executes coordinate shifts that maximally reduce
/// total L1 constraint violation until a feasible integer solution is reached.
pub struct ShiftAndPropagateHeuristic;

impl ShiftAndPropagateHeuristic {
    pub fn new() -> Self {
        Self
    }
}

#[inline]
fn row_viol(act: f64, lo: f64, hi: f64) -> f64 {
    (lo - act).max(0.0) + (act - hi).max(0.0)
}

impl PrimalHeuristic for ShiftAndPropagateHeuristic {
    fn name(&self) -> &str {
        "ShiftAndPropagate"
    }

    fn priority(&self) -> i32 {
        72
    }

    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        _incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let (m, n) = (problem.num_rows, problem.num_cols);
        if n == 0 || m == 0 || lp_solution.len() != n || problem.a_matrix.nnz() > 250_000 {
            return None;
        }
        let int_cols: Vec<usize> = (0..n)
            .filter(|&j| {
                problem.integrality[j] != Integrality::Continuous
                    && problem.col_lower[j].is_finite()
                    && problem.col_upper[j].is_finite()
                    && problem.col_lower[j] < problem.col_upper[j]
            })
            .collect();
        if int_cols.is_empty() || int_cols.len() > 16_384 {
            return None;
        }

        // Start from nearest integer to LP solution (clamped to bounds), keeping
        // continuous variables at their LP values.
        let mut x = lp_solution.to_vec();
        for &j in &int_cols {
            x[j] = x[j]
                .round()
                .clamp(problem.col_lower[j].ceil(), problem.col_upper[j].floor());
        }
        let mut activity = vec![0.0_f64; m];
        problem.a_matrix.matvec(&x, &mut activity);
        let mut total_viol: f64 = (0..m)
            .map(|i| row_viol(activity[i], problem.row_lower[i], problem.row_upper[i]))
            .sum();
        if total_viol <= FEAS_TOL {
            return is_integer_feasible(problem, &x).then_some(x);
        }

        let max_steps = (int_cols.len() * 2).clamp(16, 128);
        let mut tabu = vec![0usize; n];
        for step in 1..=max_steps {
            if total_viol <= FEAS_TOL {
                break;
            }
            let mut best_gain = 1e-8_f64;
            let mut best_move: Option<(usize, f64)> = None;
            for &j in &int_cols {
                if tabu[j] > step {
                    continue;
                }
                let xj = x[j];
                let lo = problem.col_lower[j].ceil();
                let hi = problem.col_upper[j].floor();
                let (rows, vals) = problem.a_matrix.col_slice(j);
                // Propose step from the most violated incident row (plus +/- 1 steps).
                let mut cand_deltas = [0.0_f64; 3];
                let mut n_cand = 0usize;
                if xj + 1.0 <= hi {
                    cand_deltas[n_cand] = 1.0;
                    n_cand += 1;
                }
                if xj - 1.0 >= lo {
                    cand_deltas[n_cand] = -1.0;
                    n_cand += 1;
                }
                // Also test exact repair step for the worst violated incident row (for non-binary ints).
                if hi - lo > 1.5 {
                    let mut worst_v = 0.0_f64;
                    let mut repair_d = 0.0_f64;
                    for (&i, &a) in rows.iter().zip(vals.iter()) {
                        if a.abs() <= 1e-9 {
                            continue;
                        }
                        let v = row_viol(activity[i], problem.row_lower[i], problem.row_upper[i]);
                        if v > worst_v {
                            worst_v = v;
                            let target_act =
                                activity[i].clamp(problem.row_lower[i], problem.row_upper[i]);
                            let raw = ((target_act - activity[i]) / a).round();
                            let clamped = (xj + raw).clamp(lo, hi) - xj;
                            repair_d = clamped;
                        }
                    }
                    if repair_d.abs() > 1.5 {
                        cand_deltas[n_cand] = repair_d;
                        n_cand += 1;
                    }
                }
                for &d in &cand_deltas[..n_cand] {
                    let mut gain = 0.0_f64;
                    for (&i, &a) in rows.iter().zip(vals.iter()) {
                        let old_v =
                            row_viol(activity[i], problem.row_lower[i], problem.row_upper[i]);
                        let new_v = row_viol(
                            activity[i] + a * d,
                            problem.row_lower[i],
                            problem.row_upper[i],
                        );
                        gain += old_v - new_v;
                    }
                    if gain > best_gain {
                        best_gain = gain;
                        best_move = Some((j, d));
                    }
                }
            }
            let Some((j, d)) = best_move else {
                break;
            };
            x[j] += d;
            tabu[j] = step + 4;
            let (rows, vals) = problem.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(vals.iter()) {
                activity[i] += a * d;
            }
            total_viol = (total_viol - best_gain).max(0.0);
        }
        is_integer_feasible(problem, &x).then_some(x)
    }
}

/// Zero-Objective Feasibility heuristic: solves the LP relaxation with `c = 0`
/// (avoiding objective-driven boundary degeneracy on feasibility-hard MIPs) and
/// applies ZI-Rounding + Shift-and-Propagate to recover a first feasible incumbent.
pub(super) fn zero_objective_feasibility(
    problem: &LpProblem,
    time_limit_secs: f64,
) -> Option<Vec<f64>> {
    if problem.num_cols == 0
        || problem.num_rows == 0
        || problem.a_matrix.nnz() > 250_000
        || time_limit_secs <= 0.01
    {
        return None;
    }
    let mut zero_lp = problem.clone();
    zero_lp.cost.fill(0.0);
    zero_lp.offset = 0.0;
    let mut session = xepa_simplex::session::LpSession::new(zero_lp);
    let res = session.solve(xepa_simplex::SimplexConfig {
        time_limit: time_limit_secs.min(0.4),
        max_iterations: 8000,
        use_presolve: true,
        ..Default::default()
    });
    if res.status != xepa_simplex::SimplexStatus::Optimal || res.x.len() != problem.num_cols {
        return None;
    }
    if is_integer_feasible(problem, &res.x) {
        return Some(res.x);
    }
    if let Some(sol) = ZiRoundingHeuristic::new().run(problem, &res.x, None) {
        return Some(sol);
    }
    ShiftAndPropagateHeuristic::new().run(problem, &res.x, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    #[test]
    fn zi_rounding_finds_feasible_integer_from_fractional_lp_with_slack() {
        // min -x0 - x1
        // s.t. x0 + x1 <= 2.4, x0 in {0, 1}, x1 in {0, 1}
        // Fractional LP point (0.5, 0.5) has slack 1.4 -> ZI-Rounding shifts both to (1, 1)!
        let a = CscMatrix::from_coo(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2);
        let p = LpProblem {
            name: "zi".into(),
            num_rows: 1,
            num_cols: 2,
            a_matrix: a,
            cost: vec![-1.0, -1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![2.4],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary, Integrality::Binary],
        };
        let sol = ZiRoundingHeuristic::new()
            .run(&p, &[0.5, 0.5], None)
            .expect("ZI-Rounding should find feasible point");
        assert!(is_integer_feasible(&p, &sol));
        assert_eq!(sol, vec![1.0, 1.0]);
    }

    #[test]
    fn shift_and_propagate_repairs_infeasible_rounded_point() {
        // x0 + x1 + x2 >= 2, x0 + x1 <= 1, x0, x1, x2 in {0, 1}
        // Rounded LP (0.4, 0.4, 0.4) -> (0, 0, 0) violates first row by 2.
        // Shift-and-Propagate flips x2=1 and x0=1 -> (1, 0, 1) feasible!
        let a = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1],
            &[0, 1, 2, 0, 1],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            2,
            3,
        );
        let p = LpProblem {
            name: "sap".into(),
            num_rows: 2,
            num_cols: 3,
            a_matrix: a,
            cost: vec![1.0, 2.0, 1.0],
            col_lower: vec![0.0; 3],
            col_upper: vec![1.0; 3],
            row_lower: vec![2.0, f64::NEG_INFINITY],
            row_upper: vec![f64::INFINITY, 1.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary; 3],
        };
        let sol = ShiftAndPropagateHeuristic::new()
            .run(&p, &[0.4, 0.4, 0.4], None)
            .expect("Shift-and-Propagate should repair infeasible rounded point");
        assert!(is_integer_feasible(&p, &sol));
    }
}
