//! Full Primal Simplex Solver (Phase I + Phase II + Devex + Harris/BFRT).
//!
//! Solves the signed-slack LP `A x + s = 0, l <= (x, s) <= u` via:
//! - **Primal Phase I**: Minimizes the exact L1 sum of basic bound violations
//!   using dynamic piecewise-linear auxiliary costs (`+1` above upper, `-1`
//!   below lower, `0` feasible — zero big-M distortion).
//! - **Primal Devex Pricing**: Steepest-edge approximation with periodic
//!   reference-framework resets and exact `O(m)` drift guard.
//! - **Primal Harris Two-Pass + Bound Flipping (BFRT)**: Allows bounded
//!   entering variables to flip directly from lower to upper (or vice versa)
//!   without a basis change, and uses Harris tolerance for numerical stability.
//! - **Sparse LU + Hyper-Sparse FTRAN/BTRAN**: Reuses `xepa-simplex`'s
//!   `Markowitz` LU and `HyperWorkspace`.

use crate::basis::{SimplexBasis, VarStatus};
use crate::constants::{FIXED_BOUND_TOL, SINGULAR_TOL};
const PIVOT_TOL: f64 = 1e-9;
use crate::crash::{ltssf_crash, slack_basis};
use crate::data::SimplexData;
use crate::lu::hyper::HyperWorkspace;
use crate::lu::{SparseLU, markowitz};
use crate::solve::{SimplexConfig, SimplexResult, SimplexStatus, SimplexTiming};
use std::time::Instant;
use xepa_core::lp::{LpProblem, ObjSense};

/// Full standalone Primal Simplex solver.
pub struct PrimalSimplexSolver {
    pub config: SimplexConfig,
}

impl PrimalSimplexSolver {
    pub fn new(config: SimplexConfig) -> Self {
        Self { config }
    }

    pub fn with_defaults() -> Self {
        Self::new(SimplexConfig::default())
    }

    pub fn solve_lp(&self, problem: &LpProblem) -> SimplexResult {
        let start = Instant::now();
        let mut timing = SimplexTiming::default();
        let mut data = SimplexData::from_lp(problem);
        if problem.sense == ObjSense::Maximize {
            for c in &mut data.cost {
                *c = -*c;
            }
        }
        let m = data.num_rows;
        let n = data.num_cols;
        let n_total = data.num_total;

        // Handle 0-row box LP directly.
        if m == 0 {
            let mut x = vec![0.0; n];
            let mut obj = problem.offset;
            let mut basis = SimplexBasis::new(n_total, 0);
            for j in 0..n {
                let lo = data.lower[j];
                let hi = data.upper[j];
                if lo > hi + self.config.primal_tol {
                    return SimplexResult {
                        x: vec![0.0; n],
                        y: vec![],
                        objective: 0.0,
                        status: SimplexStatus::Infeasible,
                        iterations: 0,
                        basis,
                        solve_time: start.elapsed(),
                        timing,
                    };
                }
                let c = data.cost[j];
                if c > 0.0 {
                    if !lo.is_finite() {
                        return SimplexResult {
                            x: vec![0.0; n],
                            y: vec![],
                            objective: f64::NEG_INFINITY,
                            status: SimplexStatus::Unbounded,
                            iterations: 0,
                            basis,
                            solve_time: start.elapsed(),
                            timing,
                        };
                    }
                    x[j] = lo;
                    basis.var_status[j] = if (hi - lo).abs() < FIXED_BOUND_TOL {
                        VarStatus::Fixed
                    } else {
                        VarStatus::AtLower
                    };
                } else if c < 0.0 {
                    if !hi.is_finite() {
                        return SimplexResult {
                            x: vec![0.0; n],
                            y: vec![],
                            objective: f64::NEG_INFINITY,
                            status: SimplexStatus::Unbounded,
                            iterations: 0,
                            basis,
                            solve_time: start.elapsed(),
                            timing,
                        };
                    }
                    x[j] = hi;
                    basis.var_status[j] = if (hi - lo).abs() < FIXED_BOUND_TOL {
                        VarStatus::Fixed
                    } else {
                        VarStatus::AtUpper
                    };
                } else {
                    x[j] = if lo.is_finite() {
                        basis.var_status[j] = if (hi - lo).abs() < FIXED_BOUND_TOL {
                            VarStatus::Fixed
                        } else {
                            VarStatus::AtLower
                        };
                        lo
                    } else if hi.is_finite() {
                        basis.var_status[j] = VarStatus::AtUpper;
                        hi
                    } else {
                        basis.var_status[j] = VarStatus::FreeNonbasic;
                        0.0
                    };
                }
                let sign = if problem.sense == ObjSense::Maximize {
                    -1.0
                } else {
                    1.0
                };
                obj += sign * c * x[j];
            }
            return SimplexResult {
                x,
                y: vec![],
                objective: obj,
                status: SimplexStatus::Optimal,
                iterations: 0,
                basis,
                solve_time: start.elapsed(),
                timing,
            };
        }

        // Check trivial column bound infeasibility.
        for j in 0..n_total {
            if data.lower[j] > data.upper[j] + self.config.primal_tol {
                return SimplexResult {
                    x: vec![0.0; n],
                    y: vec![0.0; m],
                    objective: 0.0,
                    status: SimplexStatus::Infeasible,
                    iterations: 0,
                    basis: slack_basis(&data),
                    solve_time: start.elapsed(),
                    timing,
                };
            }
        }

        // Optional equilibration.
        let scaling = if self.config.equilibrate {
            let sc = crate::scaling::compute_scaling(&data);
            crate::scaling::apply_scaling(&mut data, &sc);
            Some(sc)
        } else {
            None
        };

        // Initial basis (LTSSF crash if requested, else all-slack).
        let mut basis = if self.config.use_crash {
            ltssf_crash(&data).basis
        } else {
            slack_basis(&data)
        };
        let mut lu = match self.factorize(&data, &mut basis) {
            Some(f) => f,
            None => {
                basis = slack_basis(&data);
                match self.factorize(&data, &mut basis) {
                    Some(f) => f,
                    None => {
                        return SimplexResult {
                            x: vec![0.0; n],
                            y: vec![0.0; m],
                            objective: 0.0,
                            status: SimplexStatus::NumericalError,
                            iterations: 0,
                            basis,
                            solve_time: start.elapsed(),
                            timing,
                        };
                    }
                }
            }
        };
        timing.refactorize_count += 1;

        let primal_tol = self.config.primal_tol;
        let dual_tol = self.config.dual_tol;
        let mut x = vec![0.0; n_total];
        let mut y = vec![0.0; m];
        let mut c_b = vec![0.0; m];
        let mut ws = HyperWorkspace::new(m);

        // Initialize nonbasic x values and compute basic x_B.
        self.recompute_primal(&data, &basis, &lu, &mut x);

        // Primal Devex weights & reference framework.
        let mut devex_w = vec![1.0f64; n_total];
        let mut in_ref = vec![false; n_total];
        for j in 0..n_total {
            if !basis.is_basic(j) {
                in_ref[j] = true;
            }
        }
        let mut devex_updates = 0usize;
        let devex_refresh_limit = (m / 100).max(25);

        let mut col_idx = Vec::new();
        let mut col_val = Vec::new();
        let mut alpha = vec![0.0; m];
        let mut alpha_sup = Vec::new();
        let mut rho = vec![0.0; m];
        let mut rho_sup = Vec::new();

        let max_updates = self.config.max_ft_updates.clamp(50, 250);
        let mut iterations = 0usize;
        let mut degenerate_streak = 0usize;
        let mut expand_tol = primal_tol;
        let mut status = SimplexStatus::IterationLimit;

        let mut phase1_cost = vec![0.0f64; n_total];

        while iterations < self.config.max_iterations {
            if iterations % 32 == 0
                && (xepa_core::execution::cancelled()
                    || start.elapsed().as_secs_f64() >= self.config.time_limit)
            {
                status = SimplexStatus::TimeLimit;
                break;
            }

            // Detect Phase I vs Phase II based on current basic bound violations.
            let mut sum_infeas = 0.0;
            let mut num_infeas = 0usize;
            for k in 0..m {
                let j = basis.basic_vars[k];
                let v = x[j];
                if v < data.lower[j] - primal_tol {
                    sum_infeas += data.lower[j] - v;
                    num_infeas += 1;
                    c_b[k] = -1.0;
                    phase1_cost[j] = -1.0;
                } else if v > data.upper[j] + primal_tol {
                    sum_infeas += v - data.upper[j];
                    num_infeas += 1;
                    c_b[k] = 1.0;
                    phase1_cost[j] = 1.0;
                } else {
                    c_b[k] = 0.0;
                    phase1_cost[j] = 0.0;
                }
            }
            let in_phase1 = num_infeas > 0;
            if !in_phase1 {
                for k in 0..m {
                    c_b[k] = data.cost[basis.basic_vars[k]];
                }
            }

            // Compute duals y = B^{-T} c_B.
            lu.btran(&c_b, &mut y);

            // Price nonbasics with Devex steepest-edge merit.
            let mut enter: Option<(usize, f64, f64)> = None; // (col, rc, merit)
            for j in 0..n_total {
                let st = basis.var_status[j];
                if st == VarStatus::Basic || st == VarStatus::Fixed {
                    continue;
                }
                let cj = if in_phase1 { 0.0 } else { data.cost[j] };
                let rc = cj - data.column_dot(j, &y);
                let eligible = match st {
                    VarStatus::AtLower => rc < -dual_tol,
                    VarStatus::AtUpper => rc > dual_tol,
                    VarStatus::FreeNonbasic => rc.abs() > dual_tol,
                    _ => false,
                };
                if !eligible {
                    continue;
                }
                let merit = (rc * rc) / devex_w[j].max(1e-6);
                if enter.is_none_or(|(_, _, best)| merit > best) {
                    enter = Some((j, rc, merit));
                }
            }

            let Some((q, rc_q, _)) = enter else {
                // Refactor and recheck before declaring terminal status.
                if lu.ft_update_count > 0 {
                    if let Some(fresh) = self.factorize(&data, &mut basis) {
                        lu = fresh;
                        timing.refactorize_count += 1;
                        self.recompute_primal(&data, &basis, &lu, &mut x);
                        continue;
                    }
                }
                if in_phase1 {
                    status = if sum_infeas > 10.0 * primal_tol {
                        SimplexStatus::Infeasible
                    } else {
                        SimplexStatus::Optimal
                    };
                } else {
                    status = SimplexStatus::Optimal;
                }
                break;
            };

            // Direction of entering variable movement:
            // AtLower (rc < 0) -> increase (+1); AtUpper (rc > 0) -> decrease (-1);
            // FreeNonbasic -> -sign(rc).
            let dir = if rc_q < 0.0 { 1.0 } else { -1.0 };

            // FTRAN: alpha = B^{-1} a_q.
            data.column_sparse(q, &mut col_idx, &mut col_val);
            lu.ftran_indexed(&col_idx, &col_val, &mut alpha, &mut ws, &mut alpha_sup);

            // Exact Devex norm check & weight update.
            let mut exact_norm_sq = if in_ref[q] { 1.0 } else { 0.0 };
            for &k in &alpha_sup {
                if in_ref[basis.basic_vars[k]] {
                    exact_norm_sq += alpha[k] * alpha[k];
                }
            }
            if devex_w[q] < 0.25 * exact_norm_sq {
                devex_w[q] = exact_norm_sq.max(1.0);
            }

            // Primal Harris two-pass ratio test + entering bound flip (BFRT).
            let enter_span = if dir > 0.0 {
                if data.upper[q].is_finite() {
                    data.upper[q] - x[q]
                } else {
                    f64::INFINITY
                }
            } else if data.lower[q].is_finite() {
                x[q] - data.lower[q]
            } else {
                f64::INFINITY
            };

            // Pass 1: find tightest Harris relaxed step theta_max.
            let harris_tol = expand_tol;
            let mut theta_max = enter_span;
            for &k in &alpha_sup {
                let a = alpha[k] * dir;
                if a.abs() <= PIVOT_TOL {
                    continue;
                }
                let bj = basis.basic_vars[k];
                let v = x[bj];
                // As x_q moves by dir * t, x_B[k] moves by -a * t.
                if a > 0.0 {
                    // x_B[k] decreases: blocks at lower if feasible, or at upper if above upper in Phase I.
                    if in_phase1 && data.upper[bj].is_finite() && v > data.upper[bj] + primal_tol {
                        let t = (v - data.upper[bj] + harris_tol) / a;
                        if t < theta_max {
                            theta_max = t.max(0.0);
                        }
                    } else if data.lower[bj].is_finite()
                        && (!in_phase1 || v >= data.lower[bj] - primal_tol)
                    {
                        let t = (v - data.lower[bj] + harris_tol) / a;
                        if t < theta_max {
                            theta_max = t.max(0.0);
                        }
                    }
                } else {
                    // x_B[k] increases: blocks at upper if feasible, or at lower if below lower in Phase I.
                    if in_phase1 && data.lower[bj].is_finite() && v < data.lower[bj] - primal_tol {
                        let t = (data.lower[bj] - v + harris_tol) / (-a);
                        if t < theta_max {
                            theta_max = t.max(0.0);
                        }
                    } else if data.upper[bj].is_finite()
                        && (!in_phase1 || v <= data.upper[bj] + primal_tol)
                    {
                        let t = (data.upper[bj] - v + harris_tol) / (-a);
                        if t < theta_max {
                            theta_max = t.max(0.0);
                        }
                    }
                }
            }

            if !theta_max.is_finite() {
                if in_phase1 {
                    // Phase I objective is bounded below by 0, so unbounded ray here
                    // indicates numerical trouble -> refactor once.
                    if lu.ft_update_count > 0 {
                        if let Some(fresh) = self.factorize(&data, &mut basis) {
                            lu = fresh;
                            timing.refactorize_count += 1;
                            self.recompute_primal(&data, &basis, &lu, &mut x);
                            continue;
                        }
                    }
                    status = SimplexStatus::NumericalError;
                } else {
                    status = SimplexStatus::Unbounded;
                }
                break;
            }

            // Pass 2: among candidates reaching their bound within theta_max, pick largest |pivot|.
            let mut leave: Option<(usize, VarStatus, f64, f64)> = None; // (pos, new_status, theta, |a|)
            for &k in &alpha_sup {
                let a = alpha[k] * dir;
                if a.abs() <= PIVOT_TOL {
                    continue;
                }
                let bj = basis.basic_vars[k];
                let v = x[bj];
                let (cand_t, cand_st) = if a > 0.0 {
                    if in_phase1 && data.upper[bj].is_finite() && v > data.upper[bj] + primal_tol {
                        let hi = data.upper[bj];
                        let st = if (hi - data.lower[bj]).abs() < FIXED_BOUND_TOL {
                            VarStatus::Fixed
                        } else {
                            VarStatus::AtUpper
                        };
                        ((v - hi) / a, st)
                    } else if data.lower[bj].is_finite()
                        && (!in_phase1 || v >= data.lower[bj] - primal_tol)
                    {
                        let lo = data.lower[bj];
                        let st = if (data.upper[bj] - lo).abs() < FIXED_BOUND_TOL {
                            VarStatus::Fixed
                        } else {
                            VarStatus::AtLower
                        };
                        ((v - lo) / a, st)
                    } else {
                        continue;
                    }
                } else if in_phase1 && data.lower[bj].is_finite() && v < data.lower[bj] - primal_tol
                {
                    let lo = data.lower[bj];
                    let st = if (data.upper[bj] - lo).abs() < FIXED_BOUND_TOL {
                        VarStatus::Fixed
                    } else {
                        VarStatus::AtLower
                    };
                    ((lo - v) / (-a), st)
                } else if data.upper[bj].is_finite()
                    && (!in_phase1 || v <= data.upper[bj] + primal_tol)
                {
                    let hi = data.upper[bj];
                    let st = if (hi - data.lower[bj]).abs() < FIXED_BOUND_TOL {
                        VarStatus::Fixed
                    } else {
                        VarStatus::AtUpper
                    };
                    ((hi - v) / (-a), st)
                } else {
                    continue;
                };
                if cand_t <= theta_max + 1e-12
                    && leave.is_none_or(|(_, _, _, best_a)| a.abs() > best_a)
                {
                    leave = Some((k, cand_st, cand_t.max(0.0), a.abs()));
                }
            }

            // Bound flip of entering variable if unobstructed!
            let flip_enter = enter_span.is_finite()
                && leave.is_none_or(|(_, _, t, _)| {
                    enter_span <= t + 1e-12 && enter_span <= theta_max + 1e-12
                });
            if flip_enter {
                let step = dir * enter_span;
                x[q] = if dir > 0.0 {
                    basis.var_status[q] = VarStatus::AtUpper;
                    data.upper[q]
                } else {
                    basis.var_status[q] = VarStatus::AtLower;
                    data.lower[q]
                };
                for &k in &alpha_sup {
                    x[basis.basic_vars[k]] -= step * alpha[k];
                }
                iterations += 1;
                degenerate_streak = 0;
                continue;
            }

            let Some((leave_pos, leave_st, theta, _)) = leave else {
                status = SimplexStatus::NumericalError;
                break;
            };
            let p_var = basis.basic_vars[leave_pos];
            let pivot_val = alpha[leave_pos];
            if pivot_val.abs() <= SINGULAR_TOL {
                if let Some(fresh) = self.factorize(&data, &mut basis) {
                    lu = fresh;
                    timing.refactorize_count += 1;
                    self.recompute_primal(&data, &basis, &lu, &mut x);
                    continue;
                }
                status = SimplexStatus::NumericalError;
                break;
            }

            // Update primal solution.
            let signed_step = dir * theta;
            x[q] += signed_step;
            for &k in &alpha_sup {
                x[basis.basic_vars[k]] -= signed_step * alpha[k];
            }
            x[p_var] = match leave_st {
                VarStatus::AtLower | VarStatus::Fixed => data.lower[p_var],
                VarStatus::AtUpper => data.upper[p_var],
                _ => x[p_var],
            };

            if theta <= 1e-12 {
                degenerate_streak += 1;
                expand_tol = (expand_tol + 1e-10).min(primal_tol * 100.0);
            } else {
                degenerate_streak = 0;
                expand_tol = primal_tol;
            }

            // Update Devex weights using pivot row rho = B^{-T} e_{leave_pos}.
            // Accumulate the full transformed pivot row `alpha_j = sum_i rho_i a_{ij}`
            // across `rho_sup` BEFORE squaring (exact Harris Devex update).
            lu.btran_indexed_clean(&[leave_pos], &[1.0], &mut rho, &mut ws, &mut rho_sup);
            let scale_q = exact_norm_sq / (pivot_val * pivot_val);
            devex_w[p_var] = scale_q.max(1.0);
            let mut alpha_row = vec![0.0_f64; n];
            let mut touched_cols = Vec::new();
            for &i in &rho_sup {
                let ri = rho[i];
                for (j, aij) in data.row(i) {
                    if !basis.is_basic(j) {
                        if alpha_row[j] == 0.0 {
                            touched_cols.push(j);
                        }
                        alpha_row[j] += ri * aij;
                    }
                }
                let s_j = n + i;
                if !basis.is_basic(s_j) {
                    let est = ri * ri * scale_q;
                    if est > devex_w[s_j] {
                        devex_w[s_j] = est;
                    }
                }
            }
            for j in touched_cols {
                let tau = alpha_row[j];
                let est = tau * tau * scale_q;
                if est > devex_w[j] {
                    devex_w[j] = est;
                }
            }
            devex_updates += 1;
            if devex_updates >= devex_refresh_limit {
                for j in 0..n_total {
                    in_ref[j] = !basis.is_basic(j);
                    devex_w[j] = 1.0;
                }
                devex_updates = 0;
            }

            // Perform basis pivot & LU update.
            basis.pivot(q, leave_pos, leave_st);
            let updated = lu.update(&alpha, leave_pos);
            iterations += 1;

            if !updated || lu.ft_update_count >= max_updates || degenerate_streak >= 64 {
                if let Some(fresh) = self.factorize(&data, &mut basis) {
                    lu = fresh;
                    timing.refactorize_count += 1;
                    self.recompute_primal(&data, &basis, &lu, &mut x);
                    degenerate_streak = 0;
                } else {
                    status = SimplexStatus::NumericalError;
                    break;
                }
            }
        }

        // Clean final primal/dual computation and unscaling.
        if status == SimplexStatus::Optimal {
            self.recompute_primal(&data, &basis, &lu, &mut x);
            for k in 0..m {
                c_b[k] = data.cost[basis.basic_vars[k]];
            }
            lu.btran(&c_b, &mut y);
        }

        let mut x_out = x[..n].to_vec();
        let mut y_out = y;
        let mut dummy_obj = 0.0;
        if let Some(ref sc) = scaling {
            crate::scaling::unscale_solution(&mut x_out, &mut y_out, &mut dummy_obj, sc);
        }
        if problem.sense == ObjSense::Maximize {
            for v in &mut y_out {
                *v = -*v;
            }
        }
        let mut obj = problem.offset;
        for j in 0..n {
            obj += problem.cost[j] * x_out[j];
        }

        SimplexResult {
            x: x_out,
            y: y_out,
            objective: obj,
            status,
            iterations,
            basis,
            solve_time: start.elapsed(),
            timing,
        }
    }

    fn factorize(&self, data: &SimplexData, basis: &mut SimplexBasis) -> Option<SparseLU> {
        let m = data.num_rows;
        let mut ptr = Vec::with_capacity(m + 1);
        let mut idx = Vec::new();
        let mut val = Vec::new();
        ptr.push(0);
        for &j in &basis.basic_vars {
            if j < data.num_cols {
                for (r, v) in data.column(j) {
                    idx.push(r);
                    val.push(v);
                }
            } else {
                idx.push(j - data.num_cols);
                val.push(1.0);
            }
            ptr.push(idx.len());
        }
        let (lu, repairs) =
            markowitz::factorize_or_repair(m, &ptr, &idx, &val, self.config.markowitz_threshold)?;
        for (pos, row) in repairs {
            let old = basis.basic_vars[pos];
            let slack = data.num_cols + row;
            if old != slack && !basis.is_basic(slack) {
                let st = if (data.upper[old] - data.lower[old]).abs() < FIXED_BOUND_TOL {
                    VarStatus::Fixed
                } else if data.lower[old].is_finite() {
                    VarStatus::AtLower
                } else if data.upper[old].is_finite() {
                    VarStatus::AtUpper
                } else {
                    VarStatus::FreeNonbasic
                };
                basis.pivot(slack, pos, st);
            }
        }
        Some(lu)
    }

    fn recompute_primal(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
        lu: &SparseLU,
        x: &mut [f64],
    ) {
        let m = data.num_rows;
        let n = data.num_cols;
        let mut rhs = vec![0.0; m];
        for j in 0..data.num_total {
            match basis.var_status[j] {
                VarStatus::Basic => continue,
                VarStatus::AtLower | VarStatus::Fixed => x[j] = data.lower[j],
                VarStatus::AtUpper => x[j] = data.upper[j],
                VarStatus::FreeNonbasic => x[j] = 0.0,
            }
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            if j < n {
                for (r, v) in data.column(j) {
                    rhs[r] -= v * xj;
                }
            } else {
                rhs[j - n] -= xj;
            }
        }
        let mut xb = vec![0.0; m];
        lu.ftran(&rhs, &mut xb);
        for k in 0..m {
            x[basis.basic_vars[k]] = xb[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DualSimplexSolver;
    use xepa_core::mps::parse_mps_str;

    #[test]
    fn primal_matches_dual_on_phase1_boxed_and_general_lps() {
        let cases = [
            // Simple LP requiring Phase I (equality + >= constraint)
            "NAME p1\nROWS\n N obj\n E r1\n G r2\nCOLUMNS\n x1 obj 2 r1 1\n x1 r2 1\n x2 obj 3 r1 1\n x2 r2 2\n x3 obj 1 r1 1\nRHS\n rhs r1 4 r2 5\nBOUNDS\n UP b x1 3\n UP b x2 4\n UP b x3 2\nENDATA\n",
            // Boxed LP with negative costs triggering BFRT flips
            "NAME box\nROWS\n N obj\n L c1\n L c2\nCOLUMNS\n x1 obj -5 c1 2\n x1 c2 1\n x2 obj -4 c1 1\n x2 c2 3\n x3 obj -3 c1 1\n x3 c2 1\nRHS\n rhs c1 10 c2 12\nBOUNDS\n LO b x1 1\n UP b x1 4\n LO b x2 0\n UP b x2 5\n LO b x3 -1\n UP b x3 6\nENDATA\n",
            // Degenerate LP
            "NAME deg\nROWS\n N obj\n L r1\n L r2\n L r3\nCOLUMNS\n x1 obj -1 r1 1\n x1 r2 1\n x2 obj -2 r1 1\n x2 r3 1\n x3 obj -3 r2 1\n x3 r3 1\nRHS\n rhs r1 1 r2 1\n rhs r3 1\nENDATA\n",
        ];
        let primal = PrimalSimplexSolver::with_defaults();
        let dual = DualSimplexSolver::with_defaults();
        for mps in cases {
            let p = LpProblem::from_parsed_mps(&parse_mps_str(mps).unwrap());
            let rp = primal.solve_lp(&p);
            let rd = dual.solve_lp(&p);
            assert_eq!(rp.status, SimplexStatus::Optimal);
            assert_eq!(rd.status, SimplexStatus::Optimal);
            assert!(
                (rp.objective - rd.objective).abs() < 1e-7 * (1.0 + rd.objective.abs()),
                "primal={} dual={}",
                rp.objective,
                rd.objective
            );
        }
    }

    #[test]
    fn primal_detects_infeasible_and_unbounded() {
        let infeas = "NAME inf\nROWS\n N obj\n G r1\n L r2\nCOLUMNS\n x obj 1 r1 1\n x r2 1\nRHS\n rhs r1 5 r2 2\nENDATA\n";
        let p = LpProblem::from_parsed_mps(&parse_mps_str(infeas).unwrap());
        assert_eq!(
            PrimalSimplexSolver::with_defaults().solve_lp(&p).status,
            SimplexStatus::Infeasible
        );

        let unb =
            "NAME unb\nROWS\n N obj\n L r1\nCOLUMNS\n x obj -1 r1 -1\nRHS\n rhs r1 1\nENDATA\n";
        let p2 = LpProblem::from_parsed_mps(&parse_mps_str(unb).unwrap());
        assert_eq!(
            PrimalSimplexSolver::with_defaults().solve_lp(&p2).status,
            SimplexStatus::Unbounded
        );
    }

    #[test]
    fn ltssf_crash_builds_valid_basis_and_solves() {
        let mps = "NAME c\nROWS\n N obj\n E eq1\n E eq2\n L ineq1\nCOLUMNS\n x1 obj 1 eq1 2\n x2 obj 2 eq1 1\n x2 eq2 3\n x3 obj 3 eq2 1\n x3 ineq1 4\n x4 obj 1 ineq1 2\nRHS\n rhs eq1 6 eq2 10\n rhs ineq1 20\nENDATA\n";
        let p = LpProblem::from_parsed_mps(&parse_mps_str(mps).unwrap());
        let mut cfg = SimplexConfig::default();
        cfg.use_crash = true;
        let r = PrimalSimplexSolver::new(cfg).solve_lp(&p);
        assert_eq!(r.status, SimplexStatus::Optimal);
        let rd = DualSimplexSolver::with_defaults().solve_lp(&p);
        assert!((r.objective - rd.objective).abs() < 1e-7);
    }
}
