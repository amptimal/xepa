//! Primal heuristics for finding feasible MIP solutions quickly.
//!
//! Heuristics are used at various points during branch-and-bound to find good
//! integer-feasible solutions without exhaustive enumeration:
//! - **Rounding**: Round LP solution to nearest integers, check feasibility
//! - **Propagation Rounding**: Round variables one-at-a-time, checking constraint
//!   feasibility after each rounding and trying alternative directions
//! - **LP Diving**: Fix integer variables and re-solve LP after each fix
//! - **LP Feasibility Pump**: Alternate between LP projection and rounding using
//!   an actual LP solver
//! - **Feasibility Pump**: Simplified version without LP solver
//! - **Diving**: Fix variables by rounding (without LP re-solve)
//! - **RINS**: Fix variables that agree between LP and incumbent

use xepa_core::lp::{Integrality, LpProblem, ObjSense};

use crate::{
    LpSolver, LpStatus,
    diving::{Hints, Rule},
};

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// Trait for primal heuristics that attempt to find MIP-feasible solutions.
pub trait PrimalHeuristic {
    /// Attempt to find a feasible solution.
    ///
    /// - `problem`: The MIP problem definition
    /// - `lp_solution`: Current LP relaxation solution
    /// - `incumbent`: Best known feasible solution (if any)
    ///
    /// Returns `Some(solution_vector)` if a feasible solution was found,
    /// `None` otherwise.
    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>>;

    /// Name of this heuristic.
    fn name(&self) -> &str;

    /// Priority: higher values run first.
    fn priority(&self) -> i32;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Check if a solution is integer-feasible for the given problem.
pub fn is_integer_feasible(problem: &LpProblem, x: &[f64]) -> bool {
    feasible_with_tolerance(problem, x, 1e-6)
}

// A relaxed heuristic point is only a proposal. In particular, scaling
// tolerance by the incumbent objective can invalidate a proof near zero.
pub fn valid_incumbent(problem: &LpProblem, x: &[f64]) -> bool {
    feasible_with_tolerance(problem, x, 1e-8)
        && problem
            .integrality
            .iter()
            .zip(x)
            .enumerate()
            .all(|(j, (&kind, &v))| {
                // Even sub-tolerance violations can accumulate into a false
                // cutoff across many columns with large objective weights.
                problem.col_lower[j] <= v
                    && v <= problem.col_upper[j]
                    && (kind == Integrality::Continuous || v.fract() == 0.)
            })
}

fn feasible_with_tolerance(problem: &LpProblem, x: &[f64], tol: f64) -> bool {
    feasible_view(problem.into(), x, tol)
}

pub(super) fn feasible_view(
    problem: xepa_simplex::session::LpView<'_>,
    x: &[f64],
    tol: f64,
) -> bool {
    if x.len() != problem.num_cols() || x.iter().any(|v| !v.is_finite()) {
        return false;
    }

    // Check integrality
    for j in 0..problem.num_cols() {
        match problem.integrality()[j] {
            Integrality::Continuous => {}
            Integrality::Binary => {
                if x[j].abs().min((x[j] - 1.).abs()) > tol {
                    return false;
                }
            }
            Integrality::Integer => {
                if (x[j] - x[j].round()).abs() > tol {
                    return false;
                }
            }
        }
    }

    // Check bounds
    for j in 0..problem.num_cols() {
        if x[j] < problem.col_lower()[j] - tol || x[j] > problem.col_upper()[j] + tol {
            return false;
        }
    }

    // Check constraints: row_lower <= A*x <= row_upper
    let ax = problem.checked_activity(x);

    for i in 0..problem.num_rows() {
        if !ax[i].is_finite()
            || ax[i] < problem.row_lower()[i] - tol
            || ax[i] > problem.row_upper()[i] + tol
        {
            return false;
        }
    }

    true
}

fn bounded_point(p: &LpProblem, candidate: &[f64]) -> Option<Vec<f64>> {
    if candidate.len() != p.num_cols {
        return None;
    }
    let mut x = candidate.to_vec();
    for (j, v) in x.iter_mut().enumerate() {
        let (lo, hi) = (p.col_lower[j], p.col_upper[j]);
        if !v.is_finite() || lo.is_nan() || hi.is_nan() || lo > hi {
            return None;
        }
        *v = if p.integrality[j] == Integrality::Continuous {
            v.clamp(lo, hi)
        } else {
            v.round()
        };
    }
    Some(x)
}

/// Round the integer point, then move eligible coordinates to their
/// cost-favorable feasible endpoint. One pass solves separable recourse
/// exactly in real arithmetic and is only a heuristic for coupled rows.
/// Never use this value for a dual bound.
pub(super) fn refine_recourse(
    p: &LpProblem,
    candidate: &[f64],
    polish_integers: bool,
) -> Option<Vec<f64>> {
    let mut x = bounded_point(p, candidate)?;
    let mut activity = compute_activities(p, &x);
    for j in 0..p.num_cols {
        let integer = p.integrality[j] != Integrality::Continuous;
        if integer
            && (!polish_integers
                || p.cost[j] == 0.
                || (p.cost[j] > 0. && x[j] <= p.col_lower[j])
                || (p.cost[j] < 0. && x[j] >= p.col_upper[j]))
        {
            continue;
        }
        let (indices, values) = p.a_matrix.col_slice(j);
        let (mut lo, mut hi) = (p.col_lower[j], p.col_upper[j]);
        for (&i, &v) in indices.iter().zip(values) {
            if v == 0. {
                continue;
            }
            let other = activity[i] - v * x[j];
            let l = (p.row_lower[i] - other) / v;
            let h = (p.row_upper[i] - other) / v;
            lo = lo.max(if v > 0. { l } else { h });
            hi = hi.min(if v > 0. { h } else { l });
        }
        if integer {
            lo = lo.ceil();
            hi = hi.floor();
        }
        if lo > hi {
            // Opposite rows can pin continuous recourse to the same
            // endpoint with a few ulps of cancellation in the activity.
            // Propose the midpoint and validate all original rows below.
            if integer
                || !lo.is_finite()
                || !hi.is_finite()
                || lo - hi > 1e-10 * lo.abs().max(hi.abs()).max(1.)
            {
                continue;
            }
            lo = (hi + (lo - hi) * 0.5).clamp(p.col_lower[j], p.col_upper[j]);
            hi = lo;
        }
        let next = if p.cost[j] == 0. {
            x[j].clamp(lo, hi)
        } else if (p.cost[j] > 0.) == (p.sense == ObjSense::Minimize) {
            lo
        } else {
            hi
        };
        if next == x[j] || !next.is_finite() {
            continue;
        }
        // A binding decimal row can put the computed endpoint just
        // across an integer. Rounding that endpoint inward must never
        // force an incumbent to move one unit against the objective.
        // Leave feasibility to the full check after recourse repair.
        if integer && ((next - x[j]) * p.cost[j] > 0.) == (p.sense == ObjSense::Minimize) {
            continue;
        }
        for (&i, &v) in indices.iter().zip(values) {
            activity[i] += v * (next - x[j]);
        }
        x[j] = next;
    }
    // Recompute from scratch. The incremental activities above can suffer
    // cancellation when column magnitudes differ by many orders.
    valid_incumbent(p, &x).then_some(x)
}

/// Repair small coupled residuals while keeping the integer assignment
/// fixed. Project onto each violated half-space, excluding columns blocked
/// by their bounds. Revisit only incident rows after a move. The final
/// check recomputes activities from scratch in original coordinates.
pub(super) fn project_recourse(
    p: &LpProblem,
    candidate: &[f64],
    end: std::time::Instant,
) -> Option<Vec<f64>> {
    if candidate.len() != p.num_cols || std::time::Instant::now() >= end {
        return None;
    }
    project_with_rows(p, &p.a_matrix.to_csr(), candidate, end)
}

/// Use an existing original-model row view for large fixed dispatches.
pub fn project_with_rows(
    p: &LpProblem,
    a: &xepa_core::CsrMatrix,
    candidate: &[f64],
    end: std::time::Instant,
) -> Option<Vec<f64>> {
    if candidate.len() != p.num_cols || std::time::Instant::now() >= end {
        return None;
    }
    let mut x = bounded_point(p, candidate)?;
    if let Some(repaired) = crate::local_repair::repair(p, a, &x, end) {
        return Some(repaired);
    }
    let mut scheduled = vec![true; p.num_rows];
    let mut queue: std::collections::VecDeque<_> = (0..p.num_rows).collect();
    let mut work = 0usize;
    let limit = 24 * p.a_matrix.nnz().max(1);
    while let Some(i) = queue.pop_front() {
        scheduled[i] = false;
        let (ids, vals) = a.row_slice(i);
        if work / 8192 != (work + ids.len()) / 8192
            && (xepa_core::execution::cancelled() || std::time::Instant::now() >= end)
        {
            break;
        }
        work += ids.len();
        if work > limit {
            break;
        }
        let value = ids.iter().zip(vals).map(|(&j, &v)| v * x[j]).sum::<f64>();
        let residual = (p.row_lower[i] - value).max(0.) + (p.row_upper[i] - value).min(0.);
        if residual.abs() <= 2e-9 {
            continue;
        }
        let movable = |j: usize, v: f64, current: f64| {
            p.integrality[j] == Integrality::Continuous
                && if residual * v > 0. {
                    current < p.col_upper[j]
                } else {
                    current > p.col_lower[j]
                }
        };
        let norm = ids
            .iter()
            .zip(vals)
            .filter_map(|(&j, &v)| movable(j, v, x[j]).then_some(v * v))
            .sum::<f64>();
        if norm == 0. || !norm.is_finite() {
            continue;
        }
        for (&j, &v) in ids.iter().zip(vals) {
            if !movable(j, v, x[j]) {
                continue;
            }
            let next = (residual / norm)
                .mul_add(v, x[j])
                .clamp(p.col_lower[j], p.col_upper[j]);
            if next == x[j] || !next.is_finite() {
                continue;
            }
            x[j] = next;
            for &row in p.a_matrix.col_slice(j).0 {
                if !std::mem::replace(&mut scheduled[row], true) {
                    queue.push_back(row);
                }
            }
        }
    }
    valid_incumbent(p, &x).then_some(x)
}

/// Compute the objective value.
pub fn compute_objective(problem: &LpProblem, x: &[f64]) -> f64 {
    problem.objective_at(x)
}

/// Round a value to the nearest integer.
fn round_to_integer(val: f64) -> f64 {
    val.round()
}

/// Clip a value to [lb, ub].
fn clip(val: f64, lb: f64, ub: f64) -> f64 {
    val.max(lb).min(ub)
}

/// Compute constraint activities: ax = A*x
fn compute_activities(problem: &LpProblem, x: &[f64]) -> Vec<f64> {
    let mut ax = vec![0.0; problem.num_rows];
    problem.a_matrix.matvec(x, &mut ax);
    ax
}

/// Check if all constraints are satisfied within tolerance.
fn constraints_satisfied(problem: &LpProblem, ax: &[f64]) -> bool {
    for i in 0..problem.num_rows {
        if ax[i] < problem.row_lower[i] - 1e-6 || ax[i] > problem.row_upper[i] + 1e-6 {
            return false;
        }
    }
    true
}

/// Compute the total constraint violation.
fn total_violation(problem: &LpProblem, ax: &[f64]) -> f64 {
    let mut violation = 0.0;
    for i in 0..problem.num_rows {
        if ax[i] < problem.row_lower[i] {
            violation += problem.row_lower[i] - ax[i];
        } else if ax[i] > problem.row_upper[i] {
            violation += ax[i] - problem.row_upper[i];
        }
    }
    violation
}

// ---------------------------------------------------------------------------
// Simple Rounding Heuristic
// ---------------------------------------------------------------------------

/// Rounds the LP relaxation solution to the nearest integer values
/// and checks if the result is feasible.
///
/// This is the simplest possible heuristic. It is fast (O(n)) but
/// rarely produces feasible solutions for constrained problems.
pub struct RoundingHeuristic;

impl RoundingHeuristic {
    /// Create a new rounding heuristic.
    pub fn new() -> Self {
        Self
    }
}

impl Default for RoundingHeuristic {
    fn default() -> Self {
        Self::new()
    }
}

impl PrimalHeuristic for RoundingHeuristic {
    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        _incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let mut x = lp_solution.to_vec();

        // Round integer/binary variables
        for j in 0..problem.num_cols {
            match problem.integrality[j] {
                Integrality::Continuous => {}
                Integrality::Integer | Integrality::Binary => {
                    x[j] = round_to_integer(x[j]);
                    x[j] = clip(x[j], problem.col_lower[j], problem.col_upper[j]);
                }
            }
        }

        if is_integer_feasible(problem, &x) {
            Some(x)
        } else {
            None
        }
    }

    fn name(&self) -> &str {
        "Rounding"
    }

    fn priority(&self) -> i32 {
        100 // High priority: very fast, run first
    }
}

// ---------------------------------------------------------------------------
// Propagation-based Rounding Heuristic
// ---------------------------------------------------------------------------

/// A smarter rounding heuristic that rounds one variable at a time, checks
/// constraint feasibility incrementally, and backtracks to try the other
/// rounding direction when a constraint is violated.
///
/// The key improvement over simple rounding:
/// 1. Variables are sorted by fractionality (least fractional first = most
///    likely to round correctly)
/// 2. After each rounding, constraint activities are updated incrementally
/// 3. If a constraint becomes violated, the other rounding direction is tried
/// 4. If both directions violate, the algorithm continues to the next variable
///    and then does a final feasibility check
pub struct PropagationRounding {
    /// Maximum number of backtrack attempts.
    pub max_backtracks: usize,
}

impl PropagationRounding {
    /// Create a new propagation rounding heuristic.
    pub fn new() -> Self {
        Self {
            max_backtracks: 200,
        }
    }
}

impl Default for PropagationRounding {
    fn default() -> Self {
        Self::new()
    }
}

impl PrimalHeuristic for PropagationRounding {
    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        _incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let n = problem.num_cols;
        let mut x = lp_solution.to_vec();

        // Compute initial constraint activities
        let mut ax = compute_activities(problem, &x);

        // Collect integer variables with their fractionality
        let mut int_vars: Vec<(usize, f64)> = Vec::new();
        for j in 0..n {
            match problem.integrality[j] {
                Integrality::Continuous => {}
                Integrality::Integer | Integrality::Binary => {
                    let frac = (x[j] - x[j].round()).abs();
                    if frac > 1e-8 {
                        int_vars.push((j, frac));
                    }
                }
            }
        }

        // Sort by fractionality: least fractional first (closest to integer)
        // These are the "easiest" to round correctly
        int_vars.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

        let mut backtracks = 0;

        for &(j, _frac) in &int_vars {
            let old_val = x[j];
            let floor_val = clip(old_val.floor(), problem.col_lower[j], problem.col_upper[j]);
            let ceil_val = clip(old_val.ceil(), problem.col_lower[j], problem.col_upper[j]);

            // Determine preferred rounding direction (nearest first)
            let (first_val, second_val) =
                if (old_val - floor_val).abs() <= (old_val - ceil_val).abs() {
                    (floor_val, ceil_val)
                } else {
                    (ceil_val, floor_val)
                };

            // Try first direction
            let delta1 = first_val - old_val;
            x[j] = first_val;

            // Update activities incrementally: ax[i] += a[i][j] * delta
            let (row_indices, col_values) = problem.a_matrix.col_slice(j);
            for (k, &row) in row_indices.iter().enumerate() {
                ax[row] += col_values[k] * delta1;
            }

            if constraints_satisfied(problem, &ax) {
                continue; // This rounding worked
            }

            // First direction violated; try second direction
            if backtracks < self.max_backtracks && (first_val - second_val).abs() > 1e-10 {
                backtracks += 1;
                let delta2 = second_val - first_val;
                x[j] = second_val;
                for (k, &row) in row_indices.iter().enumerate() {
                    ax[row] += col_values[k] * delta2;
                }

                if constraints_satisfied(problem, &ax) {
                    continue; // Second direction worked
                }

                // Neither direction worked with current state; keep second and continue.
                // The violation may resolve as other variables are rounded.
            }
        }

        // Also round any integer variables that were already at integer values
        // (just to make sure they are exactly integral)
        for j in 0..n {
            match problem.integrality[j] {
                Integrality::Continuous => {}
                Integrality::Integer | Integrality::Binary => {
                    if (x[j] - x[j].round()).abs() > 1e-8 {
                        // This variable wasn't in int_vars (shouldn't happen)
                        // but round it anyway
                        x[j] = clip(x[j].round(), problem.col_lower[j], problem.col_upper[j]);
                    }
                }
            }
        }

        if is_integer_feasible(problem, &x) {
            Some(x)
        } else {
            None
        }
    }

    fn name(&self) -> &str {
        "PropagationRounding"
    }

    fn priority(&self) -> i32 {
        95 // Just below simple rounding
    }
}

// ---------------------------------------------------------------------------
// Feasibility Pump
// ---------------------------------------------------------------------------

/// Feasibility Pump heuristic.
///
/// Alternates between:
/// 1. Rounding the LP solution to the nearest integer point
/// 2. Solving an LP that minimizes distance to the rounded point
///
/// Since we don't have a full LP solver wired up, this implementation uses
/// a simplified version that repeatedly adjusts the solution toward feasibility.
pub struct FeasibilityPump {
    /// Maximum iterations.
    pub max_iterations: usize,
    /// Perturbation probability to escape cycling.
    pub perturbation_prob: f64,
}

impl FeasibilityPump {
    /// Create a new feasibility pump with default settings.
    pub fn new() -> Self {
        Self {
            max_iterations: 100,
            perturbation_prob: 0.1,
        }
    }
}

impl Default for FeasibilityPump {
    fn default() -> Self {
        Self::new()
    }
}

impl PrimalHeuristic for FeasibilityPump {
    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        _incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let n = problem.num_cols;
        let mut x = lp_solution.to_vec();
        let mut best: Option<Vec<f64>> = None;
        let mut best_infeasibility = f64::INFINITY;
        // Materialize row access once, only if a repair step needs it.
        let mut rows = None;

        for iter in 0..self.max_iterations {
            // Step 1: Round integer variables
            let mut x_rounded = x.clone();
            for j in 0..n {
                match problem.integrality[j] {
                    Integrality::Continuous => {}
                    Integrality::Integer | Integrality::Binary => {
                        x_rounded[j] = round_to_integer(x_rounded[j]);
                        x_rounded[j] =
                            clip(x_rounded[j], problem.col_lower[j], problem.col_upper[j]);
                    }
                }
            }

            // Check feasibility
            if is_integer_feasible(problem, &x_rounded) {
                return Some(x_rounded);
            }

            // Measure constraint violation
            let ax = compute_activities(problem, &x_rounded);
            let viol = total_violation(problem, &ax);

            if viol < best_infeasibility {
                best_infeasibility = viol;
                best = Some(x_rounded.clone());
            }

            // Step 2: Move toward feasibility by adjusting violated constraints.
            // Without a real LP solver, we use a simple gradient-descent-like step.
            x = x_rounded;
            for i in 0..problem.num_rows {
                let row_violation = if ax[i] > problem.row_upper[i] {
                    ax[i] - problem.row_upper[i]
                } else if ax[i] < problem.row_lower[i] {
                    problem.row_lower[i] - ax[i]
                } else {
                    continue;
                };

                if row_violation < 1e-8 {
                    continue;
                }

                // Adjust variables in this row to reduce violation
                let matrix = rows.get_or_insert_with(|| problem.a_matrix.to_csr());
                let (row_idx, row_vals) = matrix.row_slice(i);
                if row_idx.is_empty() {
                    continue;
                }

                let direction = if ax[i] > problem.row_upper[i] {
                    -1.0
                } else {
                    1.0
                };

                let adjustment = row_violation / row_idx.len() as f64;
                for (&j, &a_ij) in row_idx.iter().zip(row_vals.iter()) {
                    if a_ij.abs() > 1e-12 {
                        let step = direction * adjustment / a_ij;
                        x[j] += step;
                        x[j] = clip(x[j], problem.col_lower[j], problem.col_upper[j]);
                    }
                }
            }

            // Perturbation to escape cycling
            if iter > 0 && iter % 10 == 0 {
                for j in 0..n {
                    if problem.integrality[j] != Integrality::Continuous {
                        let val = x[j];
                        let frac = val - val.floor();
                        if frac > 0.3 && frac < 0.7 {
                            // Flip rounding direction
                            x[j] = if frac > 0.5 { val.floor() } else { val.ceil() };
                            x[j] = clip(x[j], problem.col_lower[j], problem.col_upper[j]);
                        }
                    }
                }
            }
        }

        // Check if any of our intermediate solutions were actually feasible
        if let Some(ref sol) = best {
            if is_integer_feasible(problem, sol) {
                return best;
            }
        }

        None
    }

    fn name(&self) -> &str {
        "FeasibilityPump"
    }

    fn priority(&self) -> i32 {
        80 // Medium-high priority
    }
}

// ---------------------------------------------------------------------------
// Diving Heuristic
// ---------------------------------------------------------------------------

/// Diving heuristic: iteratively fix variables by rounding and check feasibility.
///
/// Starting from the LP relaxation, pick the most fractional integer variable,
/// round it (toward the better objective direction), fix it, and continue
/// until all integer variables are fixed or infeasibility is detected.
pub struct DivingHeuristic {
    /// Maximum number of diving iterations.
    pub max_dives: usize,
}

impl DivingHeuristic {
    /// Create a new diving heuristic.
    pub fn new() -> Self {
        Self { max_dives: 100 }
    }
}

impl Default for DivingHeuristic {
    fn default() -> Self {
        Self::new()
    }
}

impl PrimalHeuristic for DivingHeuristic {
    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        _incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let mut x = lp_solution.to_vec();
        let mut fixed = vec![false; problem.num_cols];

        for _dive in 0..self.max_dives {
            // Find the most fractional unfixed integer variable
            let mut best_j = None;
            let mut best_frac = 0.0;

            for j in 0..problem.num_cols {
                if fixed[j] || problem.integrality[j] == Integrality::Continuous {
                    continue;
                }

                let val = x[j];
                let frac = (val - val.round()).abs();
                if frac > 1e-6 && frac > best_frac {
                    best_frac = frac;
                    best_j = Some(j);
                }
            }

            let j = match best_j {
                Some(j) => j,
                None => break, // All integer variables are integral
            };

            // Round toward better objective direction
            let val = x[j];
            let floor = val.floor();
            let ceil = val.ceil();

            x[j] = match problem.sense {
                ObjSense::Minimize => {
                    if problem.cost[j] >= 0.0 {
                        floor // prefer lower value for positive cost
                    } else {
                        ceil // prefer higher value for negative cost
                    }
                }
                ObjSense::Maximize => {
                    if problem.cost[j] >= 0.0 {
                        ceil // prefer higher value for positive cost
                    } else {
                        floor
                    }
                }
            };

            x[j] = clip(x[j], problem.col_lower[j], problem.col_upper[j]);
            fixed[j] = true;

            // Check constraint feasibility after this fix
            let ax = compute_activities(problem, &x);

            if !constraints_satisfied(problem, &ax) {
                // Try the other direction
                x[j] = if x[j] == floor {
                    clip(ceil, problem.col_lower[j], problem.col_upper[j])
                } else {
                    clip(floor, problem.col_lower[j], problem.col_upper[j])
                };

                // Check again
                let ax2 = compute_activities(problem, &x);
                if !constraints_satisfied(problem, &ax2) {
                    return None; // Can't fix this variable without infeasibility
                }
            }
        }

        if is_integer_feasible(problem, &x) {
            Some(x)
        } else {
            None
        }
    }

    fn name(&self) -> &str {
        "Diving"
    }

    fn priority(&self) -> i32 {
        70 // Medium priority
    }
}

// ---------------------------------------------------------------------------
// RINS (Relaxation Induced Neighborhood Search)
// ---------------------------------------------------------------------------

/// RINS heuristic: fixes variables that agree between LP relaxation and incumbent,
/// then solves a sub-MIP on the remaining variables.
pub struct RinsHeuristic {
    /// Tolerance for considering LP and incumbent values as "agreeing".
    pub agreement_tolerance: f64,
}

impl RinsHeuristic {
    /// Create a new RINS heuristic.
    pub fn new() -> Self {
        Self {
            agreement_tolerance: 1e-6,
        }
    }
}

impl Default for RinsHeuristic {
    fn default() -> Self {
        Self::new()
    }
}

impl PrimalHeuristic for RinsHeuristic {
    fn run(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let incumbent = incumbent?; // RINS requires an incumbent

        let mut q = problem.clone();
        let mut fixed = 0;
        for j in 0..q.num_cols {
            if q.integrality[j] != Integrality::Continuous
                && (lp_solution[j] - incumbent[j]).abs() <= self.agreement_tolerance
            {
                let v = incumbent[j].round();
                if v < q.col_lower[j] || v > q.col_upper[j] {
                    return None;
                }
                q.col_lower[j] = v;
                q.col_upper[j] = v;
                fixed += 1;
            }
        }
        if fixed == 0 || fixed == problem.num_integers() {
            return None;
        }
        let cfg = crate::MipConfig {
            node_limit: 16,
            time_limit: std::time::Duration::from_millis(40),
            heuristics_enabled: false,
            cuts_enabled: false,
            strong_candidates: 0,
            threads: 1,
            ..Default::default()
        };
        let sol = crate::MipSolver::with_config(q, cfg)
            .solve_without_presolve()
            .solution?;
        is_integer_feasible(problem, &sol.x).then_some(sol.x)
    }

    fn name(&self) -> &str {
        "RINS"
    }

    fn priority(&self) -> i32 {
        60 // Lower priority: requires incumbent
    }
}

// ---------------------------------------------------------------------------
// LP-based Diving Heuristic
// ---------------------------------------------------------------------------

/// LP-based diving heuristic: fix integer variables one at a time and
/// re-solve the LP relaxation after each fix.
///
/// This is dramatically more effective than simple diving because after fixing
/// a variable, the LP solver adjusts all other variables to maintain
/// constraint feasibility while optimizing the objective. The LP solution
/// also provides better guidance for subsequent rounding decisions.
///
/// The algorithm:
/// 1. Start from the LP relaxation solution
/// 2. Pick the least fractional integer variable (easiest to round)
/// 3. Round it and fix its bounds
/// 4. Re-solve the LP with the fixed bounds
/// 5. If LP is feasible, go to step 2
/// 6. If LP is infeasible, try the other rounding direction
/// 7. Continue until all integer variables are integral or we hit a dead end
pub struct LpDivingHeuristic {
    /// Maximum number of variables to fix before giving up.
    pub max_dives: usize,
}

impl LpDivingHeuristic {
    /// Create a new LP diving heuristic.
    pub fn new() -> Self {
        Self { max_dives: 500 }
    }

    /// Run LP diving using the provided LP solver.
    pub fn run_with_lp_solver(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
    ) -> Option<Vec<f64>> {
        self.run_with_lp_solver_until(problem, lp_solution, lp_solver, bound_overrides, None)
    }

    /// Run LP diving with an optional wall-clock deadline and batch multi-fixing.
    /// Rank candidate directions once per LP solution. Keep the best feasible
    /// point across the rules that fit within the shared node deadline.
    pub fn run_with_lp_solver_until(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        deadline: Option<std::time::Instant>,
    ) -> Option<Vec<f64>> {
        self.run_node(
            problem,
            lp_solution,
            lp_solver,
            bound_overrides,
            deadline,
            Hints::default(),
            0,
        )
    }

    pub(super) fn run_node(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        deadline: Option<std::time::Instant>,
        hints: Hints<'_>,
        turn: usize,
    ) -> Option<Vec<f64>> {
        let mut best_sol: Option<Vec<f64>> = None;
        let mut best_obj = f64::INFINITY;

        let sign = if problem.sense == ObjSense::Minimize {
            1.
        } else {
            -1.
        };
        let sparse = problem.a_matrix.values.len() < 6 * problem.num_cols;
        let extended = std::env::var("XEPA_DIVE_PORTFOLIO").as_deref() != Ok("0");
        for (k, rule) in Rule::portfolio(sparse, hints, if extended { turn } else { 0 }).enumerate()
        {
            if !extended && k >= 3 {
                break;
            }
            if k > 0 {
                if let Some(d) = deadline {
                    if d.saturating_duration_since(std::time::Instant::now())
                        < std::time::Duration::from_millis(60)
                    {
                        break;
                    }
                } else {
                    break;
                }
            }
            if let Some(sol) = self.single_dive(
                problem,
                lp_solution,
                lp_solver,
                bound_overrides,
                deadline,
                rule,
                hints,
            ) {
                let obj = sign * compute_objective(problem, &sol);
                if obj < best_obj {
                    best_obj = obj;
                    best_sol = Some(sol);
                }
            }
        }
        best_sol
    }

    fn single_dive(
        &self,
        problem: &LpProblem,
        lp_solution: &[f64],
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        deadline: Option<std::time::Instant>,
        rule: Rule,
        hints: Hints<'_>,
    ) -> Option<Vec<f64>> {
        let n = problem.num_cols;
        let mut x = lp_solution.to_vec();
        let mut fixes: Vec<(usize, f64, f64)> = bound_overrides.to_vec();
        let mut fixed_mask = vec![false; n];
        for &(idx, lb, ub) in &fixes {
            if idx < n && (ub - lb).abs() < 1e-8 {
                fixed_mask[idx] = true;
            }
        }
        let max_dives = if deadline.is_some() {
            self.max_dives.min(120)
        } else {
            self.max_dives
        };
        let mut frac_vars: Vec<(usize, f64)> = Vec::new();
        let mut prefer_up = vec![false; n];
        for _dive in 0..max_dives {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }

            frac_vars.clear();
            for j in 0..n {
                if problem.integrality[j] == Integrality::Continuous || fixed_mask[j] {
                    continue;
                }
                let val = x[j];
                let frac = (val - val.round()).abs();
                if frac > 1e-6 {
                    let (up, rank) = rule.score(problem, j, val, hints);
                    prefer_up[j] = up;
                    frac_vars.push((j, rank));
                }
            }

            if frac_vars.is_empty() {
                break;
            }
            frac_vars.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
            let n_frac = frac_vars.len();

            // Batch-fix multiple nearly-integral variables at once on large problems
            // so diving converges in O(log n_frac) LP solves instead of O(n_frac).
            let near_count = frac_vars
                .iter()
                .take_while(|&&(j, _)| (x[j] - x[j].round()).abs() <= 0.05)
                .count();
            let batch_size = if near_count >= 2 {
                near_count.min((n_frac / 4).max(2)).min(32)
            } else if n_frac >= 16 {
                (n_frac / 16).clamp(2, 8)
            } else {
                1
            };

            let choose_dir = |j: usize, val: f64| -> (f64, f64) {
                let floor_val = clip(val.floor(), problem.col_lower[j], problem.col_upper[j]);
                let ceil_val = clip(val.ceil(), problem.col_lower[j], problem.col_upper[j]);
                if prefer_up[j] {
                    (ceil_val, floor_val)
                } else {
                    (floor_val, ceil_val)
                }
            };

            if batch_size > 1 {
                let saved_len = fixes.len();
                for &(j, _) in &frac_vars[..batch_size] {
                    let (first, _) = choose_dir(j, x[j]);
                    fixes.push((j, first, first));
                }
                let result = lp_solver.solve_lp_until(problem, &fixes, &[], deadline);
                if result.status == LpStatus::Optimal {
                    for &(j, _) in &frac_vars[..batch_size] {
                        fixed_mask[j] = true;
                    }
                    x = result.solution;
                    continue;
                }
                // Batch failed — roll back and fall through to single-variable 2-way dive
                fixes.truncate(saved_len);
                if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    break;
                }
            }

            // Single-variable dive on the least-fractional integer variable
            let j = frac_vars[0].0;
            let (first, second) = choose_dir(j, x[j]);

            fixes.push((j, first, first));
            let result = lp_solver.solve_lp_until(problem, &fixes, &[], deadline);
            if result.status == LpStatus::Optimal {
                fixed_mask[j] = true;
                x = result.solution;
                continue;
            }
            fixes.pop();

            if (first - second).abs() > 1e-10 {
                fixes.push((j, second, second));
                let result2 = lp_solver.solve_lp_until(problem, &fixes, &[], deadline);
                if result2.status == LpStatus::Optimal {
                    fixed_mask[j] = true;
                    x = result2.solution;
                    continue;
                }
                fixes.pop();
            }

            // Both directions infeasible — give up on this dive
            break;
        }

        if is_integer_feasible(problem, &x) {
            return Some(x);
        }

        // Try simple rounding on any remaining fractional variables
        let mut x_rounded = x.clone();
        for j in 0..n {
            match problem.integrality[j] {
                Integrality::Continuous => {}
                Integrality::Integer | Integrality::Binary => {
                    x_rounded[j] = clip(
                        x_rounded[j].round(),
                        problem.col_lower[j],
                        problem.col_upper[j],
                    );
                }
            }
        }
        if is_integer_feasible(problem, &x_rounded) {
            return Some(x_rounded);
        }

        None
    }
}

// ---------------------------------------------------------------------------
// LP-based Feasibility Pump
// ---------------------------------------------------------------------------

/// LP-based Feasibility Pump: the classical Fischetti-Glover-Lodi algorithm.
///
/// Alternates between:
/// 1. **Rounding**: Round the LP solution to nearest integer point x_bar
/// 2. **LP projection**: Solve an LP that minimizes distance to x_bar
///    using a binary linear objective and general-integer epigraphs.
pub struct LpFeasibilityPump {
    /// Maximum iterations.
    pub max_iterations: usize,
}

impl LpFeasibilityPump {
    /// Create a new LP feasibility pump.
    pub fn new() -> Self {
        Self { max_iterations: 50 }
    }

    /// Run the feasibility pump using the provided LP solver.
    pub fn run_with_lp_solver(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
    ) -> Option<Vec<f64>> {
        self.run_with_lp_solver_until(problem, lp_solution, lp_solver, bound_overrides, None)
    }

    /// Run the feasibility pump with an optional wall-clock deadline.
    pub fn run_with_lp_solver_until(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        deadline: Option<std::time::Instant>,
    ) -> Option<Vec<f64>> {
        let n = problem.num_cols;
        let mut x_lp = lp_solution.to_vec();
        let mut projection = None;
        let valid = |x: &[f64]| {
            is_integer_feasible(problem, x)
                && bound_overrides
                    .iter()
                    .all(|&(j, l, u)| x[j] >= l - 1e-7 && x[j] <= u + 1e-7)
        };
        let mut prev_roundings: Vec<Vec<f64>> = Vec::new();
        let max_iters = if deadline.is_some() {
            self.max_iterations.min(25)
        } else {
            self.max_iterations
        };

        for _iter in 0..max_iters {
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                break;
            }
            // Step 1: Round integer variables
            let mut x_rounded = x_lp.clone();
            for j in 0..n {
                match problem.integrality[j] {
                    Integrality::Continuous => {}
                    Integrality::Integer | Integrality::Binary => {
                        x_rounded[j] = clip(
                            x_rounded[j].round(),
                            problem.col_lower[j],
                            problem.col_upper[j],
                        );
                    }
                }
            }

            // Check if the rounded solution is already feasible
            if valid(&x_rounded) {
                return Some(x_rounded);
            }

            // Detect cycling: if we've seen this rounding before, perturb
            let is_cycling = prev_roundings.iter().any(|prev| {
                prev.iter()
                    .zip(x_rounded.iter())
                    .all(|(a, b)| (a - b).abs() < 1e-8)
            });

            if is_cycling {
                // Perturb: flip some variables to escape the cycle
                for j in 0..n {
                    if problem.integrality[j] == Integrality::Continuous {
                        continue;
                    }
                    // Use a simple deterministic perturbation based on iteration
                    // and variable index to avoid repeated cycles
                    let hash = (j.wrapping_mul(2654435769) ^ _iter.wrapping_mul(1103515245)) % 100;
                    if hash < 30 {
                        // Flip this variable
                        let val = x_rounded[j];
                        if (val - problem.col_lower[j]).abs() < 1e-8 {
                            x_rounded[j] =
                                clip(val + 1.0, problem.col_lower[j], problem.col_upper[j]);
                        } else {
                            x_rounded[j] =
                                clip(val - 1.0, problem.col_lower[j], problem.col_upper[j]);
                        }
                    }
                }

                // Check perturbed
                if valid(&x_rounded) {
                    return Some(x_rounded);
                }
            }

            // Remember this rounding (keep last 10)
            prev_roundings.push(x_rounded.clone());
            if prev_roundings.len() > 10 {
                prev_roundings.remove(0);
            }

            // One fixed recourse attempt can finish immediately. On failure
            // allow every integer to move in the distance minimization.
            if _iter == 0 && problem.num_integers() < n {
                let mut fixes = bound_overrides.to_vec();
                fixes.extend(
                    (0..n)
                        .filter(|&j| problem.integrality[j] != Integrality::Continuous)
                        .map(|j| (j, x_rounded[j], x_rounded[j])),
                );
                let r = lp_solver.solve_lp_until(problem, &fixes, &[], deadline);
                if r.status == LpStatus::Optimal && valid(&r.solution) {
                    return Some(r.solution);
                }
            }
            if deadline.is_some_and(|t| std::time::Instant::now() >= t) {
                break;
            }
            if projection.is_none() {
                projection = Some(crate::projection::Projection::start(
                    problem,
                    bound_overrides,
                    lp_solver,
                )?);
            }
            x_lp = projection.as_mut()?.project(
                problem,
                &x_rounded,
                0.25 * 0.8f64.powi(_iter as i32),
                deadline,
            )?;
            if valid(&x_lp) {
                return Some(x_lp);
            }
        }

        None
    }
}

// ---------------------------------------------------------------------------
// Enumeration Rounding Heuristic
// ---------------------------------------------------------------------------

/// For small MIPs (few integer variables), try all 2^n combinations of
/// floor/ceil for integer variables and check feasibility of each.
///
/// This is exhaustive but only practical for small numbers of integer variables
/// (up to about 20-25). For problems with many integer variables but where
/// the LP solution has very few fractional variables, this can be very effective.
struct EnumerationRounding {
    /// Maximum number of fractional variables to enumerate over.
    max_fractional: usize,
}

impl EnumerationRounding {
    fn new() -> Self {
        Self { max_fractional: 20 }
    }

    #[cfg(test)]
    fn run(&mut self, problem: &LpProblem, lp_solution: &[f64]) -> Option<Vec<f64>> {
        self.run_until(problem, lp_solution, None)
    }

    fn run_until(
        &self,
        p: &LpProblem,
        lp: &[f64],
        deadline: Option<std::time::Instant>,
    ) -> Option<Vec<f64>> {
        let stopped = || {
            xepa_core::execution::cancelled()
                || deadline.is_some_and(|end| std::time::Instant::now() >= end)
        };
        if lp.len() != p.num_cols || stopped() {
            return None;
        }
        let mut choices = Vec::new();
        for (j, &v) in lp.iter().enumerate() {
            if p.integrality[j] != Integrality::Continuous && (v - v.round()).abs() > 1e-6 {
                if choices.len() == self.max_fractional {
                    return None;
                }
                choices.push(j);
            }
        }
        // A reflected Gray code flips exactly one column per step.
        // Place sparse columns in the frequently changing low bits.
        choices.sort_unstable_by_key(|&j| p.a_matrix.col_slice(j).0.len());
        let count = 1usize.checked_shl(choices.len() as u32)?;
        let mut work = 0usize;
        for (k, &j) in choices.iter().enumerate() {
            let flips = count >> (k + 1);
            work = work.saturating_add(flips.saturating_mul(1 + p.a_matrix.col_slice(j).0.len()));
        }
        if work > 2_000_000 {
            return None;
        }
        let mut x = lp.to_vec();
        let sign = if p.sense == ObjSense::Minimize {
            1.
        } else {
            -1.
        };
        for (j, v) in x.iter_mut().enumerate() {
            if p.integrality[j] != Integrality::Continuous {
                let (l, u) = (p.col_lower[j].ceil(), p.col_upper[j].floor());
                if l > u {
                    return None;
                }
                *v = v.round().clamp(l, u);
            }
        }
        let mut other = Vec::with_capacity(choices.len());
        for &j in &choices {
            let (l, u) = (p.col_lower[j].ceil(), p.col_upper[j].floor());
            let mut a = lp[j].floor().clamp(l, u);
            let mut b = lp[j].ceil().clamp(l, u);
            if sign * p.cost[j] < 0. {
                std::mem::swap(&mut a, &mut b);
            }
            x[j] = a;
            other.push(b);
        }
        let mut activity = compute_activities(p, &x);
        let bad = |i: usize, v: f64| {
            usize::from(!v.is_finite() || v < p.row_lower[i] - 1e-6 || v > p.row_upper[i] + 1e-6)
        };
        let mut violations: usize = activity.iter().enumerate().map(|(i, &v)| bad(i, v)).sum();
        let mut score = f64::INFINITY;
        let mut saved = Vec::with_capacity(choices.len());
        for step in 0..count {
            if step % 256 == 0 && stopped() {
                break;
            }
            if step != 0 {
                let k = step.trailing_zeros() as usize;
                let j = choices[k];
                std::mem::swap(&mut x[j], &mut other[k]);
                let delta = x[j] - other[k];
                let (rows, values) = p.a_matrix.col_slice(j);
                for (&i, &coef) in rows.iter().zip(values) {
                    violations -= bad(i, activity[i]);
                    activity[i] = delta.mul_add(coef, activity[i]);
                    violations += bad(i, activity[i]);
                }
            }
            if violations == 0 {
                let value = sign * choices.iter().map(|&j| p.cost[j] * x[j]).sum::<f64>();
                if value < score {
                    score = value;
                    saved.clear();
                    saved.extend(choices.iter().map(|&j| x[j]));
                    if step == 0 {
                        break;
                    }
                }
            }
        }
        if !score.is_finite() {
            return None;
        }
        for (&j, v) in choices.iter().zip(saved) {
            x[j] = v;
        }
        // Accumulated activities can drift. Only a fresh original-space
        // feasibility check may release the heuristic candidate.
        is_integer_feasible(p, &x).then_some(x)
    }
}

// ---------------------------------------------------------------------------
// Heuristic Manager
// ---------------------------------------------------------------------------

/// Manages and runs multiple heuristics in priority order.
pub struct HeuristicManager {
    heuristics: Vec<Box<dyn PrimalHeuristic>>,
    /// Total number of feasible solutions found.
    pub solutions_found: usize,
    /// LP diving heuristic (separate because it needs an LP solver).
    lp_diving: LpDivingHeuristic,
    /// LP feasibility pump (separate because it needs an LP solver).
    lp_feas_pump: LpFeasibilityPump,
    /// Enumeration rounding for small instances.
    enum_rounding: EnumerationRounding,
    /// Counter for run_all calls (to control frequency).
    call_count: usize,
}

impl HeuristicManager {
    /// Create a new heuristic manager with default heuristics.
    pub fn new() -> Self {
        let mut heuristics: Vec<Box<dyn PrimalHeuristic>> = vec![
            Box::new(RoundingHeuristic::new()),
            Box::new(super::general_heuristics::ZiRoundingHeuristic::new()),
            Box::new(PropagationRounding::new()),
            Box::new(super::general_heuristics::ShiftAndPropagateHeuristic::new()),
            Box::new(FeasibilityPump::new()),
            Box::new(DivingHeuristic::new()),
            Box::new(RinsHeuristic::new()),
        ];

        // Sort by priority (highest first)
        heuristics.sort_by(|a, b| b.priority().cmp(&a.priority()));

        Self {
            heuristics,
            solutions_found: 0,
            lp_diving: LpDivingHeuristic::new(),
            lp_feas_pump: LpFeasibilityPump::new(),
            enum_rounding: EnumerationRounding::new(),
            call_count: 0,
        }
    }

    /// Run all heuristics and return the best feasible solution found.
    pub fn run_all(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        incumbent: Option<&[f64]>,
    ) -> Option<Vec<f64>> {
        let mut best_solution: Option<Vec<f64>> = None;
        let mut best_obj = match problem.sense {
            ObjSense::Minimize => f64::INFINITY,
            ObjSense::Maximize => f64::NEG_INFINITY,
        };

        for heuristic in &mut self.heuristics {
            if let Some(sol) = heuristic.run(problem, lp_solution, incumbent) {
                let obj = compute_objective(problem, &sol);
                let is_better = match problem.sense {
                    ObjSense::Minimize => obj < best_obj - 1e-8,
                    ObjSense::Maximize => obj > best_obj + 1e-8,
                };

                if is_better {
                    best_obj = obj;
                    best_solution = Some(sol);
                    self.solutions_found += 1;
                }
            }
        }

        best_solution
    }

    /// Run all heuristics including LP-solver-aware ones.
    ///
    /// This is the primary method used during branch-and-bound. It runs both
    /// the basic heuristics (rounding, simple diving) and the LP-solver-aware
    /// heuristics (LP diving, LP feasibility pump) which are much more
    /// effective on real-world instances.
    ///
    /// `lp_solver`: The LP solver for re-solving relaxations
    /// `bound_overrides`: Current node's bound overrides (from branching)
    /// `is_root`: Whether this is the root node (controls frequency)
    #[allow(unused_assignments)]
    pub fn run_all_with_lp_solver(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        incumbent: Option<&[f64]>,
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        is_root: bool,
    ) -> Option<Vec<f64>> {
        self.run_all_with_lp_solver_budgeted(
            problem,
            lp_solution,
            incumbent,
            lp_solver,
            bound_overrides,
            is_root,
            None,
        )
    }

    #[allow(unused_assignments)]
    pub fn run_all_with_lp_solver_budgeted(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        incumbent: Option<&[f64]>,
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        is_root: bool,
        budget: Option<std::time::Duration>,
    ) -> Option<Vec<f64>> {
        self.run_node(
            problem,
            lp_solution,
            incumbent,
            lp_solver,
            bound_overrides,
            is_root,
            budget,
            Hints {
                incumbent,
                ..Hints::default()
            },
        )
    }

    pub(super) fn run_node(
        &mut self,
        problem: &LpProblem,
        lp_solution: &[f64],
        incumbent: Option<&[f64]>,
        lp_solver: &dyn LpSolver,
        bound_overrides: &[(usize, f64, f64)],
        is_root: bool,
        budget: Option<std::time::Duration>,
        hints: Hints<'_>,
    ) -> Option<Vec<f64>> {
        let deadline = budget.and_then(|d| std::time::Instant::now().checked_add(d));
        self.call_count += 1;
        let mut best_solution: Option<Vec<f64>> = None;
        let mut best_obj = match problem.sense {
            ObjSense::Minimize => f64::INFINITY,
            ObjSense::Maximize => f64::NEG_INFINITY,
        };

        let is_better = |obj: f64, best: f64, sense: ObjSense| -> bool {
            match sense {
                ObjSense::Minimize => obj < best - 1e-8,
                ObjSense::Maximize => obj > best + 1e-8,
            }
        };

        // 1b. Zero-Objective feasibility fallback at root when no incumbent exists yet.
        if is_root
            && incumbent.is_none()
            && best_solution.is_none()
            && deadline.is_none_or(|d| d > std::time::Instant::now())
        {
            let rem = deadline.map_or(0.08, |d| {
                d.saturating_duration_since(std::time::Instant::now())
                    .as_secs_f64()
                    .min(0.08)
            });
            if let Some(sol) = super::general_heuristics::zero_objective_feasibility(problem, rem) {
                let obj = compute_objective(problem, &sol);
                if is_better(obj, best_obj, problem.sense) {
                    best_obj = obj;
                    best_solution = Some(sol);
                    self.solutions_found += 1;
                }
            }
        }

        // 1. Always run fast heuristics (rounding, propagation rounding)
        for heuristic in self.heuristics.iter_mut() {
            if heuristic.name() == "RINS"
                && (incumbent.is_none()
                    || deadline.is_some_and(|d| {
                        d.saturating_duration_since(std::time::Instant::now())
                            .as_millis()
                            < 45
                    }))
            {
                continue;
            }
            if let Some(sol) = heuristic.run(problem, lp_solution, incumbent) {
                let obj = compute_objective(problem, &sol);
                if is_better(obj, best_obj, problem.sense) {
                    best_obj = obj;
                    best_solution = Some(sol);
                    self.solutions_found += 1;
                }
            }
            if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                return best_solution;
            }
        }

        // 2. Enumeration rounding for small number of fractional vars
        if let Some(sol) = self.enum_rounding.run_until(problem, lp_solution, deadline) {
            let obj = compute_objective(problem, &sol);
            if is_better(obj, best_obj, problem.sense) {
                best_obj = obj;
                best_solution = Some(sol);
                self.solutions_found += 1;
            }
        }

        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return best_solution;
        }

        // 3. LP-based heuristics (strictly time-budgeted so root never stalls)
        let run_lp_heuristics = is_root || self.call_count % 10 == 0 || best_solution.is_none();

        if run_lp_heuristics {
            let half_deadline = deadline.map(|end| {
                let now = std::time::Instant::now();
                end - end.saturating_duration_since(now) / 2
            });
            if let Some(sol) = self.lp_feas_pump.run_with_lp_solver_until(
                problem,
                lp_solution,
                lp_solver,
                bound_overrides,
                half_deadline,
            ) {
                let obj = compute_objective(problem, &sol);
                if is_better(obj, best_obj, problem.sense) {
                    best_obj = obj;
                    best_solution = Some(sol);
                    self.solutions_found += 1;
                }
            }

            if !deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                if let Some(sol) = self.lp_diving.run_node(
                    problem,
                    lp_solution,
                    lp_solver,
                    bound_overrides,
                    deadline,
                    Hints {
                        incumbent: best_solution.as_deref().or(hints.incumbent),
                        ..hints
                    },
                    if is_root { 0 } else { self.call_count },
                ) {
                    let obj = compute_objective(problem, &sol);
                    if is_better(obj, best_obj, problem.sense) {
                        let _best_obj = obj;
                        best_solution = Some(sol);
                        self.solutions_found += 1;
                    }
                }
            }
        }

        best_solution
    }

    /// Number of heuristics registered.
    pub fn num_heuristics(&self) -> usize {
        self.heuristics.len()
    }
}

impl Default for HeuristicManager {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::sparse::CscMatrix;

    #[test]
    fn a_small_box_violation_cannot_buy_a_false_cutoff() {
        let mut p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n E a\nCOLUMNS\n x obj 1e6 a 1\n y obj -1e6 a 1\nRHS\n r a 1\nBOUNDS\n UP b y 1\nENDATA\n"
        ).unwrap());
        let x = [-1e-11, 1. + 1e-11];
        p.offset = 1e6;
        assert!(is_integer_feasible(&p, &x));
        assert!(compute_objective(&p, &x) < -1e-6);
        assert!(!valid_incumbent(&p, &x));
        let repaired = refine_recourse(&p, &x, false).unwrap();
        assert_eq!(repaired, [0., 1.]);
        assert_eq!(compute_objective(&p, &repaired), 0.);
        assert!(refine_recourse(&p, &[f64::INFINITY, 1.], false).is_none());
    }

    #[test]
    fn recourse_midpoint_stays_inside_the_box_and_rechecks_rows() {
        let mut p = LpProblem::from_owned_mps(
            xepa_core::mps::parse_mps_str(
                "NAME t\nROWS\n N obj\n L a\nCOLUMNS\n x obj 1e6 a 1\nRHS\n r a -2e-11\nENDATA\n",
            )
            .unwrap(),
        );
        assert_eq!(refine_recourse(&p, &[0.], false).unwrap(), [0.]);
        p.row_upper[0] = -1e-7;
        assert!(refine_recourse(&p, &[-1e-7], false).is_none());
    }

    #[test]
    fn opposite_rows_recover_a_pinned_continuous_value() {
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n L a\n G b\nCOLUMNS\n x obj -7 a 0.1\n x b 1\nRHS\n rhs a 0.3 b 3\nENDATA\n"
        ).unwrap());
        let fixed = refine_recourse(&p, &[3.0000002], false).unwrap();
        assert!((fixed[0] - 3.).abs() < 1e-14);
    }

    #[test]
    fn sparse_projection_repairs_coupled_dispatch_with_fixed_integers() {
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n E a\n E b\nCOLUMNS\n x a 1 b 1\n y a 1 b -1\n z a 1 b 1\nRHS\n r a 3 b 1\nBOUNDS\n BV b z\nENDATA\n"
        ).unwrap());
        let end = std::time::Instant::now() + std::time::Duration::from_secs(1);
        let candidate = [1. + 5e-8, 1., 1.];
        assert!(!valid_incumbent(&p, &candidate));
        let x = project_recourse(&p, &candidate, end).unwrap();
        assert!(valid_incumbent(&p, &x));
        assert_eq!(x[2], 1.);
    }

    #[test]
    fn decimal_endpoint_does_not_force_a_worse_integer() {
        // 0.3 / 0.1 rounds below three. A floor alone loses a unit.
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n L r\nCOLUMNS\n x obj -1 r 0.1\nRHS\n rhs r 0.3\nBOUNDS\n UI b x 5\nENDATA\n"
        ).unwrap());
        assert_eq!(refine_recourse(&p, &[3.], true).unwrap(), vec![3.]);
    }

    /// Simple knapsack problem:
    ///   max  5*x0 + 4*x1 + 3*x2
    ///   s.t. 2*x0 + 3*x1 + 2*x2 <= 5
    ///        x0, x1, x2 in {0, 1}
    fn binary_knapsack() -> LpProblem {
        let rows = vec![0, 0, 0];
        let cols = vec![0, 1, 2];
        let vals = vec![2.0, 3.0, 2.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 3);

        LpProblem {
            name: "binary_knapsack".to_string(),
            num_rows: 1,
            num_cols: 3,
            a_matrix,
            cost: vec![-5.0, -4.0, -3.0], // negate for maximization as min
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![1.0, 1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![5.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["capacity".into()],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        }
    }

    /// Simple problem where rounding works:
    ///   min x0 + x1
    ///   s.t. x0 + x1 >= 1
    ///        x0, x1 in {0, 1}
    fn easy_mip() -> LpProblem {
        let rows = vec![0, 0];
        let cols = vec![0, 1];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 2);

        LpProblem {
            name: "easy_mip".to_string(),
            num_rows: 1,
            num_cols: 2,
            a_matrix,
            cost: vec![1.0, 1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![1.0, 1.0],
            row_lower: vec![1.0],
            row_upper: vec![f64::INFINITY],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["c0".into()],
            integrality: vec![Integrality::Binary, Integrality::Binary],
        }
    }

    /// Assignment problem:
    ///   min -x0 - x1  (maximize coverage)
    ///   s.t. x0 + x1 <= 1  (at most one)
    ///        x0, x1 in {0, 1}
    fn assignment_problem() -> LpProblem {
        let rows = vec![0, 0];
        let cols = vec![0, 1];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 2);

        LpProblem {
            name: "assignment".to_string(),
            num_rows: 1,
            num_cols: 2,
            a_matrix,
            cost: vec![-1.0, -1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![1.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["assign".into()],
            integrality: vec![Integrality::Binary, Integrality::Binary],
        }
    }

    /// Constrained problem where simple rounding fails but propagation works.
    ///   min x0 + x1 + x2
    ///   s.t. x0 + x1 + x2 = 2    (exactly 2 of 3)
    ///        x0, x1, x2 in {0, 1}
    fn constrained_mip() -> LpProblem {
        let rows = vec![0, 0, 0];
        let cols = vec![0, 1, 2];
        let vals = vec![1.0, 1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 3);

        LpProblem {
            name: "constrained".to_string(),
            num_rows: 1,
            num_cols: 3,
            a_matrix,
            cost: vec![1.0, 1.0, 1.0],
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![1.0, 1.0, 1.0],
            row_lower: vec![2.0],
            row_upper: vec![2.0], // equality
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["eq".into()],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        }
    }

    // ------- Existing tests (unchanged) -------

    #[test]
    fn is_integer_feasible_check() {
        let problem = easy_mip();

        // Feasible: x0=1, x1=0. Sum=1 >= 1. Both binary.
        assert!(is_integer_feasible(&problem, &[1.0, 0.0]));

        // Feasible: x0=1, x1=1. Sum=2 >= 1. Both binary.
        assert!(is_integer_feasible(&problem, &[1.0, 1.0]));

        // Infeasible (integrality): x0=0.5, x1=0.5
        assert!(!is_integer_feasible(&problem, &[0.5, 0.5]));

        // Infeasible (constraint): x0=0, x1=0. Sum=0 < 1.
        assert!(!is_integer_feasible(&problem, &[0.0, 0.0]));
    }

    #[test]
    fn compute_objective_test() {
        let problem = easy_mip();
        assert!((compute_objective(&problem, &[1.0, 0.0]) - 1.0).abs() < 1e-8);
        assert!((compute_objective(&problem, &[1.0, 1.0]) - 2.0).abs() < 1e-8);
    }

    #[test]
    fn rounding_finds_solution() {
        let problem = easy_mip();
        let mut heuristic = RoundingHeuristic::new();

        // LP solution close to a feasible integer point
        let lp_sol = vec![0.8, 0.7];
        let result = heuristic.run(&problem, &lp_sol, None);

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
    }

    #[test]
    fn rounding_name_and_priority() {
        let h = RoundingHeuristic::new();
        assert_eq!(h.name(), "Rounding");
        assert_eq!(h.priority(), 100);
    }

    #[test]
    fn diving_finds_solution() {
        let problem = easy_mip();
        let mut heuristic = DivingHeuristic::new();

        // LP relaxation with fractional values
        let lp_sol = vec![0.6, 0.6];
        let result = heuristic.run(&problem, &lp_sol, None);

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
    }

    #[test]
    fn diving_on_knapsack() {
        let problem = binary_knapsack();
        let mut heuristic = DivingHeuristic::new();

        // LP solution: x0=1, x1=0.5, x2=0.75 (fractional)
        let lp_sol = vec![1.0, 0.5, 0.75];
        let result = heuristic.run(&problem, &lp_sol, None);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
        }
        // Diving may or may not find solution; just check it doesn't crash
    }

    #[test]
    fn feasibility_pump_finds_solution() {
        let problem = easy_mip();
        let mut heuristic = FeasibilityPump::new();

        let lp_sol = vec![0.6, 0.6];
        let result = heuristic.run(&problem, &lp_sol, None);

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
    }

    #[test]
    fn rins_requires_incumbent() {
        let problem = easy_mip();
        let mut heuristic = RinsHeuristic::new();

        let lp_sol = vec![0.6, 0.6];
        // No incumbent => None
        assert!(heuristic.run(&problem, &lp_sol, None).is_none());
    }

    #[test]
    fn rins_with_incumbent() {
        let problem = easy_mip();
        let mut heuristic = RinsHeuristic::new();

        let lp_sol = vec![0.9, 0.1];
        let incumbent = vec![1.0, 0.0];

        let result = heuristic.run(&problem, &lp_sol, Some(&incumbent));
        // LP rounds to (1,0) and incumbent is (1,0), they agree
        // So RINS should fix both and return (1,0) if feasible
        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
        }
    }

    #[test]
    fn heuristic_manager_runs_all() {
        let problem = easy_mip();
        let mut manager = HeuristicManager::new();

        assert_eq!(manager.num_heuristics(), 7); // Includes ZI-Rounding, PropagationRounding, ShiftAndPropagate

        let lp_sol = vec![0.8, 0.7];
        let result = manager.run_all(&problem, &lp_sol, None);

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
        assert!(manager.solutions_found > 0);
    }

    #[test]
    fn heuristic_manager_with_incumbent() {
        let problem = easy_mip();
        let mut manager = HeuristicManager::new();

        let lp_sol = vec![0.8, 0.7];
        let incumbent = vec![1.0, 1.0];
        let result = manager.run_all(&problem, &lp_sol, Some(&incumbent));

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
    }

    #[test]
    fn diving_on_assignment() {
        let problem = assignment_problem();
        let mut heuristic = DivingHeuristic::new();

        // LP relaxation: both at 0.5 (optimal LP relaxation of x0+x1<=1, min -x0-x1)
        let lp_sol = vec![0.5, 0.5];
        let result = heuristic.run(&problem, &lp_sol, None);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
            // Should pick one of the two to be 1
            let sum: f64 = sol.iter().sum();
            assert!(sum <= 1.0 + 1e-6);
        }
    }

    #[test]
    fn rounding_on_assignment() {
        let problem = assignment_problem();
        let mut heuristic = RoundingHeuristic::new();

        // LP at exact 0.5 rounds to 0 for both, which violates no constraint
        // (no >= constraint here)
        let lp_sol = vec![0.0, 0.0];
        let result = heuristic.run(&problem, &lp_sol, None);
        // (0,0) is feasible for x0+x1<=1
        assert!(result.is_some());
    }

    // ------- New tests for the new heuristics -------

    #[test]
    fn propagation_rounding_finds_solution() {
        let problem = easy_mip();
        let mut heuristic = PropagationRounding::new();

        let lp_sol = vec![0.8, 0.7];
        let result = heuristic.run(&problem, &lp_sol, None);

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
    }

    #[test]
    fn propagation_rounding_name_and_priority() {
        let h = PropagationRounding::new();
        assert_eq!(h.name(), "PropagationRounding");
        assert_eq!(h.priority(), 95);
    }

    #[test]
    fn propagation_rounding_on_knapsack() {
        let problem = binary_knapsack();
        let mut heuristic = PropagationRounding::new();

        // LP relaxation with fractional values
        let lp_sol = vec![1.0, 0.33, 1.0];
        let result = heuristic.run(&problem, &lp_sol, None);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
        }
    }

    #[test]
    fn propagation_rounding_on_constrained() {
        let problem = constrained_mip();
        let mut heuristic = PropagationRounding::new();

        // LP solution: all at 2/3 (optimal LP relaxation of sum = 2, min sum)
        let lp_sol = vec![0.667, 0.667, 0.667];
        let result = heuristic.run(&problem, &lp_sol, None);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
            // Should find one of: (1,1,0), (1,0,1), (0,1,1)
            let sum: f64 = sol.iter().sum();
            assert!((sum - 2.0).abs() < 1e-6, "Sum should be 2, got {sum}");
        }
    }

    #[test]
    fn enumeration_rounding_finds_constrained_solution() {
        let problem = constrained_mip();
        let mut heuristic = EnumerationRounding::new();

        // LP solution: all at 2/3
        let lp_sol = vec![0.667, 0.667, 0.667];
        let result = heuristic.run(&problem, &lp_sol);

        assert!(
            result.is_some(),
            "Enumeration should find a solution for 3 binary vars"
        );
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
        let sum: f64 = sol.iter().sum();
        assert!((sum - 2.0).abs() < 1e-6, "Sum should be 2, got {sum}");
    }

    #[test]
    fn enumeration_rounding_skips_large_instances() {
        let problem = constrained_mip();
        let mut heuristic = EnumerationRounding { max_fractional: 1 };

        // 3 fractional vars > max_fractional=1
        let lp_sol = vec![0.667, 0.667, 0.667];
        let result = heuristic.run(&problem, &lp_sol);
        assert!(result.is_none());
    }

    #[test]
    fn lp_diving_with_simple_solver() {
        // Test LP diving with the SimpleLpSolver
        use crate::SimpleLpSolver;

        let problem = easy_mip();
        let solver = SimpleLpSolver;
        let mut heuristic = LpDivingHeuristic::new();

        let lp_sol = vec![0.6, 0.6];
        let result = heuristic.run_with_lp_solver(&problem, &lp_sol, &solver, &[]);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
        }
    }

    #[test]
    fn lp_feasibility_pump_with_simple_solver() {
        use crate::SimpleLpSolver;

        let problem = easy_mip();
        let solver = SimpleLpSolver;
        let mut heuristic = LpFeasibilityPump::new();

        let lp_sol = vec![0.6, 0.6];
        let result = heuristic.run_with_lp_solver(&problem, &lp_sol, &solver, &[]);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
        }
    }

    #[test]
    fn heuristic_manager_with_lp_solver() {
        use crate::SimpleLpSolver;

        let problem = easy_mip();
        let solver = SimpleLpSolver;
        let mut manager = HeuristicManager::new();

        let lp_sol = vec![0.8, 0.7];
        let result = manager.run_all_with_lp_solver(&problem, &lp_sol, None, &solver, &[], true);

        assert!(result.is_some());
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
        assert!(manager.solutions_found > 0);
    }

    #[test]
    fn propagation_rounding_on_assignment() {
        let problem = assignment_problem();
        let mut heuristic = PropagationRounding::new();

        let lp_sol = vec![0.5, 0.5];
        let result = heuristic.run(&problem, &lp_sol, None);

        if let Some(ref sol) = result {
            assert!(is_integer_feasible(&problem, sol));
        }
    }

    #[test]
    fn gray_rounding_matches_full_enumeration_with_signed_and_fractional_boxes() {
        let mut state = 169_u64;
        let mut draw = |n| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) % n) as f64
        };
        let mut p = constrained_mip();
        p.num_cols = 8;
        p.num_rows = 4;
        p.col_names.clear();
        p.row_names.clear();
        p.integrality = vec![Integrality::Integer; 8];
        p.integrality[7] = Integrality::Continuous;
        p.col_lower = vec![-2.; 8];
        p.col_upper = vec![2.; 8];
        p.col_lower[1] = -0.8;
        p.col_upper[4] = 1.1;
        let lp: [f64; 8] = [-0.6, -0.2, 1.25, 0.6, 1.05, -1.2, 0.77, 0.5];
        let mut heuristic = EnumerationRounding::new();
        for trial in 0..if cfg!(debug_assertions) { 100 } else { 10_000 } {
            p.sense = if trial % 2 == 0 {
                ObjSense::Minimize
            } else {
                ObjSense::Maximize
            };
            let sign = if trial % 2 == 0 { 1. } else { -1. };
            p.cost = (0..8).map(|_| draw(17) - 8.).collect();
            p.row_lower = (0..4).map(|_| draw(9) - 10.).collect();
            p.row_upper = (0..4).map(|_| draw(8) + 1.).collect();
            let values: Vec<_> = (0..32).map(|_| draw(7) - 3.).collect();
            let rs: Vec<_> = (0..32).map(|k| k % 4).collect();
            let js: Vec<_> = (0..32).map(|k| k / 4).collect();
            p.a_matrix = CscMatrix::from_coo(&rs, &js, &values, 4, 8);
            let mut best = f64::INFINITY;
            for mask in 0..128 {
                let mut x = lp;
                for j in 0..7 {
                    x[j] = if mask & (1 << j) == 0 {
                        lp[j].floor()
                    } else {
                        lp[j].ceil()
                    };
                }
                if is_integer_feasible(&p, &x) {
                    best = best.min(sign * compute_objective(&p, &x));
                }
            }
            let result = heuristic.run(&p, &lp);
            if let Some(x) = result {
                assert!(is_integer_feasible(&p, &x));
                assert_eq!(sign * compute_objective(&p, &x), best);
            } else {
                assert!(!best.is_finite(), "missed trial {trial}");
            }
        }
        assert!(
            heuristic
                .run_until(&p, &lp, Some(std::time::Instant::now()))
                .is_none()
        );
    }

    #[test]
    fn gray_rounding_handles_sparse_moves_on_large_models() {
        let mut p = constrained_mip();
        p.num_cols = 50_000;
        p.col_names.clear();
        p.integrality = vec![Integrality::Continuous; p.num_cols];
        p.integrality[..17].fill(Integrality::Binary);
        p.cost = (0..p.num_cols).map(|j| (j + 1) as f64).collect();
        p.col_lower = vec![0.; p.num_cols];
        p.col_upper = vec![1.; p.num_cols];
        p.row_lower[0] = 8.;
        p.row_upper[0] = 8.;
        p.a_matrix = CscMatrix::from_coo(
            &[0; 17],
            &(0..17).collect::<Vec<_>>(),
            &[1.; 17],
            1,
            p.num_cols,
        );
        let mut lp = vec![0.; p.num_cols];
        lp[..17].fill(8. / 17.);
        let x = EnumerationRounding::new().run(&p, &lp).unwrap();
        assert_eq!(compute_objective(&p, &x), 36.);
    }

    #[test]
    fn enumeration_all_integer() {
        let problem = easy_mip();
        let mut heuristic = EnumerationRounding::new();

        // Already integer LP solution
        let lp_sol = vec![1.0, 0.0];
        let result = heuristic.run(&problem, &lp_sol);
        assert!(result.is_some());
        assert!(is_integer_feasible(&problem, result.as_ref().unwrap()));
    }

    #[test]
    fn enumeration_knapsack() {
        let problem = binary_knapsack();
        let mut heuristic = EnumerationRounding::new();

        let lp_sol = vec![1.0, 0.5, 0.75];
        let result = heuristic.run(&problem, &lp_sol);

        assert!(
            result.is_some(),
            "Enumeration should find knapsack solution"
        );
        let sol = result.unwrap();
        assert!(is_integer_feasible(&problem, &sol));
    }

    #[test]
    fn heuristic_helper_functions() {
        let problem = easy_mip();

        // Test compute_activities
        let x = vec![1.0, 0.5];
        let ax = compute_activities(&problem, &x);
        assert!((ax[0] - 1.5).abs() < 1e-8);

        // Test constraints_satisfied
        assert!(constraints_satisfied(&problem, &ax)); // 1.5 >= 1.0

        let ax_bad = vec![0.5];
        assert!(!constraints_satisfied(&problem, &ax_bad)); // 0.5 < 1.0

        // Test total_violation
        let viol = total_violation(&problem, &ax_bad);
        assert!((viol - 0.5).abs() < 1e-8);
    }
}
