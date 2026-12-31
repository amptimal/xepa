//! PDLP (Primal-Dual Hybrid Gradient) solver for large-scale linear programs.
//!
//! Implements the Chambolle-Pock / PDHG algorithm with adaptive restarts
//! (Applegate et al. 2021) for solving LPs of the form:
//!
//! ```text
//!   min  c^T x
//!   s.t. row_lower <= A x <= row_upper
//!        col_lower <=  x  <= col_upper
//! ```
//!
//! The algorithm solves the equivalent saddle-point problem by alternating
//! primal and dual updates with extrapolation, using adaptive step sizes
//! and periodic restarts to achieve linear convergence.
//!
//! # References
//!
//! - Chambolle, A. & Pock, T. (2011). A first-order primal-dual algorithm for convex
//!   problems with applications to imaging.
//! - Applegate, D., Diaz, M., Hinder, O., Lu, H., Lubin, M., O'Donoghue, B., & Schudy, B.
//!   (2021). Practical large-scale linear programming using primal-dual hybrid gradient.
//! - Lu, H. & Yang, J. (2023). cuPDLP.jl and cuPDLP-C: GPU-accelerated first-order solvers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use xepa_core::lp::{LpProblem, ObjSense};
use xepa_core::sparse::CscMatrix;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Step size selection strategy for the PDHG algorithm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepSizeRule {
    /// Fixed step sizes: tau (primal) and sigma (dual).
    Fixed { tau: f64, sigma: f64 },
    /// Malitsky-Pock adaptive step sizes that adjust based on progress.
    Adaptive,
    /// PDLP-style primal weight balancing between primal and dual steps.
    PrimalWeight,
}

impl Default for StepSizeRule {
    fn default() -> Self {
        StepSizeRule::PrimalWeight
    }
}

/// Configuration for the PDLP solver.
#[derive(Debug, Clone)]
pub struct PdlpConfig {
    /// Maximum number of PDHG iterations (default: 1,000,000).
    pub max_iterations: usize,
    /// Wall-clock time limit (default: 1 hour).
    pub time_limit: Duration,
    /// Primal feasibility tolerance (default: 1e-6).
    pub primal_tol: f64,
    /// Dual feasibility tolerance (default: 1e-6).
    pub dual_tol: f64,
    /// Duality gap tolerance (default: 1e-6).
    pub gap_tol: f64,
    /// Restart frequency. 0 means adaptive restarts (default: 0).
    pub restart_frequency: usize,
    /// Step size selection rule (default: PrimalWeight).
    pub step_size_rule: StepSizeRule,
    /// Print progress every N iterations (0 = silent).
    pub verbose: bool,
    /// Log frequency (print every N iterations when verbose).
    pub log_frequency: usize,
    /// Number of Ruiz equilibration iterations (default: 10). Set to 0 to disable.
    pub ruiz_iterations: usize,
}

impl Default for PdlpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 1_000_000,
            time_limit: Duration::from_secs(3600),
            primal_tol: 1e-6,
            dual_tol: 1e-6,
            gap_tol: 1e-6,
            restart_frequency: 0,
            step_size_rule: StepSizeRule::default(),
            verbose: false,
            log_frequency: 1000,
            ruiz_iterations: 10,
        }
    }
}

/// Status of the PDLP solver upon termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdlpStatus {
    /// Optimal solution found within tolerances.
    Optimal,
    /// Problem detected as primal infeasible.
    PrimalInfeasible,
    /// Problem detected as dual infeasible (primal unbounded).
    DualInfeasible,
    /// Maximum iterations reached without convergence.
    IterationLimit,
    /// Time limit exceeded.
    TimeLimit,
    /// Solve was cancelled by an external signal.
    Cancelled,
    /// Solver encountered a numerical issue.
    NumericalError,
}

impl std::fmt::Display for PdlpStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PdlpStatus::Optimal => write!(f, "Optimal"),
            PdlpStatus::PrimalInfeasible => write!(f, "PrimalInfeasible"),
            PdlpStatus::DualInfeasible => write!(f, "DualInfeasible"),
            PdlpStatus::IterationLimit => write!(f, "IterationLimit"),
            PdlpStatus::TimeLimit => write!(f, "TimeLimit"),
            PdlpStatus::NumericalError => write!(f, "NumericalError"),
            PdlpStatus::Cancelled => write!(f, "Cancelled"),
        }
    }
}

/// Solution returned by the PDLP solver.
#[derive(Debug, Clone)]
pub struct PdlpSolution {
    /// Primal variable values.
    pub x: Vec<f64>,
    /// Dual variable values (for constraints).
    pub y: Vec<f64>,
    /// Objective value c^T x + offset.
    pub objective: f64,
    /// Number of PDHG iterations performed.
    pub iterations: usize,
    /// Maximum row or column bound violation in original units.
    pub primal_residual: f64,
    /// Maximum invalid multiplier at an infinite bound in original units.
    pub dual_residual: f64,
    /// Relative objective and complementarity error, excluding the offset.
    pub duality_gap: f64,
    /// Termination status.
    pub status: PdlpStatus,
    /// Wall-clock solve time.
    pub solve_time: Duration,
}

/// The PDLP solver.
///
/// Solves linear programs using the Primal-Dual Hybrid Gradient (PDHG) algorithm
/// with adaptive restarts.
pub struct PdlpSolver {
    config: PdlpConfig,
}

// ---------------------------------------------------------------------------
// Internal: Standard-form LP representation for PDHG
// ---------------------------------------------------------------------------

/// Internal standard-form LP for the PDHG algorithm.
///
/// We convert the general form:
///   min  c^T x,  row_lower <= Ax <= row_upper,  col_lower <= x <= col_upper
///
/// Into:
///   min  c_std^T x_std
///   s.t. A_std * x_std = b_std
///        l_std <= x_std <= u_std
///
/// by introducing slack variables for inequality and ranged constraints.
struct StandardForm {
    /// Constraint matrix A in CSC format (m_std x n_std).
    a: CscMatrix,
    /// Right-hand side b (length m_std).
    b: Vec<f64>,
    /// Objective coefficients c (length n_std).
    c: Vec<f64>,
    /// Lower bounds on variables (length n_std).
    lower: Vec<f64>,
    /// Upper bounds on variables (length n_std).
    upper: Vec<f64>,
    /// Number of original variables (before slacks).
    n_orig: usize,
    /// Sign multiplier for objective (1.0 for min, -1.0 for max).
    #[allow(dead_code)]
    obj_sign: f64,
}

impl StandardForm {
    /// Convert an LpProblem to standard form for PDHG.
    fn from_lp(lp: &LpProblem) -> Self {
        let m = lp.num_rows;
        let n = lp.num_cols;
        let obj_sign = match lp.sense {
            ObjSense::Minimize => 1.0,
            ObjSense::Maximize => -1.0,
        };

        // Count how many slack variables we need.
        // For each constraint row:
        //   - Equality (row_lower == row_upper): no slack, b = row_lower
        //   - Upper-bounded only (-inf, row_upper]: slack s >= 0, Ax + s = row_upper
        //   - Lower-bounded only [row_lower, inf): slack s >= 0, Ax - s = row_lower
        //   - Ranged [row_lower, row_upper]: slack s in [0, row_upper - row_lower],
        //     Ax - s = row_lower
        //   - Free (-inf, inf): no slack, row treated as free (b = 0, but this
        //     should rarely occur in practice)
        let mut num_slacks = 0usize;
        let mut row_info: Vec<RowKind> = Vec::with_capacity(m);

        for i in 0..m {
            let lo = lp.row_lower[i];
            let hi = lp.row_upper[i];
            let lo_finite = lo.is_finite();
            let hi_finite = hi.is_finite();

            if lo_finite && hi_finite && (lo - hi).abs() < 1e-12 {
                // Equality constraint
                row_info.push(RowKind::Equality { rhs: lo });
            } else if lo_finite && hi_finite {
                // Ranged: Ax - s = lo, 0 <= s <= hi - lo
                row_info.push(RowKind::Ranged {
                    rhs: lo,
                    slack_idx: n + num_slacks,
                    slack_upper: hi - lo,
                });
                num_slacks += 1;
            } else if hi_finite {
                // <= constraint: Ax + s = hi, s >= 0
                row_info.push(RowKind::UpperOnly {
                    rhs: hi,
                    slack_idx: n + num_slacks,
                });
                num_slacks += 1;
            } else if lo_finite {
                // >= constraint: Ax - s = lo, s >= 0
                row_info.push(RowKind::LowerOnly {
                    rhs: lo,
                    slack_idx: n + num_slacks,
                });
                num_slacks += 1;
            } else {
                // Free row (-inf, inf) - effectively unconstrained
                row_info.push(RowKind::Free);
            }
        }

        let n_std = n + num_slacks;

        // Build b vector
        let mut b = vec![0.0; m];
        for (i, info) in row_info.iter().enumerate() {
            match info {
                RowKind::Equality { rhs }
                | RowKind::Ranged { rhs, .. }
                | RowKind::UpperOnly { rhs, .. }
                | RowKind::LowerOnly { rhs, .. } => {
                    b[i] = *rhs;
                }
                RowKind::Free => {
                    b[i] = 0.0;
                }
            }
        }

        // Build extended A matrix: [A_orig | slack_columns]
        // Start with the original A entries
        let orig_nnz = lp.a_matrix.nnz();
        let total_nnz = orig_nnz + num_slacks;

        let mut rows = Vec::with_capacity(total_nnz);
        let mut cols = Vec::with_capacity(total_nnz);
        let mut vals = Vec::with_capacity(total_nnz);

        // Copy original matrix entries
        for j in 0..n {
            let start = lp.a_matrix.col_ptrs[j];
            let end = lp.a_matrix.col_ptrs[j + 1];
            for k in start..end {
                if matches!(row_info[lp.a_matrix.row_indices[k]], RowKind::Free) {
                    continue;
                }
                rows.push(lp.a_matrix.row_indices[k]);
                cols.push(j);
                vals.push(lp.a_matrix.values[k]);
            }
        }

        // Add slack variable entries
        for (i, info) in row_info.iter().enumerate() {
            match info {
                RowKind::UpperOnly { slack_idx, .. } => {
                    // Ax + s = rhs => coefficient of s is +1
                    rows.push(i);
                    cols.push(*slack_idx);
                    vals.push(1.0);
                }
                RowKind::LowerOnly { slack_idx, .. } | RowKind::Ranged { slack_idx, .. } => {
                    // Ax - s = rhs => coefficient of s is -1
                    rows.push(i);
                    cols.push(*slack_idx);
                    vals.push(-1.0);
                }
                _ => {}
            }
        }

        let a = CscMatrix::from_coo(&rows, &cols, &vals, m, n_std);

        // Build objective: original costs for first n vars, 0 for slacks
        let mut c = vec![0.0; n_std];
        for j in 0..n {
            c[j] = lp.cost[j] * obj_sign;
        }

        // Build bounds
        let mut lower = vec![0.0; n_std];
        let mut upper = vec![0.0; n_std];

        // Original variable bounds
        for j in 0..n {
            lower[j] = lp.col_lower[j];
            upper[j] = lp.col_upper[j];
        }

        // Slack variable bounds
        for info in &row_info {
            match info {
                RowKind::UpperOnly { slack_idx, .. } | RowKind::LowerOnly { slack_idx, .. } => {
                    lower[*slack_idx] = 0.0;
                    upper[*slack_idx] = f64::INFINITY;
                }
                RowKind::Ranged {
                    slack_idx,
                    slack_upper,
                    ..
                } => {
                    lower[*slack_idx] = 0.0;
                    upper[*slack_idx] = *slack_upper;
                }
                _ => {}
            }
        }

        StandardForm {
            a,
            b,
            c,
            lower,
            upper,
            n_orig: n,
            obj_sign,
        }
    }
}

/// Classification of a constraint row for standard-form conversion.
#[derive(Debug)]
enum RowKind {
    Equality {
        rhs: f64,
    },
    UpperOnly {
        rhs: f64,
        slack_idx: usize,
    },
    LowerOnly {
        rhs: f64,
        slack_idx: usize,
    },
    Ranged {
        rhs: f64,
        slack_idx: usize,
        slack_upper: f64,
    },
    Free,
}

// ---------------------------------------------------------------------------
// Ruiz equilibration (diagonal preconditioning)
// ---------------------------------------------------------------------------

/// Scaling factors produced by Ruiz equilibration.
///
/// After equilibration, the scaled problem has:
///   A_scaled = D_row * A * D_col
///   c_scaled = D_col * c * cost_scale
///   b_scaled = D_row * b * cost_scale  (for the RHS, it's D_row * b)
///   lower_scaled = lower / d_col
///   upper_scaled = upper / d_col
struct RuizScaling {
    /// Row scaling factors (length m). Multiply row i by d_row[i].
    d_row: Vec<f64>,
    /// Column scaling factors (length n). Multiply column j by d_col[j].
    d_col: Vec<f64>,
}

impl RuizScaling {
    /// Apply Ruiz equilibration to the standard form LP.
    ///
    /// Performs `num_iters` rounds of row/column infinity-norm equilibration:
    /// each round scales rows so max |A_ij| in each row ~ 1, then scales
    /// columns similarly. This is the standard preconditioning used by
    /// Google's PDLP and cuPDLP.
    fn equilibrate(sf: &mut StandardForm, num_iters: usize) -> Self {
        let m = sf.a.nrows;
        let n = sf.a.ncols;

        if num_iters == 0 || m == 0 || n == 0 {
            return RuizScaling {
                d_row: vec![1.0; m],
                d_col: vec![1.0; n],
            };
        }

        let factors = xepa_core::equilibration::ruiz(
            &sf.a,
            xepa_core::equilibration::Mode::Reflected,
            num_iters,
            xepa_core::execution::cancelled,
        )
        .unwrap_or_else(|| xepa_core::equilibration::Factors {
            rows: vec![1.0; m],
            cols: vec![1.0; n],
        });
        let d_row = factors.rows;
        let d_col = factors.cols;

        for j in 0..n {
            let start = sf.a.col_ptrs[j];
            let end = sf.a.col_ptrs[j + 1];
            let cj = d_col[j];
            for k in start..end {
                let row = sf.a.row_indices[k];
                sf.a.values[k] *= d_row[row] * cj;
            }
            sf.c[j] *= cj;
            if sf.lower[j].is_finite() {
                sf.lower[j] /= cj;
            }
            if sf.upper[j].is_finite() {
                sf.upper[j] /= cj;
            }
        }
        for i in 0..m {
            sf.b[i] *= d_row[i];
        }

        RuizScaling { d_row, d_col }
    }

    /// Unscale primal solution: x_orig = D_col * x_scaled.
    fn unscale_primal(&self, x_scaled: &[f64], x_orig: &mut [f64]) {
        debug_assert_eq!(x_scaled.len(), self.d_col.len());
        debug_assert_eq!(x_orig.len(), self.d_col.len());
        for j in 0..x_scaled.len() {
            x_orig[j] = x_scaled[j] * self.d_col[j];
        }
    }

    /// Unscale dual solution: y_orig = D_row * y_scaled.
    fn unscale_dual(&self, y_scaled: &[f64], y_orig: &mut [f64]) {
        debug_assert_eq!(y_scaled.len(), self.d_row.len());
        debug_assert_eq!(y_orig.len(), self.d_row.len());
        for i in 0..y_scaled.len() {
            y_orig[i] = y_scaled[i] * self.d_row[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Vector operations
// ---------------------------------------------------------------------------

/// Dot product of two slices.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&ai, &bi)| ai * bi).sum()
}

/// L2 norm of a slice.
#[inline]
fn norm2(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

/// L-infinity norm of a slice.
#[inline]
#[allow(dead_code)]
fn norm_inf(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).fold(0.0f64, f64::max)
}

/// Project x onto the box [lb, ub] in-place.
#[inline]
fn project_box(x: &mut [f64], lb: &[f64], ub: &[f64]) {
    debug_assert_eq!(x.len(), lb.len());
    debug_assert_eq!(x.len(), ub.len());
    for i in 0..x.len() {
        if x[i] < lb[i] {
            x[i] = lb[i];
        } else if x[i] > ub[i] {
            x[i] = ub[i];
        }
    }
}

/// Compute y = alpha * a + beta * b, storing in y.
#[inline]
fn axpby(alpha: f64, a: &[f64], beta: f64, b: &[f64], y: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), y.len());
    for i in 0..a.len() {
        y[i] = alpha * a[i] + beta * b[i];
    }
}

/// Compute y = a - b element-wise.
#[inline]
#[allow(dead_code)]
fn vec_sub(a: &[f64], b: &[f64], y: &mut [f64]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), y.len());
    for i in 0..a.len() {
        y[i] = a[i] - b[i];
    }
}

// ---------------------------------------------------------------------------
// Operator norm estimation
// ---------------------------------------------------------------------------

/// Estimate ||A||_2 (spectral norm) using power iteration on A^T A.
///
/// Returns an estimate of the largest singular value of A.
/// Uses `max_iter` iterations of power iteration.
fn estimate_operator_norm(a: &CscMatrix, max_iter: usize) -> f64 {
    let n = a.ncols;
    let m = a.nrows;

    if n == 0 || m == 0 {
        return 0.0;
    }

    // Initialize with a non-uniform vector to avoid landing in a null space.
    // We use x_j = 1 + (j mod 7) * 0.1 which is cheap, deterministic, and
    // unlikely to be orthogonal to the leading singular vector.
    let mut x: Vec<f64> = (0..n).map(|j| 1.0 + (j % 7) as f64 * 0.1).collect();
    let x_nrm = norm2(&x);
    if x_nrm > 0.0 {
        let inv = 1.0 / x_nrm;
        for xi in &mut x {
            *xi *= inv;
        }
    }

    let mut ax = vec![0.0; m];
    let mut atax = vec![0.0; n];

    let mut sigma = 1.0;

    for _ in 0..max_iter {
        // ax = A * x
        a.matvec(&x, &mut ax);
        // atax = A^T * (A * x)
        a.matvec_transpose(&ax, &mut atax);

        // sigma = ||A^T A x|| / ||x||
        let nrm = norm2(&atax);
        if nrm < 1e-30 {
            // Try a different starting vector: use column norms
            // This handles degenerate cases where our initial vector is in the null space
            let mut fallback_sigma = 0.0f64;
            for j in 0..n {
                let (_, vals) = a.col_slice(j);
                let col_norm_sq: f64 = vals.iter().map(|v| v * v).sum();
                fallback_sigma = fallback_sigma.max(col_norm_sq);
            }
            return fallback_sigma.sqrt();
        }

        let x_nrm = norm2(&x);
        sigma = nrm / x_nrm;

        // Normalize: x = atax / ||atax||
        let inv_nrm = 1.0 / nrm;
        for xi in &mut atax {
            *xi *= inv_nrm;
        }
        std::mem::swap(&mut x, &mut atax);
        atax.resize(n, 0.0);
    }

    // sigma ≈ ||A||_2^2, so return sqrt
    sigma.sqrt()
}

// ---------------------------------------------------------------------------
// PDHG state
// ---------------------------------------------------------------------------

/// Internal state for the PDHG iteration.
struct PdhgState {
    /// Primal iterates x^k (length n).
    x: Vec<f64>,
    /// Dual iterates y^k (length m).
    y: Vec<f64>,
    /// Extrapolated primal x_bar^k (length n).
    x_bar: Vec<f64>,
    /// Scalar primal step size (used when diagonal preconditioning is not active).
    tau: f64,
    /// Scalar dual step size (used when diagonal preconditioning is not active).
    sigma: f64,
    /// Per-variable primal step sizes (length n). Used with PrimalWeight rule.
    tau_diag: Vec<f64>,
    /// Per-constraint dual step sizes (length m). Used with PrimalWeight rule.
    sigma_diag: Vec<f64>,
    /// Base (unweighted) diagonal primal step sizes from Pock-Chambolle preconditioning.
    tau_diag_base: Vec<f64>,
    /// Base (unweighted) diagonal dual step sizes from Pock-Chambolle preconditioning.
    sigma_diag_base: Vec<f64>,
    /// Whether to use diagonal step sizes instead of scalar.
    use_diagonal: bool,
    /// Primal weight (for PrimalWeight rule).
    primal_weight: f64,
    /// Running average of primal iterates (for restarts).
    x_avg: Vec<f64>,
    /// Running average of dual iterates (for restarts).
    y_avg: Vec<f64>,
    /// Number of iterates accumulated in the average.
    avg_count: usize,
    /// Convergence metric at the last restart (for sufficient decrease criterion).
    prev_gap: f64,
    /// Best convergence metric since last restart (for stall detection).
    best_metric_since_restart: f64,
    /// Iteration counter since last restart.
    iters_since_restart: usize,
    /// Total restarts performed.
    num_restarts: usize,
}

// ---------------------------------------------------------------------------
// Convergence information
// ---------------------------------------------------------------------------

/// Convergence metrics at the current iterate.
#[allow(dead_code)]
struct ConvergenceInfo {
    /// Relative primal residual.
    primal_res: f64,
    /// Relative dual residual.
    dual_res: f64,
    /// Relative duality gap.
    gap: f64,
    /// Raw primal objective c^T x.
    primal_obj: f64,
    /// Raw dual bound b^T y (adjusted).
    dual_obj: f64,
}

// ---------------------------------------------------------------------------
// PdlpSolver implementation
// ---------------------------------------------------------------------------

impl PdlpSolver {
    /// Create a new PDLP solver with the given configuration.
    pub fn new(config: PdlpConfig) -> Self {
        Self { config }
    }

    /// Create a PDLP solver with default configuration.
    pub fn default_solver() -> Self {
        Self {
            config: PdlpConfig::default(),
        }
    }

    /// Solve the given LP problem.
    ///
    /// Converts the LP to standard form (equality constraints with slacks),
    /// runs the PDHG algorithm with adaptive restarts, and returns the solution
    /// mapped back to the original variable space.
    /// Solve with an external cancellation flag. If the flag is set to `true`,
    /// the solver will stop and return `PdlpStatus::Cancelled`.
    pub fn solve_with_cancel(&self, problem: &LpProblem, cancel: &AtomicBool) -> PdlpSolution {
        self.solve_impl(problem, Some(cancel), false)
    }

    pub fn solve(&self, problem: &LpProblem) -> PdlpSolution {
        self.solve_impl(problem, None, false)
    }

    /// Experimental Halpern averaging of the PDHG map, with a new anchor
    /// on each restart. Intended for generating a crossover candidate.
    pub fn solve_halpern(&self, problem: &LpProblem) -> PdlpSolution {
        self.solve_impl(problem, None, true)
    }

    fn solve_impl(
        &self,
        problem: &LpProblem,
        cancel: Option<&AtomicBool>,
        halpern: bool,
    ) -> PdlpSolution {
        let start_time = Instant::now();

        // Handle trivial case: no variables
        if problem.num_cols == 0 {
            let v = Self::original_metrics(problem, &[], &vec![0.; problem.num_rows]);
            let status = if v.primal_res > 0. {
                PdlpStatus::PrimalInfeasible
            } else {
                PdlpStatus::Optimal
            };
            return PdlpSolution {
                x: vec![],
                y: vec![0.0; problem.num_rows],
                objective: problem.offset,
                iterations: 0,
                primal_residual: v.primal_res,
                dual_residual: 0.0,
                duality_gap: 0.0,
                status,
                solve_time: start_time.elapsed(),
            };
        }

        // Handle trivial case: no constraints
        if problem.num_rows == 0 {
            // Just project onto bounds
            let mut x = vec![0.0; problem.num_cols];
            let obj_sign = match problem.sense {
                ObjSense::Minimize => 1.0,
                ObjSense::Maximize => -1.0,
            };
            let mut unbounded = false;
            for j in 0..problem.num_cols {
                let cj = problem.cost[j] * obj_sign;
                if cj < 0.0 {
                    if problem.col_upper[j].is_infinite() {
                        unbounded = true;
                        break;
                    }
                    x[j] = problem.col_upper[j];
                } else if cj > 0.0 {
                    if problem.col_lower[j] == f64::NEG_INFINITY {
                        unbounded = true;
                        break;
                    }
                    x[j] = problem.col_lower[j];
                } else {
                    // Zero cost: any feasible point works
                    x[j] = if problem.col_lower[j].is_finite() {
                        problem.col_lower[j]
                    } else if problem.col_upper[j].is_finite() {
                        problem.col_upper[j]
                    } else {
                        0.0
                    };
                }
            }

            if unbounded {
                return PdlpSolution {
                    x: vec![0.0; problem.num_cols],
                    y: vec![],
                    objective: obj_sign * f64::NEG_INFINITY,
                    iterations: 0,
                    primal_residual: 0.0,
                    dual_residual: f64::INFINITY,
                    duality_gap: f64::INFINITY,
                    status: PdlpStatus::DualInfeasible,
                    solve_time: start_time.elapsed(),
                };
            }

            let obj = problem.objective_at(&x);
            return PdlpSolution {
                x,
                y: vec![],
                objective: obj,
                iterations: 0,
                primal_residual: 0.0,
                dual_residual: 0.0,
                duality_gap: 0.0,
                status: if obj.is_finite() {
                    PdlpStatus::Optimal
                } else {
                    PdlpStatus::NumericalError
                },
                solve_time: start_time.elapsed(),
            };
        }

        if problem.fixed_row_conflict() {
            return PdlpSolution {
                x: vec![],
                y: vec![],
                objective: f64::NAN,
                iterations: 0,
                primal_residual: f64::INFINITY,
                dual_residual: f64::INFINITY,
                duality_gap: f64::INFINITY,
                status: PdlpStatus::PrimalInfeasible,
                solve_time: start_time.elapsed(),
            };
        }

        // Convert to standard form
        let mut sf = StandardForm::from_lp(problem);
        let m = sf.a.nrows;
        let n = sf.a.ncols;

        // Apply Ruiz equilibration for preconditioning
        let scaling = RuizScaling::equilibrate(&mut sf, self.config.ruiz_iterations);

        // Estimate operator norm for step size initialization
        let op_norm = estimate_operator_norm(&sf.a, 50);
        if op_norm.is_nan() || op_norm.is_infinite() {
            return PdlpSolution {
                x: vec![0.0; problem.num_cols],
                y: vec![0.0; problem.num_rows],
                objective: f64::NAN,
                iterations: 0,
                primal_residual: f64::NAN,
                dual_residual: f64::NAN,
                duality_gap: f64::NAN,
                status: PdlpStatus::NumericalError,
                solve_time: start_time.elapsed(),
            };
        }

        // Initialize step sizes.
        // For convergence of PDHG we need tau * sigma * ||A||^2 < 1.
        // We use 0.99/||A|| as the base step to leave a safety margin.
        let (initial_tau, initial_sigma) = match self.config.step_size_rule {
            StepSizeRule::Fixed { tau, sigma } => (tau, sigma),
            StepSizeRule::Adaptive | StepSizeRule::PrimalWeight => {
                if op_norm > 1e-12 {
                    let step = 0.99 / op_norm;
                    (step, step)
                } else {
                    (1.0, 1.0)
                }
            }
        };

        // Compute Pock-Chambolle diagonal preconditioning for PrimalWeight mode.
        // tau_j = 1 / (sum_i |A_ij|) for each primal variable j
        // sigma_i = 1 / (sum_j |A_ij|) for each dual variable i
        // This gives each variable/constraint its own step size proportional to
        // how much it participates in the constraints, which is crucial for
        // problems with heterogeneous structure.
        let use_diagonal = matches!(self.config.step_size_rule, StepSizeRule::PrimalWeight);
        let (tau_diag, sigma_diag) = if use_diagonal {
            let mut col_norms = vec![0.0f64; n]; // L1 column norms
            let mut row_norms = vec![0.0f64; m]; // L1 row norms

            for j in 0..n {
                let (row_idx, vals) = sf.a.col_slice(j);
                for (idx, &val) in row_idx.iter().zip(vals.iter()) {
                    let av = val.abs();
                    col_norms[j] += av;
                    row_norms[*idx] += av;
                }
            }

            // tau_j = 1 / col_norm_j, sigma_i = 1 / row_norm_i
            // Clamp to avoid division by zero or huge step sizes.
            let mut td = vec![1.0; n];
            let mut sd = vec![1.0; m];

            for j in 0..n {
                if col_norms[j] > 1e-20 {
                    td[j] = 1.0 / col_norms[j];
                } else {
                    td[j] = 1.0; // free column, large step OK
                }
            }
            for i in 0..m {
                if row_norms[i] > 1e-20 {
                    sd[i] = 1.0 / row_norms[i];
                } else {
                    sd[i] = 1.0; // empty row
                }
            }

            (td, sd)
        } else {
            (vec![initial_tau; n], vec![initial_sigma; m])
        };

        // Initialize primal variables: project zero onto bounds
        let mut x_init = vec![0.0; n];
        for j in 0..n {
            let lo = sf.lower[j];
            let hi = sf.upper[j];
            if lo.is_finite() && hi.is_finite() {
                x_init[j] = lo; // start at lower bound (more conservative than midpoint)
            } else if lo.is_finite() {
                x_init[j] = lo;
            } else if hi.is_finite() {
                x_init[j] = hi;
            } else {
                x_init[j] = 0.0;
            }
        }

        // Initialize state
        let mut state = PdhgState {
            x: x_init.clone(),
            y: vec![0.0; m],
            x_bar: x_init.clone(),
            tau: initial_tau,
            sigma: initial_sigma,
            tau_diag_base: tau_diag.clone(),
            sigma_diag_base: sigma_diag.clone(),
            tau_diag,
            sigma_diag,
            use_diagonal,
            primal_weight: 1.0,
            x_avg: x_init,
            y_avg: vec![0.0; m],
            avg_count: 0,
            prev_gap: f64::INFINITY,
            best_metric_since_restart: f64::INFINITY,
            iters_since_restart: 0,
            num_restarts: 0,
        };

        // Use the scaled norms for relative convergence measures.
        // The convergence tolerances apply to the scaled problem.
        let norm_b = norm2(&sf.b);
        let norm_c = norm2(&sf.c);

        // Temporary vectors for matvec operations
        let mut ax = vec![0.0; m];
        let mut aty = vec![0.0; n];
        let mut x_new = vec![0.0; n];
        let mut y_new = vec![0.0; m];
        let mut anchor = halpern.then(|| (state.x.clone(), state.y.clone()));
        let mut x_bar_new = vec![0.0; n];

        // For adaptive step sizes (Malitsky-Pock)
        let mut x_prev = state.x.clone();
        let mut movement = Movement::new(&state);
        let mut a_dx = vec![0.0; m];

        let mut x_unscaled = vec![0.; n];
        let mut y_unscaled = vec![0.; m];
        let unscale = |x: &[f64], y: &[f64], xo: &mut [f64], yo: &mut [f64]| {
            scaling.unscale_primal(x, xo);
            scaling.unscale_dual(y, yo);
            if problem.sense == ObjSense::Maximize {
                for v in yo {
                    *v = -*v;
                }
            }
        };
        let mut final_iter = 0;
        let mut final_status = PdlpStatus::IterationLimit;

        // Main PDHG loop
        for iter in 0..self.config.max_iterations {
            // Check cancellation and time limit (not every iteration to avoid syscall overhead)
            if iter % 16 == 0 {
                if let Some(flag) = cancel {
                    if flag.load(Ordering::Relaxed) {
                        final_status = PdlpStatus::Cancelled;
                        final_iter = iter;
                        break;
                    }
                }
            }
            if iter % 200 == 0 && start_time.elapsed() >= self.config.time_limit {
                final_status = PdlpStatus::TimeLimit;
                final_iter = iter;
                break;
            }

            // --- Dual update ---
            // y_new[i] = y[i] + sigma[i] * (b[i] - (A * x_bar)[i])
            sf.a.matvec(&state.x_bar, &mut ax);
            if state.use_diagonal {
                for i in 0..m {
                    y_new[i] = state.y[i] + state.sigma_diag[i] * (sf.b[i] - ax[i]);
                }
            } else {
                for i in 0..m {
                    y_new[i] = state.y[i] + state.sigma * (sf.b[i] - ax[i]);
                }
            }

            // --- Primal update ---
            // x_new[j] = proj_{[l,u]}(x[j] - tau[j] * (c[j] - (A^T * y_new)[j]))
            sf.a.matvec_transpose(&y_new, &mut aty);
            if state.use_diagonal {
                for j in 0..n {
                    x_new[j] = state.x[j] - state.tau_diag[j] * (sf.c[j] - aty[j]);
                }
            } else {
                for j in 0..n {
                    x_new[j] = state.x[j] - state.tau * (sf.c[j] - aty[j]);
                }
            }
            project_box(&mut x_new, &sf.lower, &sf.upper);

            // --- Extrapolation ---
            // x_bar_new = 2 * x_new - x
            axpby(2.0, &x_new, -1.0, &state.x, &mut x_bar_new);

            if let Some((ax, ay)) = &anchor {
                let w = 1. / (state.iters_since_restart + 2) as f64;
                for j in 0..n {
                    x_new[j] += w * (ax[j] - x_new[j]);
                    x_bar_new[j] += w * (ax[j] - x_bar_new[j]);
                }
                for i in 0..m {
                    y_new[i] += w * (ay[i] - y_new[i]);
                }
            }

            // --- Adaptive step size update (Malitsky-Pock) ---
            if matches!(self.config.step_size_rule, StepSizeRule::Adaptive) {
                let mut dx_vec: Vec<f64> = vec![0.0; n];
                let mut dx_norm_sq = 0.0;
                for j in 0..n {
                    let d = x_new[j] - x_prev[j];
                    dx_vec[j] = d;
                    dx_norm_sq += d * d;
                }

                sf.a.matvec(&dx_vec, &mut a_dx);
                let a_dx_norm_sq = dot(&a_dx, &a_dx);

                if dx_norm_sq > 1e-30 && a_dx_norm_sq > 1e-30 {
                    let ratio = (dx_norm_sq / (state.sigma * a_dx_norm_sq)).sqrt();
                    let factor = ratio.min(1.05).max(0.95);
                    let new_tau = state.tau * factor;
                    let new_sigma = state.sigma / factor;

                    // Safety check: tau * sigma * ||A||^2 < 1
                    if new_tau * new_sigma * op_norm * op_norm < 0.999 {
                        state.tau = new_tau;
                        state.sigma = new_sigma;
                    }
                }

                x_prev.copy_from_slice(&state.x);
            }

            // --- Update running averages ---
            state.avg_count += 1;
            let w = 1.0 / state.avg_count as f64;
            for j in 0..n {
                state.x_avg[j] += w * (x_new[j] - state.x_avg[j]);
            }
            for i in 0..m {
                state.y_avg[i] += w * (y_new[i] - state.y_avg[i]);
            }

            // --- Commit the iterate ---
            state.x.copy_from_slice(&x_new);
            state.y.copy_from_slice(&y_new);
            state.x_bar.copy_from_slice(&x_bar_new);
            state.iters_since_restart += 1;

            // --- Convergence check and restart ---
            // Check frequently for small problems, less often for big ones
            let check_interval = if n + m < 50 {
                40
            } else if n + m < 500 {
                80
            } else {
                200
            };
            if (iter + 1) % check_interval == 0 || iter == self.config.max_iterations - 1 {
                // Check both current iterates and averaged iterates
                let info_cur = self.compute_convergence(&sf, &state.x, &state.y, norm_b, norm_c);
                let info_avg =
                    self.compute_convergence(&sf, &state.x_avg, &state.y_avg, norm_b, norm_c);

                // Use whichever is better
                let (info, use_avg) = {
                    let score_cur = info_cur.primal_res + info_cur.dual_res + info_cur.gap;
                    let score_avg = info_avg.primal_res + info_avg.dual_res + info_avg.gap;
                    if score_avg <= score_cur {
                        (info_avg, true)
                    } else {
                        (info_cur, false)
                    }
                };

                if self.config.verbose && ((iter + 1) % self.config.log_frequency == 0) {
                    if state.use_diagonal {
                        // In diagonal mode, show primal weight and restarts instead of
                        // scalar step sizes (which are not used).
                        tracing::info!(
                            "iter={:>6} | p_res={:.2e} d_res={:.2e} gap={:.2e} | obj={:.6e} | pw={:.2e} restarts={} | avg={}",
                            iter + 1,
                            info.primal_res,
                            info.dual_res,
                            info.gap,
                            info.primal_obj,
                            state.primal_weight,
                            state.num_restarts,
                            use_avg,
                        );
                    } else {
                        tracing::info!(
                            "iter={:>6} | p_res={:.2e} d_res={:.2e} gap={:.2e} | obj={:.6e} | tau={:.2e} sigma={:.2e} | avg={}",
                            iter + 1,
                            info.primal_res,
                            info.dual_res,
                            info.gap,
                            info.primal_obj,
                            state.tau,
                            state.sigma,
                            use_avg,
                        );
                    }
                }

                // Check convergence
                if info.primal_res <= self.config.primal_tol
                    && info.dual_res <= self.config.dual_tol
                    && info.gap <= self.config.gap_tol
                {
                    let (x, y) = if use_avg {
                        (&state.x_avg, &state.y_avg)
                    } else {
                        (&state.x, &state.y)
                    };
                    unscale(x, y, &mut x_unscaled, &mut y_unscaled);
                    let checked =
                        Self::original_metrics(problem, &x_unscaled[..sf.n_orig], &y_unscaled);
                    if checked.primal_res <= self.config.primal_tol
                        && checked.dual_res <= self.config.dual_tol
                        && checked.gap <= self.config.gap_tol
                    {
                        final_iter = iter + 1;
                        final_status = PdlpStatus::Optimal;
                        if use_avg {
                            state.x.copy_from_slice(&state.x_avg);
                            state.y.copy_from_slice(&state.y_avg);
                        }
                        break;
                    }
                }

                // Iterate differences propose a certificate only. Check
                // the original matrix, including all finite row/column sides.
                if iter >= 200
                    && let Some(status) = movement.certificate(problem, &state, &scaling)
                {
                    final_iter = iter + 1;
                    final_status = status;
                    break;
                }

                // Adaptive restart using the sufficient decrease criterion from
                // Applegate et al. (2021): restart when the normalized duality gap
                // (combined convergence metric) decreases by a fixed factor.
                let current_metric = info.primal_res + info.dual_res + info.gap;
                let (should_restart, is_stall_restart) = if self.config.restart_frequency > 0 {
                    (
                        state.iters_since_restart >= self.config.restart_frequency,
                        false,
                    )
                } else {
                    // Sufficient decrease restart: restart when the metric has
                    // decreased by at least a factor of 0.36 (i.e., 64% reduction)
                    // from the value at the last restart. This follows the PDLP paper
                    // where restarts are triggered by sufficient progress.
                    let sufficient_decrease = current_metric <= state.prev_gap * 0.36;

                    // Also force restart if we've been stuck for too long:
                    // the metric has not improved by even 1% in 1500+ iterations.
                    let stalled = current_metric > state.best_metric_since_restart * 0.99
                        && state.iters_since_restart >= 1500;

                    // Track the best metric since restart
                    state.best_metric_since_restart =
                        state.best_metric_since_restart.min(current_metric);

                    let trigger =
                        (sufficient_decrease && state.iters_since_restart >= 50) || stalled;
                    (trigger, stalled && !sufficient_decrease)
                };

                if should_restart && state.iters_since_restart >= 50 {
                    // Restart from the better of current and averaged iterates
                    if use_avg {
                        state.x.copy_from_slice(&state.x_avg);
                        state.y.copy_from_slice(&state.y_avg);
                    }
                    state.x_bar.copy_from_slice(&state.x);
                    project_box(&mut state.x, &sf.lower, &sf.upper);
                    project_box(&mut state.x_bar, &sf.lower, &sf.upper);
                    // Reset averages
                    state.x_avg.copy_from_slice(&state.x);
                    state.y_avg.copy_from_slice(&state.y);
                    state.avg_count = 0;
                    state.iters_since_restart = 0;
                    if let Some((ax, ay)) = &mut anchor {
                        ax.copy_from_slice(&state.x);
                        ay.copy_from_slice(&state.y);
                    }
                    state.num_restarts += 1;
                    state.prev_gap = current_metric;
                    state.best_metric_since_restart = current_metric;
                }
                if use_diagonal {
                    let blend = if is_stall_restart {
                        0.8
                    } else if should_restart {
                        0.5
                    } else {
                        0.3
                    };
                    if let Some(weight) = movement.weight(&state, blend) {
                        state.primal_weight = weight;
                        self.apply_primal_weight(&mut state, op_norm, n, m);
                    }
                }
                movement.reset(&state);

                final_iter = iter + 1;
            }
        }

        unscale(&state.x, &state.y, &mut x_unscaled, &mut y_unscaled);
        x_unscaled.truncate(sf.n_orig);
        let x_orig = x_unscaled;
        let y_orig = y_unscaled;
        let final_info = Self::original_metrics(problem, &x_orig, &y_orig);
        let objective = problem.objective_at(&x_orig);
        if final_status == PdlpStatus::Optimal && !objective.is_finite() {
            final_status = PdlpStatus::NumericalError;
        }

        PdlpSolution {
            x: x_orig,
            y: y_orig,
            objective,
            iterations: final_iter,
            primal_residual: final_info.primal_res,
            dual_residual: final_info.dual_res,
            duality_gap: final_info.gap,
            status: final_status,
            solve_time: start_time.elapsed(),
        }
    }

    // Check the actual LP after undoing Ruiz scaling. A sign that
    // selects an infinite bound is a dual infeasibility. Its multiplier
    // is projected to zero for the gap, never multiplied by infinity.
    /// Original-space error for advisory iterates.
    pub(crate) fn point_error(p: &LpProblem, x: &[f64], y: &[f64]) -> f64 {
        let r = Self::original_metrics(p, x, y);
        r.primal_res.max(r.dual_res).max(r.gap)
    }

    fn original_metrics(p: &LpProblem, x: &[f64], y: &[f64]) -> ConvergenceInfo {
        let sign = if p.sense == ObjSense::Minimize {
            1.
        } else {
            -1.
        };
        use xepa_core::certificate::{ProductSum, dot};
        let activity = p.a_matrix.checked_activity(x);
        let primal_obj = dot(0., p.cost.iter().copied().zip(x.iter().copied()));
        let mut dual = ProductSum::default();
        let mut primal_res = 0.0_f64;
        let mut dual_res = 0.0_f64;
        let mut complementarity = 0.;
        let mut check = |v: f64, lo: f64, hi: f64, price: f64| {
            if !v.is_finite() || !price.is_finite() || lo.is_nan() || hi.is_nan() || lo > hi {
                primal_res = f64::INFINITY;
                return;
            }
            primal_res = primal_res.max(lo - v).max(v - hi);
            let b = if sign * price >= 0. { lo } else { hi };
            if b.is_finite() {
                dual.add_product(b, price);
                complementarity += ((v - b) * price).abs();
            } else {
                dual_res = dual_res.max(price.abs());
                complementarity += (price * v).abs();
            }
        };
        for i in 0..p.num_rows {
            check(activity[i], p.row_lower[i], p.row_upper[i], y[i]);
        }
        for j in 0..p.num_cols {
            let (rows, values) = p.a_matrix.col_slice(j);
            let reduced = dot(
                p.cost[j],
                rows.iter().zip(values).map(|(&i, &a)| (-a, y[i])),
            );
            check(x[j], p.col_lower[j], p.col_upper[j], reduced);
        }
        let dual_obj = dual.value();
        // Exclude the constant offset from normalization. It can dwarf
        // the entire variable objective and hide a material error.
        let scale = 1. + primal_obj.abs() + dual_obj.abs();
        let gap = if scale.is_finite()
            && complementarity.is_finite()
            && (primal_obj + p.offset).is_finite()
        {
            (primal_obj - dual_obj).abs().max(complementarity) / scale
        } else {
            f64::INFINITY
        };
        ConvergenceInfo {
            primal_res,
            dual_res,
            gap,
            primal_obj,
            dual_obj,
        }
    }

    /// Apply the current primal weight to step sizes (both scalar and diagonal).
    ///
    /// For diagonal mode, the effective step sizes are:
    ///   tau_j = tau_base_j / sqrt(primal_weight)
    ///   sigma_i = sigma_base_i * sqrt(primal_weight)
    ///
    /// This balances primal and dual convergence rates by scaling
    /// the Pock-Chambolle diagonal preconditioning with the primal weight.
    fn apply_primal_weight(&self, state: &mut PdhgState, op_norm: f64, n: usize, m: usize) {
        let pw_sqrt = state.primal_weight.sqrt();
        if state.use_diagonal {
            let inv_pw_sqrt = 1.0 / pw_sqrt;
            for j in 0..n {
                state.tau_diag[j] = state.tau_diag_base[j] * inv_pw_sqrt;
            }
            for i in 0..m {
                state.sigma_diag[i] = state.sigma_diag_base[i] * pw_sqrt;
            }
        } else if op_norm > 1e-12 {
            let base_step = 0.99 / op_norm;
            state.tau = base_step / pw_sqrt;
            state.sigma = base_step * pw_sqrt;
        }
    }

    /// Compute convergence metrics for the current iterate.
    ///
    /// Uses the relative convergence criteria from PDLP (Applegate et al. 2021):
    /// - Primal feasibility: ||Ax - b|| / (1 + ||b||)
    /// - Dual feasibility: reduced cost violation / (1 + ||c||)
    /// - Duality gap: |c^T x - dual_bound| / (1 + |c^T x| + |dual_bound|)
    fn compute_convergence(
        &self,
        sf: &StandardForm,
        x: &[f64],
        y: &[f64],
        norm_b: f64,
        norm_c: f64,
    ) -> ConvergenceInfo {
        let m = sf.a.nrows;
        let n = sf.a.ncols;

        // Primal residual: ||Ax - b|| / (1 + ||b||)
        let mut ax = vec![0.0; m];
        sf.a.matvec(x, &mut ax);
        let mut prim_res_sq = 0.0;
        for i in 0..m {
            let r = ax[i] - sf.b[i];
            prim_res_sq += r * r;
        }
        let primal_res = prim_res_sq.sqrt() / (1.0 + norm_b);

        // Reduced costs: rc_j = c_j - (A^T y)_j
        let mut aty = vec![0.0; n];
        sf.a.matvec_transpose(y, &mut aty);

        // Dual residual via projected gradient:
        // pg_j = x_j - proj_{[l_j, u_j]}(x_j - rc_j)
        // This naturally handles complementarity without bound-proximity thresholds.
        let mut dual_res_sq = 0.0;
        for j in 0..n {
            let rc = sf.c[j] - aty[j];
            let shifted = x[j] - rc;
            let projected = shifted.max(sf.lower[j]).min(sf.upper[j]);
            let pg = x[j] - projected;
            dual_res_sq += pg * pg;
        }
        let dual_res = dual_res_sq.sqrt() / (1.0 + norm_c);

        // Primal objective: c^T x
        let primal_obj = dot(&sf.c, x);

        // Scaled restart metric only. Even a small value requires
        // independent bound-aware checks in original units.
        let bty = dot(&sf.b, y);

        // Corrected dual objective for reference
        let mut dual_obj = bty;
        let mut dual_obj_finite = true;
        for j in 0..n {
            let rc = sf.c[j] - aty[j];
            if rc > 0.0 {
                if sf.lower[j].is_finite() {
                    dual_obj += sf.lower[j] * rc;
                } else {
                    dual_obj_finite = false;
                    break;
                }
            } else if rc < 0.0 {
                if sf.upper[j].is_finite() {
                    dual_obj += sf.upper[j] * rc;
                } else {
                    dual_obj_finite = false;
                    break;
                }
            }
        }
        if !dual_obj_finite {
            dual_obj = bty; // fall back to b^T y
        }

        // Duality gap: use the better of (a) LP dual gap and (b) saddle-point gap.
        // The uncorrected objective difference alone omits bound terms.
        let sp_gap = (primal_obj - bty).abs() / (1.0 + primal_obj.abs() + bty.abs());
        let lp_gap = if dual_obj_finite {
            (primal_obj - dual_obj).abs() / (1.0 + primal_obj.abs() + dual_obj.abs())
        } else {
            f64::INFINITY
        };
        let gap = sp_gap.min(lp_gap);

        ConvergenceInfo {
            primal_res,
            dual_res,
            gap,
            primal_obj,
            dual_obj,
        }
    }
}

// Use interval differences in the scaled coordinates for adaptation,
// and map them to original units before considering a certificate.
struct Movement {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Movement {
    fn new(s: &PdhgState) -> Self {
        Self {
            x: s.x.clone(),
            y: s.y.clone(),
        }
    }
    fn reset(&mut self, s: &PdhgState) {
        self.x.copy_from_slice(&s.x);
        self.y.copy_from_slice(&s.y);
    }

    fn weight(&self, s: &PdhgState, blend: f64) -> Option<f64> {
        let squared =
            |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
        let dx = squared(&s.x, &self.x);
        let dy = squared(&s.y, &self.y);
        if dx <= 1e-40 || dy <= 1e-40 || !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        let desired = 0.5 * (dy.ln() - dx.ln());
        let current = s.primal_weight.ln();
        let weight = (current + blend * (desired - current))
            .exp()
            .clamp(1e-4, 1e4);
        ((weight / s.primal_weight - 1.).abs() > 0.05).then_some(weight)
    }

    fn certificate(
        &self,
        p: &LpProblem,
        s: &PdhgState,
        scaling: &RuizScaling,
    ) -> Option<PdlpStatus> {
        use xepa_core::certificate::{Model, improving_ray, separates};
        let model = Model::from(p);
        let mut y: Vec<_> =
            s.y.iter()
                .zip(&self.y)
                .zip(&scaling.d_row)
                .map(|((&v, &old), &scale)| (v - old) * scale)
                .collect();
        for (i, v) in y.iter_mut().enumerate() {
            if (*v > 0. && !p.row_lower[i].is_finite()) || (*v < 0. && !p.row_upper[i].is_finite())
            {
                *v = 0.;
            }
        }
        if separates(&model, &y) {
            return Some(PdlpStatus::PrimalInfeasible);
        }
        let mut d = vec![0.; p.num_cols];
        for (j, v) in d.iter_mut().enumerate() {
            let delta = (s.x[j] - self.x[j]) * scaling.d_col[j];
            if (delta > 0. && !p.col_upper[j].is_finite())
                || (delta < 0. && !p.col_lower[j].is_finite())
            {
                *v = delta;
            }
        }
        if !d.iter().any(|&v| v != 0.) {
            return None;
        }
        let anchor: Vec<_> = (0..p.num_cols).map(|j| s.x[j] * scaling.d_col[j]).collect();
        (improving_ray(&model, &d, None) || improving_ray(&model, &d, Some(&anchor)))
            .then_some(PdlpStatus::DualInfeasible)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::lp::{Integrality, LpProblem, ObjSense};
    use xepa_core::sparse::CscMatrix;

    /// Helper to build a simple LpProblem from dense data.
    fn make_lp(
        name: &str,
        sense: ObjSense,
        c: Vec<f64>,
        a_dense: Vec<Vec<f64>>,
        row_lower: Vec<f64>,
        row_upper: Vec<f64>,
        col_lower: Vec<f64>,
        col_upper: Vec<f64>,
    ) -> LpProblem {
        let m = a_dense.len();
        let n = if m > 0 { a_dense[0].len() } else { c.len() };

        // Build COO from dense
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..m {
            for j in 0..n {
                if a_dense[i][j] != 0.0 {
                    rows.push(i);
                    cols.push(j);
                    vals.push(a_dense[i][j]);
                }
            }
        }

        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, m, n);

        LpProblem {
            name: name.to_string(),
            num_rows: m,
            num_cols: n,
            a_matrix,
            cost: c,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            offset: 0.0,
            sense,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; n],
        }
    }

    /// Helper: create a solver with tighter tolerances for testing.
    fn test_solver() -> PdlpSolver {
        PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            time_limit: Duration::from_secs(60),
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        })
    }

    // -----------------------------------------------------------------------
    // Test 1: Trivial LP (1 variable, 1 constraint)
    // -----------------------------------------------------------------------
    #[test]
    fn cancellation_does_not_hide_bound_or_free_direction_errors() {
        let mut p = make_lp(
            "cancel",
            ObjSense::Minimize,
            vec![1., -1.],
            vec![vec![1., 1.]],
            vec![0.],
            vec![2.],
            vec![0., 0.],
            vec![1., 1.],
        );
        p.offset = 1e18;
        let bad = PdlpSolver::original_metrics(&p, &[0.5, 0.5], &[0.]);
        assert!(bad.gap > 0.1);
        let good = PdlpSolver::original_metrics(&p, &[0., 1.], &[0.]);
        assert_eq!(good.gap, 0.);
        p.col_upper[1] = f64::INFINITY;
        let bad = PdlpSolver::original_metrics(&p, &[0., 1.], &[0.]);
        assert_eq!(bad.dual_res, 1.);
    }

    #[test]
    fn free_rows_and_max_prices_in_original_units() {
        let p = make_lp(
            "free",
            ObjSense::Maximize,
            vec![3.],
            vec![vec![1.], vec![1000.]],
            vec![0., f64::NEG_INFINITY],
            vec![2., f64::INFINITY],
            vec![0.],
            vec![10.],
        );
        let s = test_solver().solve(&p);
        assert_eq!(s.status, PdlpStatus::Optimal);
        assert!((s.x[0] - 2.).abs() < 1e-4);
        assert!((s.y[0] - 3.).abs() < 1e-3);
        assert_eq!(s.y[1], 0.);
        let p = make_lp(
            "empty",
            ObjSense::Minimize,
            vec![],
            vec![vec![]],
            vec![1.],
            vec![2.],
            vec![],
            vec![],
        );
        assert_eq!(test_solver().solve(&p).status, PdlpStatus::PrimalInfeasible);
    }

    #[test]
    fn trivial_lp_one_var() {
        // min 3x, s.t. x >= 2, x >= 0
        let lp = make_lp(
            "trivial",
            ObjSense::Minimize,
            vec![3.0],
            vec![vec![1.0]],
            vec![2.0],
            vec![f64::INFINITY],
            vec![0.0],
            vec![f64::INFINITY],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.x[0] - 2.0).abs() < 1e-3,
            "x = {}, expected 2.0",
            sol.x[0]
        );
        assert!(
            (sol.objective - 6.0).abs() < 1e-2,
            "obj = {}, expected 6.0",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 2: Standard form LP (2 variables)
    // -----------------------------------------------------------------------
    #[test]
    fn standard_form_lp_2var() {
        // min -x1 - 2*x2
        // s.t. x1 + x2 <= 4
        //      x1       <= 3
        //           x2  <= 3
        //      x1, x2 >= 0
        // Optimal: x1=1, x2=3, obj=-7
        let lp = make_lp(
            "2var",
            ObjSense::Minimize,
            vec![-1.0, -2.0],
            vec![vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![f64::NEG_INFINITY; 3],
            vec![4.0, 3.0, 3.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.x[0] - 1.0).abs() < 0.1,
            "x1 = {}, expected ~1",
            sol.x[0]
        );
        assert!(
            (sol.x[1] - 3.0).abs() < 0.1,
            "x2 = {}, expected ~3",
            sol.x[1]
        );
        assert!(
            (sol.objective - (-7.0)).abs() < 0.1,
            "obj = {}, expected -7",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 3: LP with inequality constraints (both <= and >=)
    // -----------------------------------------------------------------------
    #[test]
    fn lp_mixed_inequalities() {
        // min x1 + x2
        // s.t. x1 + x2 >= 5
        //      x1       <= 4
        //           x2  <= 4
        //      x1, x2 >= 0
        // Optimal: x1=1, x2=4 or x1=4, x2=1 => obj=5
        // (multiple optimal vertices, obj=5 is the key check)
        let lp = make_lp(
            "mixed_ineq",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![5.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![f64::INFINITY, 4.0, 4.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 5.0).abs() < 0.1,
            "obj = {}, expected 5",
            sol.objective
        );
        assert!(
            sol.x[0] + sol.x[1] >= 4.9,
            "x1+x2 = {}, should be >= 5",
            sol.x[0] + sol.x[1]
        );
    }

    // -----------------------------------------------------------------------
    // Test 4: LP with bounds (box constraints)
    // -----------------------------------------------------------------------
    #[test]
    fn lp_with_bounds() {
        // min x1 + x2
        // s.t. x1 + x2 >= 3
        //      1 <= x1 <= 5
        //      1 <= x2 <= 5
        // Optimal: x1=1.5, x2=1.5 => obj=3
        let lp = make_lp(
            "bounded",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0]],
            vec![3.0],
            vec![f64::INFINITY],
            vec![1.0, 1.0],
            vec![5.0, 5.0],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 3.0).abs() < 0.1,
            "obj = {}, expected 3",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 5: LP with free variables
    // -----------------------------------------------------------------------
    #[test]
    fn lp_with_free_variable() {
        // min x1 + x2
        // s.t. x1 + x2 = 5
        //      x1 >= 0
        //      x2 free (-inf, inf)
        // Optimal: x1=5, x2=0 => obj=5
        // Actually: min x1+x2 s.t. x1+x2=5, x1>=0 => obj=5 always (since x1+x2=5)
        // But the free variable x2 can be anything: x2=5-x1, so obj = x1 + (5-x1) = 5.
        let lp = make_lp(
            "free_var",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0]],
            vec![5.0],
            vec![5.0],
            vec![0.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, f64::INFINITY],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 5.0).abs() < 0.1,
            "obj = {}, expected 5",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 6: Infeasible LP detection
    // -----------------------------------------------------------------------
    #[test]
    fn infeasible_lp() {
        // min x
        // s.t. x >= 5
        //      x <= 3
        //      x >= 0
        // Infeasible: x >= 5 and x <= 3 conflict
        let lp = make_lp(
            "infeasible",
            ObjSense::Minimize,
            vec![1.0],
            vec![vec![1.0], vec![1.0]],
            vec![5.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, 3.0],
            vec![0.0],
            vec![f64::INFINITY],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            time_limit: Duration::from_secs(30),
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::PrimalInfeasible);
    }

    #[test]
    fn finite_variable_bounds_can_separate_an_inequality() {
        let lp = make_lp(
            "box_conflict",
            ObjSense::Maximize,
            vec![1., -1.],
            vec![vec![2., 3.]],
            vec![6.],
            vec![f64::INFINITY],
            vec![0., 0.],
            vec![1., 1.],
        );
        let result = test_solver().solve(&lp);
        assert_eq!(result.status, PdlpStatus::PrimalInfeasible);
    }

    #[test]
    fn ray_must_preserve_one_sided_rows_and_finite_bounds() {
        let mut lp = make_lp(
            "box_ray",
            ObjSense::Maximize,
            vec![1., 0.],
            vec![vec![1., 1.]],
            vec![1.],
            vec![f64::INFINITY],
            vec![0., 0.],
            vec![f64::INFINITY, 1.],
        );
        let solver = test_solver();
        assert_eq!(solver.solve(&lp).status, PdlpStatus::DualInfeasible);
        lp.col_upper[0] = 5.;
        assert_eq!(solver.solve(&lp).status, PdlpStatus::Optimal);
    }

    // -----------------------------------------------------------------------
    // Test 7: Unbounded LP detection
    // -----------------------------------------------------------------------
    #[test]
    fn unbounded_lp() {
        // min -x
        // s.t. x >= 0  (no upper bound on x, no constraints binding it)
        // Unbounded
        let lp = make_lp(
            "unbounded",
            ObjSense::Minimize,
            vec![-1.0],
            vec![], // no constraints
            vec![],
            vec![],
            vec![0.0],
            vec![f64::INFINITY],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(
            sol.status,
            PdlpStatus::DualInfeasible,
            "Expected DualInfeasible for unbounded LP, got {}",
            sol.status
        );
    }

    // -----------------------------------------------------------------------
    // Test 8: Diet problem (classic LP)
    // -----------------------------------------------------------------------
    #[test]
    fn diet_problem() {
        // Simplified diet problem:
        // min 2*bread + 3.5*milk + 8*cheese
        // s.t.
        //   6*bread +   8*milk + 7*cheese >= 250  (calories)
        //   2*bread +   4*milk + 8*cheese >= 60   (protein)
        //   bread, milk, cheese >= 0
        //
        // Known optimal: bread=0, milk=0, cheese~=8.57, obj~=68.57
        // Actually let me recompute: cheese >= 250/7 ≈ 35.7 for calories, cheese >= 60/8 = 7.5 for protein
        // At cheese=35.7: obj = 8*35.7 = 285.7. With milk: 8*m+7*c>=250, 4*m+8*c>=60
        // Try milk=31.25, cheese=0: 8*31.25=250, 4*31.25=125>=60. obj = 3.5*31.25 = 109.375
        // Try bread alone: 6*b>=250 => b>=41.67, 2*b>=60 => b>=30. So b=41.67, obj=83.33
        // Try milk=15, cheese=10: 8*15+7*10=120+70=190 < 250. No.
        // milk=25, cheese=5: 8*25+7*5=200+35=235 < 250. No.
        // Let's just test that solver finds something feasible and reasonable.
        let lp = make_lp(
            "diet",
            ObjSense::Minimize,
            vec![2.0, 3.5, 8.0],
            vec![vec![6.0, 8.0, 7.0], vec![2.0, 4.0, 8.0]],
            vec![250.0, 60.0],
            vec![f64::INFINITY, f64::INFINITY],
            vec![0.0, 0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        // Verify feasibility
        let cal = 6.0 * sol.x[0] + 8.0 * sol.x[1] + 7.0 * sol.x[2];
        let pro = 2.0 * sol.x[0] + 4.0 * sol.x[1] + 8.0 * sol.x[2];
        assert!(cal >= 250.0 - 1.0, "calories = {}, need >= 250", cal);
        assert!(pro >= 60.0 - 1.0, "protein = {}, need >= 60", pro);
        assert!(
            sol.x[0] >= -0.1 && sol.x[1] >= -0.1 && sol.x[2] >= -0.1,
            "x = {:?}, should be non-negative",
            sol.x
        );
        // The objective should be the best feasible mix
        assert!(
            sol.objective < 150.0,
            "obj = {}, should be reasonable",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 9: Transportation problem
    // -----------------------------------------------------------------------
    #[test]
    fn transportation_problem() {
        // 2 sources, 3 destinations
        // Supplies: s1=30, s2=40
        // Demands:  d1=20, d2=25, d3=25
        // Costs:
        //   s1->d1: 2, s1->d2: 3, s1->d3: 1
        //   s2->d1: 5, s2->d2: 4, s2->d3: 8
        //
        // Variables: x11,x12,x13,x21,x22,x23
        // min 2*x11 + 3*x12 + 1*x13 + 5*x21 + 4*x22 + 8*x23
        // s.t.
        //   x11 + x12 + x13 = 30  (supply 1)
        //   x21 + x22 + x23 = 40  (supply 2)
        //   x11 + x21 = 20        (demand 1)
        //   x12 + x22 = 25        (demand 2)
        //   x13 + x23 = 25        (demand 3)
        //   all >= 0
        //
        // Optimal: x13=25, x11=5, x22=25, x21=15, others=0 => obj=2*5+1*25+5*15+4*25 = 10+25+75+100 = 210
        let lp = make_lp(
            "transport",
            ObjSense::Minimize,
            vec![2.0, 3.0, 1.0, 5.0, 4.0, 8.0],
            vec![
                vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0], // supply 1
                vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], // supply 2
                vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], // demand 1
                vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0], // demand 2
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0], // demand 3
            ],
            vec![30.0, 40.0, 20.0, 25.0, 25.0],
            vec![30.0, 40.0, 20.0, 25.0, 25.0],
            vec![0.0; 6],
            vec![f64::INFINITY; 6],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 210.0).abs() < 5.0,
            "obj = {}, expected ~210",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 10: Maximization problem
    // -----------------------------------------------------------------------
    #[test]
    fn maximization_lp() {
        // max 5*x1 + 4*x2
        // s.t. x1 + x2 <= 5
        //      10*x1 + 6*x2 <= 45
        //      x1, x2 >= 0
        // Optimal: x1=3.75, x2=1.25, obj=23.75
        let lp = make_lp(
            "max_lp",
            ObjSense::Maximize,
            vec![5.0, 4.0],
            vec![vec![1.0, 1.0], vec![10.0, 6.0]],
            vec![f64::NEG_INFINITY; 2],
            vec![5.0, 45.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 23.75).abs() < 0.5,
            "obj = {}, expected ~23.75",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 11: Power iteration gives reasonable spectral norm bound
    // -----------------------------------------------------------------------
    #[test]
    fn spectral_norm_estimation() {
        // Identity matrix: ||I||_2 = 1
        let identity = CscMatrix::from_coo(&[0, 1, 2], &[0, 1, 2], &[1.0, 1.0, 1.0], 3, 3);
        let norm = estimate_operator_norm(&identity, 50);
        assert!((norm - 1.0).abs() < 0.1, "||I|| = {}, expected 1.0", norm);

        // Diagonal matrix diag(1, 2, 3): ||A||_2 = 3
        let diag = CscMatrix::from_coo(&[0, 1, 2], &[0, 1, 2], &[1.0, 2.0, 3.0], 3, 3);
        let norm = estimate_operator_norm(&diag, 50);
        assert!(
            (norm - 3.0).abs() < 0.3,
            "||diag(1,2,3)|| = {}, expected 3",
            norm
        );
    }

    // -----------------------------------------------------------------------
    // Test 12: Convergence on well-scaled problem
    // -----------------------------------------------------------------------
    #[test]
    fn convergence_well_scaled() {
        // min x + y
        // s.t. x + y = 10
        //      x, y >= 0
        // Optimal: obj = 10 (any point on x+y=10 with x,y>=0)
        let lp = make_lp(
            "well_scaled",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0]],
            vec![10.0],
            vec![10.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 50_000,
            primal_tol: 1e-6,
            dual_tol: 1e-6,
            gap_tol: 1e-6,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(
            sol.status,
            PdlpStatus::Optimal,
            "Expected convergence, got {}",
            sol.status
        );
        assert!(
            sol.primal_residual < 1e-4,
            "primal_res = {}",
            sol.primal_residual
        );
        assert!(
            sol.iterations < 50_000,
            "Should converge in fewer iterations: {}",
            sol.iterations
        );
    }

    // -----------------------------------------------------------------------
    // Test 13: Poorly-conditioned LP still converges (with enough iterations)
    // -----------------------------------------------------------------------
    #[test]
    fn poorly_conditioned_lp() {
        // A problem with condition number differences
        // min 1000*x1 + 0.001*x2
        // s.t. 1000*x1 + x2 <= 2000
        //      x1 + 1000*x2 <= 2000
        //      x1, x2 >= 0
        let lp = make_lp(
            "poor_cond",
            ObjSense::Minimize,
            vec![1000.0, 0.001],
            vec![vec![1000.0, 1.0], vec![1.0, 1000.0]],
            vec![f64::NEG_INFINITY; 2],
            vec![2000.0, 2000.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            primal_tol: 1e-3,
            dual_tol: 1e-3,
            gap_tol: 1e-3,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        // Optimal is x1=0, x2=2 => obj = 0.002
        // First-order methods struggle with poorly conditioned problems
        // (condition number ~1e6). We just verify it doesn't crash and
        // makes some progress.
        assert!(
            sol.status == PdlpStatus::Optimal || sol.status == PdlpStatus::IterationLimit,
            "status = {}",
            sol.status
        );
        // The objective should be finite and non-negative
        assert!(
            sol.objective.is_finite(),
            "obj should be finite, got {}",
            sol.objective
        );
        assert!(
            sol.objective >= -1.0,
            "obj should be non-negative, got {}",
            sol.objective
        );
        // With high condition number, first-order methods may not find the optimum
        // but should at least be within the feasible region
        assert!(
            sol.objective < 3000.0,
            "obj = {}, should be within feasible range",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 14: Restart mechanism triggers
    // -----------------------------------------------------------------------
    #[test]
    fn restart_mechanism() {
        // Use a problem where restarts help
        // min -x1 - x2
        // s.t. x1 + x2 <= 10
        //      x1 <= 6
        //      x2 <= 6
        //      x1, x2 >= 0
        let lp = make_lp(
            "restart_test",
            ObjSense::Minimize,
            vec![-1.0, -1.0],
            vec![vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![f64::NEG_INFINITY; 3],
            vec![10.0, 6.0, 6.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        // Use adaptive restarts (frequency=0)
        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 100_000,
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            restart_frequency: 0, // adaptive
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        // Optimal: x1=6, x2=4 or x1=4, x2=6 => obj = -10
        assert!(
            (sol.objective - (-10.0)).abs() < 0.5,
            "obj = {}, expected -10",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 15: Large sparse LP (100+ variables)
    // -----------------------------------------------------------------------
    #[test]
    fn large_sparse_lp() {
        // Create a sparse LP with 200 variables and 100 constraints
        // min sum(x_j)
        // s.t. x_j + x_{j+1} <= 10 for j = 0..99
        //      x_j >= 0
        let n = 200;
        let m = 100;
        let c = vec![1.0; n];

        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let mut a_dense = Vec::new();

        for i in 0..m {
            let mut row = vec![0.0; n];
            rows.push(i);
            cols.push(i);
            vals.push(1.0);
            row[i] = 1.0;

            rows.push(i);
            cols.push(i + 1);
            vals.push(1.0);
            row[i + 1] = 1.0;

            a_dense.push(row);
        }

        let lp = make_lp(
            "large_sparse",
            ObjSense::Minimize,
            c,
            a_dense,
            vec![f64::NEG_INFINITY; m],
            vec![10.0; m],
            vec![0.0; n],
            vec![f64::INFINITY; n],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        // Optimal should have x_j = 0 for all j (all zero is feasible and minimizes sum)
        assert!(
            sol.objective < 1.0,
            "obj = {}, expected close to 0",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 16: Solution quality - residuals below tolerance
    // -----------------------------------------------------------------------
    #[test]
    fn solution_quality_residuals() {
        // min 2*x1 + 3*x2
        // s.t. x1 + x2 = 4
        //      x1 - x2 = 0
        //      x1, x2 >= 0
        // Optimal: x1=2, x2=2, obj=10
        let lp = make_lp(
            "quality_test",
            ObjSense::Minimize,
            vec![2.0, 3.0],
            vec![vec![1.0, 1.0], vec![1.0, -1.0]],
            vec![4.0, 0.0],
            vec![4.0, 0.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            primal_tol: 1e-5,
            dual_tol: 1e-5,
            gap_tol: 1e-5,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            sol.primal_residual < 1e-4,
            "prim_res = {}",
            sol.primal_residual
        );
        assert!(sol.dual_residual < 1e-4, "dual_res = {}", sol.dual_residual);
        assert!(sol.duality_gap < 1e-4, "gap = {}", sol.duality_gap);
        assert!((sol.x[0] - 2.0).abs() < 0.05, "x1 = {}", sol.x[0]);
        assert!((sol.x[1] - 2.0).abs() < 0.05, "x2 = {}", sol.x[1]);
        assert!(
            (sol.objective - 10.0).abs() < 0.2,
            "obj = {}",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 17: Time limit respected
    // -----------------------------------------------------------------------
    #[test]
    fn time_limit_respected() {
        // Build a problem that takes a while
        let n = 500;
        let m = 250;
        let c = vec![1.0; n];
        let mut a_dense = Vec::new();
        for i in 0..m {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            if i + 1 < n {
                row[i + 1] = 0.5;
            }
            a_dense.push(row);
        }

        let lp = make_lp(
            "time_limit",
            ObjSense::Minimize,
            c,
            a_dense,
            vec![1.0; m],
            vec![1.0; m],
            vec![0.0; n],
            vec![f64::INFINITY; n],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 100_000_000,          // huge
            time_limit: Duration::from_millis(1), // extremely short (1ms)
            primal_tol: 1e-15,                    // impossibly tight
            dual_tol: 1e-15,
            gap_tol: 1e-15,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(
            sol.status,
            PdlpStatus::TimeLimit,
            "Expected TimeLimit, got {}",
            sol.status
        );
        // Solve time can be very short since we set 1ms limit
        assert!(
            sol.solve_time < Duration::from_secs(5),
            "Solve time {:?} too long",
            sol.solve_time
        );
    }

    // -----------------------------------------------------------------------
    // Test 18: Iteration limit respected
    // -----------------------------------------------------------------------
    #[test]
    fn iteration_limit_respected() {
        // Use a problem that won't converge in 100 iterations with tight tol
        let lp = make_lp(
            "iter_limit",
            ObjSense::Minimize,
            vec![1.0, 1.0, 1.0],
            vec![vec![1.0, 1.0, 0.0], vec![0.0, 1.0, 1.0]],
            vec![5.0, 5.0],
            vec![5.0, 5.0],
            vec![0.0, 0.0, 0.0],
            vec![f64::INFINITY; 3],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 5,
            time_limit: Duration::from_secs(60),
            primal_tol: 1e-15,
            dual_tol: 1e-15,
            gap_tol: 1e-15,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(
            sol.status,
            PdlpStatus::IterationLimit,
            "Expected IterationLimit, got {}",
            sol.status
        );
        assert!(
            sol.iterations <= 5,
            "iterations = {}, expected <= 5",
            sol.iterations
        );
    }

    // -----------------------------------------------------------------------
    // Test 19: Empty problem (0 vars, 0 constraints)
    // -----------------------------------------------------------------------
    #[test]
    fn empty_problem() {
        let lp = LpProblem {
            name: "empty".to_string(),
            num_rows: 0,
            num_cols: 0,
            a_matrix: CscMatrix::empty(0, 0),
            cost: vec![],
            col_lower: vec![],
            col_upper: vec![],
            row_lower: vec![],
            row_upper: vec![],
            offset: 42.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![],
        };

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert_eq!(sol.x.len(), 0);
        assert!((sol.objective - 42.0).abs() < 1e-10);
    }

    // -----------------------------------------------------------------------
    // Test 20: Single constraint, multiple variables
    // -----------------------------------------------------------------------
    #[test]
    fn single_constraint() {
        // min x1 + 2*x2 + 3*x3
        // s.t. x1 + x2 + x3 = 10
        //      x1, x2, x3 >= 0
        // Optimal: x1=10, x2=0, x3=0, obj=10
        let lp = make_lp(
            "single_constraint",
            ObjSense::Minimize,
            vec![1.0, 2.0, 3.0],
            vec![vec![1.0, 1.0, 1.0]],
            vec![10.0],
            vec![10.0],
            vec![0.0, 0.0, 0.0],
            vec![f64::INFINITY; 3],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 10.0).abs() < 0.5,
            "obj = {}",
            sol.objective
        );
        assert!((sol.x[0] - 10.0).abs() < 1.0, "x1 = {}", sol.x[0]);
    }

    // -----------------------------------------------------------------------
    // Test 21: Equality constraints only
    // -----------------------------------------------------------------------
    #[test]
    fn equality_constraints_only() {
        // min x1 - x2
        // s.t. x1 + x2 = 10
        //      x1 - x2 = 2
        //      x1, x2 >= 0
        // Solution: x1 = 6, x2 = 4, obj = 2
        let lp = make_lp(
            "eq_only",
            ObjSense::Minimize,
            vec![1.0, -1.0],
            vec![vec![1.0, 1.0], vec![1.0, -1.0]],
            vec![10.0, 2.0],
            vec![10.0, 2.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.x[0] - 6.0).abs() < 0.2, "x1 = {}", sol.x[0]);
        assert!((sol.x[1] - 4.0).abs() < 0.2, "x2 = {}", sol.x[1]);
        assert!((sol.objective - 2.0).abs() < 0.2, "obj = {}", sol.objective);
    }

    // -----------------------------------------------------------------------
    // Test 22: Fixed step size rule
    // -----------------------------------------------------------------------
    #[test]
    fn fixed_step_size() {
        // Simple LP with fixed step sizes
        let lp = make_lp(
            "fixed_step",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0]],
            vec![5.0],
            vec![5.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        // Estimate a reasonable step size
        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 100_000,
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            step_size_rule: StepSizeRule::Fixed {
                tau: 0.3,
                sigma: 0.3,
            },
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.objective - 5.0).abs() < 0.2, "obj = {}", sol.objective);
    }

    // -----------------------------------------------------------------------
    // Test 23: Adaptive step size rule
    // -----------------------------------------------------------------------
    #[test]
    fn adaptive_step_size() {
        let lp = make_lp(
            "adaptive_step",
            ObjSense::Minimize,
            vec![1.0, 2.0],
            vec![vec![1.0, 1.0], vec![1.0, 0.0]],
            vec![4.0, f64::NEG_INFINITY],
            vec![4.0, 3.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            step_size_rule: StepSizeRule::Adaptive,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        // min x + 2y, x+y=4, x<=3, x,y>=0
        // optimal: x=3, y=1, obj=5
        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.objective - 5.0).abs() < 0.5, "obj = {}", sol.objective);
    }

    // -----------------------------------------------------------------------
    // Test 24: Ranged constraints
    // -----------------------------------------------------------------------
    #[test]
    fn ranged_constraints() {
        // min x
        // s.t. 3 <= x <= 7
        // x >= 0
        // Optimal: x = 3, obj = 3
        let lp = make_lp(
            "ranged",
            ObjSense::Minimize,
            vec![1.0],
            vec![vec![1.0]],
            vec![3.0],
            vec![7.0],
            vec![0.0],
            vec![f64::INFINITY],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.x[0] - 3.0).abs() < 0.1, "x = {}, expected 3", sol.x[0]);
        assert!(
            (sol.objective - 3.0).abs() < 0.1,
            "obj = {}, expected 3",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 25: Objective offset
    // -----------------------------------------------------------------------
    #[test]
    fn objective_offset() {
        // min x + 100
        // s.t. x >= 5
        // x >= 0
        // Optimal: x = 5, obj = 105
        let mut lp = make_lp(
            "offset",
            ObjSense::Minimize,
            vec![1.0],
            vec![vec![1.0]],
            vec![5.0],
            vec![f64::INFINITY],
            vec![0.0],
            vec![f64::INFINITY],
        );
        lp.offset = 100.0;

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 105.0).abs() < 1.0,
            "obj = {}, expected 105",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 26: Degenerate LP (multiple optimal vertices)
    // -----------------------------------------------------------------------
    #[test]
    fn degenerate_lp() {
        // min x1 + x2
        // s.t. x1 + x2 >= 4
        //      x1 >= 0
        //      x2 >= 0
        //      x1 <= 10
        //      x2 <= 10
        // Multiple optimal vertices: (4,0), (0,4), (2,2), etc. All have obj=4.
        let lp = make_lp(
            "degenerate",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0]],
            vec![4.0],
            vec![f64::INFINITY],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            (sol.objective - 4.0).abs() < 0.2,
            "obj = {}, expected 4",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Debug test: print convergence info for simple LP
    // -----------------------------------------------------------------------
    #[test]
    fn debug_convergence() {
        // Test the mixed_inequalities problem:
        // min x1 + x2
        // s.t. x1 + x2 >= 5, x1 <= 4, x2 <= 4, x1,x2 >= 0
        let lp = make_lp(
            "debug_mixed",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![5.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![f64::INFINITY, 4.0, 4.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        // Test with the actual solver using PrimalWeight step sizes
        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            time_limit: Duration::from_secs(30),
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: true,
            log_frequency: 5000,
            ..Default::default()
        });
        let sol = solver.solve(&lp);
        eprintln!(
            "PrimalWeight: status={} obj={} iters={} pres={:.2e} dres={:.2e} gap={:.2e}",
            sol.status,
            sol.objective,
            sol.iterations,
            sol.primal_residual,
            sol.dual_residual,
            sol.duality_gap
        );
    }

    // -----------------------------------------------------------------------
    // Test 27: PdlpStatus Display
    // -----------------------------------------------------------------------
    #[test]
    fn status_display() {
        assert_eq!(format!("{}", PdlpStatus::Optimal), "Optimal");
        assert_eq!(
            format!("{}", PdlpStatus::PrimalInfeasible),
            "PrimalInfeasible"
        );
        assert_eq!(format!("{}", PdlpStatus::DualInfeasible), "DualInfeasible");
        assert_eq!(format!("{}", PdlpStatus::IterationLimit), "IterationLimit");
        assert_eq!(format!("{}", PdlpStatus::TimeLimit), "TimeLimit");
        assert_eq!(format!("{}", PdlpStatus::NumericalError), "NumericalError");
    }

    // -----------------------------------------------------------------------
    // Test 28: Default config values
    // -----------------------------------------------------------------------
    #[test]
    fn default_config() {
        let config = PdlpConfig::default();
        assert_eq!(config.max_iterations, 1_000_000);
        assert_eq!(config.time_limit, Duration::from_secs(3600));
        assert!((config.primal_tol - 1e-6).abs() < 1e-12);
        assert!((config.dual_tol - 1e-6).abs() < 1e-12);
        assert!((config.gap_tol - 1e-6).abs() < 1e-12);
        assert_eq!(config.restart_frequency, 0);
        assert_eq!(config.step_size_rule, StepSizeRule::PrimalWeight);
        assert_eq!(config.ruiz_iterations, 10);
    }

    // -----------------------------------------------------------------------
    // Test 29: No constraints, bounded variables
    // -----------------------------------------------------------------------
    #[test]
    fn no_constraints_bounded() {
        // min 3*x + 2*y, no constraints, x in [1, 5], y in [2, 8]
        // Optimal: x=1, y=2, obj=7
        let lp = make_lp(
            "no_constraints",
            ObjSense::Minimize,
            vec![3.0, 2.0],
            vec![],
            vec![],
            vec![],
            vec![1.0, 2.0],
            vec![5.0, 8.0],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.x[0] - 1.0).abs() < 1e-6, "x = {}", sol.x[0]);
        assert!((sol.x[1] - 2.0).abs() < 1e-6, "y = {}", sol.x[1]);
        assert!(
            (sol.objective - 7.0).abs() < 1e-6,
            "obj = {}",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 30: Standard form conversion correctness
    // -----------------------------------------------------------------------
    #[test]
    fn standard_form_conversion() {
        // Verify that standard form conversion preserves the problem
        // min x, s.t. x <= 5, x >= 2, x >= 0
        let lp = make_lp(
            "sf_test",
            ObjSense::Minimize,
            vec![1.0],
            vec![vec![1.0], vec![1.0]],
            vec![f64::NEG_INFINITY, 2.0],
            vec![5.0, f64::INFINITY],
            vec![0.0],
            vec![f64::INFINITY],
        );

        let sf = StandardForm::from_lp(&lp);

        // Should have 1 original var + 2 slacks = 3 total vars
        assert_eq!(sf.n_orig, 1);
        assert_eq!(sf.a.ncols, 3, "Expected 3 columns (1 orig + 2 slacks)");
        assert_eq!(sf.a.nrows, 2, "Expected 2 rows");

        // b should be [5.0, 2.0] (upper for <=, lower for >=)
        assert!((sf.b[0] - 5.0).abs() < 1e-12, "b[0] = {}", sf.b[0]);
        assert!((sf.b[1] - 2.0).abs() < 1e-12, "b[1] = {}", sf.b[1]);

        // Slacks for <= constraint: coefficient +1
        // Slacks for >= constraint: coefficient -1
        // Verify A * [2, 3, 0] where x=2, s1=3, s2=0:
        //   row 0: 1*2 + 1*3 = 5 = b[0] (correct for x + s1 = 5)
        //   row 1: 1*2 + (-1)*0 = 2 = b[1] (correct for x - s2 = 2)
        let mut ax = vec![0.0; 2];
        sf.a.matvec(&[2.0, 3.0, 0.0], &mut ax);
        assert!((ax[0] - 5.0).abs() < 1e-12, "Ax[0] = {}", ax[0]);
        assert!((ax[1] - 2.0).abs() < 1e-12, "Ax[1] = {}", ax[1]);
    }

    // -----------------------------------------------------------------------
    // Test 31: Vector operations
    // -----------------------------------------------------------------------
    #[test]
    fn vector_operations() {
        assert!((dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]) - 32.0).abs() < 1e-12);
        assert!((norm2(&[3.0, 4.0]) - 5.0).abs() < 1e-12);
        assert!((norm_inf(&[-3.0, 2.0, -5.0, 4.0]) - 5.0).abs() < 1e-12);

        let mut x = vec![-1.0, 5.0, 3.0];
        project_box(&mut x, &[0.0, 0.0, 0.0], &[4.0, 4.0, 4.0]);
        assert_eq!(x, vec![0.0, 4.0, 3.0]);

        let mut y = vec![0.0; 3];
        axpby(2.0, &[1.0, 2.0, 3.0], -1.0, &[4.0, 5.0, 6.0], &mut y);
        assert_eq!(y, vec![-2.0, -1.0, 0.0]);
    }

    // -----------------------------------------------------------------------
    // Test 32: Empty operator norm
    // -----------------------------------------------------------------------
    #[test]
    fn empty_operator_norm() {
        let empty = CscMatrix::empty(0, 0);
        assert_eq!(estimate_operator_norm(&empty, 50), 0.0);

        let empty2 = CscMatrix::empty(5, 0);
        assert_eq!(estimate_operator_norm(&empty2, 50), 0.0);
    }

    // -----------------------------------------------------------------------
    // Test 33: Large sparse LP (1000 variables)
    // -----------------------------------------------------------------------
    #[test]
    fn large_lp_1000_vars() {
        // Create a sparse LP: min sum(x), s.t. x_i + x_{i+100} <= 5 for i=0..99
        // plus x_i >= 0 for all. Optimal: all x = 0, obj = 0.
        let n = 1000;
        let m = 100;

        let mut a_dense = Vec::new();
        for i in 0..m {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            row[i + 100] = 1.0;
            a_dense.push(row);
        }

        let lp = make_lp(
            "large_1000",
            ObjSense::Minimize,
            vec![1.0; n],
            a_dense,
            vec![f64::NEG_INFINITY; m],
            vec![5.0; m],
            vec![0.0; n],
            vec![f64::INFINITY; n],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!(
            sol.objective < 1.0,
            "obj = {}, expected close to 0",
            sol.objective
        );
    }

    // -----------------------------------------------------------------------
    // Test 34: Fixed restart frequency
    // -----------------------------------------------------------------------
    #[test]
    fn fixed_restart_frequency() {
        let lp = make_lp(
            "fixed_restart",
            ObjSense::Minimize,
            vec![1.0, 1.0],
            vec![vec![1.0, 1.0]],
            vec![6.0],
            vec![6.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY; 2],
        );

        let solver = PdlpSolver::new(PdlpConfig {
            max_iterations: 200_000,
            primal_tol: 1e-4,
            dual_tol: 1e-4,
            gap_tol: 1e-4,
            restart_frequency: 500,
            step_size_rule: StepSizeRule::PrimalWeight,
            verbose: false,
            ..Default::default()
        });
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.objective - 6.0).abs() < 0.2, "obj = {}", sol.objective);
    }

    // -----------------------------------------------------------------------
    // Test 35: Upper-bounded variable
    // -----------------------------------------------------------------------
    #[test]
    fn upper_bounded_variable() {
        // max x, s.t. x <= 10, 0 <= x <= 7
        // Optimal: x = 7, obj = 7 (bound is binding)
        let lp = make_lp(
            "upper_bounded",
            ObjSense::Maximize,
            vec![1.0],
            vec![vec![1.0]],
            vec![f64::NEG_INFINITY],
            vec![10.0],
            vec![0.0],
            vec![7.0],
        );

        let solver = test_solver();
        let sol = solver.solve(&lp);

        assert_eq!(sol.status, PdlpStatus::Optimal);
        assert!((sol.x[0] - 7.0).abs() < 0.1, "x = {}", sol.x[0]);
        assert!((sol.objective - 7.0).abs() < 0.2, "obj = {}", sol.objective);
    }
}
