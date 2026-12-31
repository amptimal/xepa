//! Mehrotra predictor-corrector interior point method implementation.
//!
//! Solves the standard form LP:
//!   min  c^T x
//!   s.t. Ax = b
//!        x >= 0
//!
//! Uses the Mehrotra predictor-corrector algorithm with:
//! - Sparse Cholesky factorization with AMD ordering for the normal equations
//! - Mehrotra's starting point heuristic for a good initial point
//! - Adaptive centering parameter (sigma)
//! - IPOPT-style numerical regularization for ill-conditioned systems
//! - Ruiz equilibration of the constraint matrix for better conditioning
//! - Diagonal clamping for the normal equations scaling matrix
//! - Step length computation with fraction-to-boundary rule

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tracing::{debug, info, trace, warn};

use crate::cholesky::{NormalEquationsBuilder, SparseCholesky, sparse_aat};
use crate::leaves::ReducedSystem;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Which linear system formulation to use in the IPM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearSystemType {
    /// Normal equations A * D * A^T (efficient for small row systems).
    NormalEquations,
    /// Augmented system (indefinite KKT, always sparse even for dense N).
    AugmentedSystem,
    /// Avoid normal equations when their estimated memory or pair count is high.
    Auto,
}

impl Default for LinearSystemType {
    fn default() -> Self {
        LinearSystemType::Auto
    }
}

/// Settings for the IPM solver.
#[derive(Debug, Clone)]
pub struct IPMSettings {
    /// Apply Ruiz equilibration before factorization.
    pub equilibrate: bool,
    /// Maximum number of IPM iterations (default: 100).
    pub max_iterations: usize,
    /// Convergence tolerance for primal/dual residuals and complementarity (default: 1e-8).
    pub tolerance: f64,
    /// Whether to print per-iteration progress (default: false).
    pub verbose: bool,
    /// Primal regularization parameter added to the diagonal of the normal
    /// equations matrix for numerical stability (default: 1e-8).
    /// Explicit augmented LP crossover also accepts a smaller diagonal
    /// in [1e-13, 1e-10] for speculative basis recovery.
    pub primal_regularization: f64,
    /// Fraction-to-boundary parameter (default: 0.9995).
    pub step_fraction: f64,
    /// Wall-clock time limit in seconds (default: f64::INFINITY = no limit).
    pub time_limit_secs: f64,
    /// Maximum memory (in bytes) for Cholesky factorization (default: 8 GB).
    /// If estimated fill-in exceeds this, IPM returns MemoryLimit status.
    pub memory_limit_bytes: usize,
    /// Number of iterative refinement steps for the normal equations solve
    /// (default: 2). Each step recomputes the residual r = rhs - N*dy using
    /// the original (unregularized) normal equations matrix and solves for a
    /// correction using the existing Cholesky factors. This recovers accuracy
    /// lost to regularization and Cholesky roundoff at ~10-15% extra cost per step.
    /// In boxed crossover, zero permits direct normal-equation steps
    /// after initialization while the barrier continues to progress.
    pub refinement_steps: usize,
    /// Which linear system formulation to use (default: Auto).
    /// Auto considers both assembly work and estimated Cholesky memory.
    pub linear_system: LinearSystemType,
}

impl IPMSettings {
    /// Schedule refinement for a speculative boxed-IPM crossover seed.
    /// Wide sparse systems can spend more time correcting directions than
    /// factoring. The boxed solver still corrects initialization, split
    /// systems and stalled iterations. The final basis needs its own check.
    pub fn for_crossover(mut self, model: &xepa_core::LpProblem) -> Self {
        if defer_refinement(model.num_rows, model.num_cols, model.a_matrix.nnz()) {
            self.refinement_steps = 0;
        }
        self
    }
}

fn defer_refinement(rows: usize, cols: usize, nnz: usize) -> bool {
    rows >= 4096 && cols / 2 >= rows && nnz <= cols.saturating_mul(8)
}

#[test]
fn only_wide_sparse_seeds_defer_refinement() {
    assert!(defer_refinement(4096, 8192, 65536));
    assert!(!defer_refinement(4095, 8192, 65536));
    assert!(!defer_refinement(4096, 8191, 30000));
    assert!(!defer_refinement(4096, 8192, 65537));
    assert!(!defer_refinement(usize::MAX, usize::MAX, 1));
}

impl Default for IPMSettings {
    fn default() -> Self {
        Self {
            equilibrate: true,
            max_iterations: 100,
            tolerance: 1e-8,
            verbose: false,
            primal_regularization: 1e-8,
            step_fraction: 0.9995,
            time_limit_secs: f64::INFINITY,
            memory_limit_bytes: 8 * 1024 * 1024 * 1024, // 8 GB
            refinement_steps: 2,
            linear_system: LinearSystemType::Auto,
        }
    }
}

/// Status of the IPM solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IPMStatus {
    /// Suitable for basis construction, with optimality still to be checked.
    CrossoverReady,
    /// Optimal solution found within tolerance.
    Optimal,
    /// Problem detected as primal infeasible.
    Infeasible,
    /// Problem detected as dual unbounded / primal unbounded.
    Unbounded,
    /// Maximum iteration limit reached without convergence.
    MaxIterations,
    /// Numerical difficulties prevented further progress.
    NumericalError,
    /// Solve was cancelled by an external signal.
    Cancelled,
    /// Estimated memory for Cholesky factorization exceeds the limit.
    MemoryLimit,
    /// Time limit exceeded.
    TimeLimit,
}

impl std::fmt::Display for IPMStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IPMStatus::CrossoverReady => write!(f, "CrossoverReady"),
            IPMStatus::Optimal => write!(f, "Optimal"),
            IPMStatus::Infeasible => write!(f, "Infeasible"),
            IPMStatus::Unbounded => write!(f, "Unbounded"),
            IPMStatus::MaxIterations => write!(f, "MaxIterations"),
            IPMStatus::NumericalError => write!(f, "NumericalError"),
            IPMStatus::Cancelled => write!(f, "Cancelled"),
            IPMStatus::MemoryLimit => write!(f, "MemoryLimit"),
            IPMStatus::TimeLimit => write!(f, "TimeLimit"),
        }
    }
}

/// Nonnegative column-bound multipliers of the minimization form.
/// For a maximization problem the minimized cost is the negative cost.
/// Fixed variables use the minimum-norm split. Inactive infinite bounds
/// have zero price. Both entries can be positive on an interior iterate.
#[derive(Debug, Clone)]
pub struct BoundMultipliers {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

/// Result returned by the IPM solver.
#[derive(Debug, Clone)]
pub struct IPMResult {
    /// Primal solution vector (length n).
    pub x: Vec<f64>,
    /// Dual solution / row prices (length m).
    pub y: Vec<f64>,
    /// Signed reduced costs in original coordinates. For a minimization
    /// problem positive entries price lower bounds and negative entries
    /// price upper bounds. Fixed columns use the net multiplier.
    pub s: Vec<f64>,
    /// Original boxed columns only. Available for optimal and crossover
    /// points of the boxed solver. The signed difference agrees with
    /// `s` up to objective sense and stationarity error.
    pub bounds: Option<BoundMultipliers>,
    /// Solve status.
    pub status: IPMStatus,
    /// Number of IPM iterations performed.
    pub iterations: usize,
    /// Primal objective value c^T x.
    pub primal_objective: f64,
    /// Dual objective value b^T y.
    pub dual_objective: f64,
    /// Primal infeasibility ||Ax - b|| / (1 + ||b||).
    pub primal_infeasibility: f64,
    /// Dual infeasibility ||A^T y + s - c|| / (1 + ||c||).
    pub dual_infeasibility: f64,
    /// Complementarity gap x^T s / n.
    pub complementarity_gap: f64,
    /// Wall-clock solve time in seconds.
    pub solve_time_secs: f64,
}

// ---------------------------------------------------------------------------
// Sparse CSC representation (input format)
// ---------------------------------------------------------------------------

/// Constraint matrix A in Compressed Sparse Column (CSC) format.
///
/// Represents an m x n matrix where:
/// - `col_ptrs` has length n+1, with `col_ptrs[j]..col_ptrs[j+1]` indexing into
///   `row_indices` and `values` for column j.
/// - `row_indices` contains the row index for each non-zero.
/// - `values` contains the numerical value for each non-zero.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub num_rows: usize,
    pub num_cols: usize,
    pub col_ptrs: Vec<usize>,
    pub row_indices: Vec<usize>,
    pub values: Vec<f64>,
}

impl xepa_core::equilibration::Columns for CscMatrix {
    fn dimensions(&self) -> (usize, usize) {
        (self.num_rows, self.num_cols)
    }
    fn entries(&self, j: usize) -> impl Iterator<Item = (usize, f64)> {
        let r = self.col_ptrs[j]..self.col_ptrs[j + 1];
        self.row_indices[r.clone()]
            .iter()
            .copied()
            .zip(self.values[r].iter().copied())
    }
}

impl From<xepa_core::CscMatrix> for CscMatrix {
    fn from(a: xepa_core::CscMatrix) -> Self {
        Self {
            num_rows: a.nrows,
            num_cols: a.ncols,
            col_ptrs: a.col_ptrs,
            row_indices: a.row_indices,
            values: a.values,
        }
    }
}

impl CscMatrix {
    /// Number of non-zeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Compute y = A * x (sparse matrix-vector multiply).
    pub fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        CscRef::from(self).mul_vec(x, y);
    }

    /// Compute y = A^T * x (transpose sparse matrix-vector multiply).
    pub fn mul_transpose_vec(&self, x: &[f64], y: &mut [f64]) {
        CscRef::from(self).mul_transpose_vec(x, y);
    }
}

/// Read-only matrix storage shared by the native LP and barrier APIs.
#[derive(Clone, Copy)]
pub(crate) struct CscRef<'a> {
    pub num_rows: usize,
    pub num_cols: usize,
    pub col_ptrs: &'a [usize],
    pub row_indices: &'a [usize],
    pub values: &'a [f64],
}

impl<'a> From<&'a CscMatrix> for CscRef<'a> {
    fn from(a: &'a CscMatrix) -> Self {
        Self {
            num_rows: a.num_rows,
            num_cols: a.num_cols,
            col_ptrs: &a.col_ptrs,
            row_indices: &a.row_indices,
            values: &a.values,
        }
    }
}

impl<'a> From<&'a xepa_core::CscMatrix> for CscRef<'a> {
    fn from(a: &'a xepa_core::CscMatrix) -> Self {
        Self {
            num_rows: a.nrows,
            num_cols: a.ncols,
            col_ptrs: &a.col_ptrs,
            row_indices: &a.row_indices,
            values: &a.values,
        }
    }
}

impl CscRef<'_> {
    pub(crate) fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.num_cols);
        assert_eq!(y.len(), self.num_rows);
        y.iter_mut().for_each(|v| *v = 0.0);
        for j in 0..self.num_cols {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                y[self.row_indices[idx]] += self.values[idx] * xj;
            }
        }
    }

    pub(crate) fn mul_transpose_vec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.num_rows);
        assert_eq!(y.len(), self.num_cols);
        let product = |(j, value): (usize, &mut f64)| {
            let mut sum = 0.0;
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                sum += self.values[idx] * x[self.row_indices[idx]];
            }
            *value = sum;
        };
        if self.values.len() >= 150_000 && self.num_cols >= 1024 && rayon::current_num_threads() > 1
        {
            use rayon::prelude::*;
            y.par_iter_mut()
                .enumerate()
                .with_min_len(512)
                .for_each(product);
        } else {
            y.iter_mut().enumerate().for_each(product);
        }
    }
}

// ---------------------------------------------------------------------------
// Normal equations matvec and iterative refinement
// ---------------------------------------------------------------------------

/// Compute y = (A * diag(d) * A^T) * x — the normal equations matrix-vector product.
///
/// This computes the product without forming N explicitly, using two sparse
/// matvecs: first tmp = A^T * x, then scale by d, then y = A * (d .* tmp).
/// This is used for iterative refinement where we need the exact (unregularized)
/// product to compute residuals.
fn normal_equations_matvec(a: &CscMatrix, d: &[f64], x: &[f64], y: &mut [f64]) {
    let n = a.num_cols;
    // tmp = A^T * x
    let mut tmp = vec![0.0; n];
    a.mul_transpose_vec(x, &mut tmp);
    // tmp = d .* tmp
    for j in 0..n {
        tmp[j] *= d[j];
    }
    // y = A * tmp
    a.mul_vec(&tmp, y);
}

/// Perform iterative refinement on the normal equations solve.
///
/// Given the system N * dy = rhs where N = A * diag(d) * A^T, and an
/// approximate solution dy from a Cholesky solve of (N + reg*I), this
/// refines dy by computing the residual against the TRUE (unregularized)
/// normal equations matrix and solving for a correction.
///
/// This recovers accuracy lost to both regularization bias and Cholesky
/// roundoff. Typically 1-2 steps recover 2-4 digits of accuracy.
fn refine_normal_equations(
    a: &CscMatrix,
    d: &[f64],
    chol: &SparseCholesky,
    rhs: &[f64],
    dy: &mut [f64],
    refinement_steps: usize,
    verbose: bool,
) {
    let m = a.num_rows;
    if refinement_steps == 0 || m == 0 {
        return;
    }

    let norm_rhs: f64 = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let mut n_dy = vec![0.0; m];
    let mut residual = vec![0.0; m];
    let mut correction = vec![0.0; m];

    for step in 0..refinement_steps {
        // Compute N * dy using the TRUE (unregularized) normal equations
        normal_equations_matvec(a, d, dy, &mut n_dy);

        // residual = rhs - N * dy
        let mut max_res = 0.0_f64;
        for i in 0..m {
            residual[i] = rhs[i] - n_dy[i];
            max_res = max_res.max(residual[i].abs());
        }

        let rel_res = max_res / norm_rhs;
        if verbose && step == 0 {
            eprintln!("  Refinement: initial rel residual = {:.2e}", rel_res);
        }

        // If residual is already tiny, no point refining further
        if rel_res < 1e-14 {
            break;
        }

        // Solve (N + reg*I) * correction = residual using existing Cholesky factors
        chol.solve(&residual, &mut correction);

        // dy += correction
        for i in 0..m {
            dy[i] += correction[i];
        }
    }

    if verbose {
        // Compute final residual for reporting
        normal_equations_matvec(a, d, dy, &mut n_dy);
        let mut max_res_final = 0.0_f64;
        for i in 0..m {
            max_res_final = max_res_final.max((rhs[i] - n_dy[i]).abs());
        }
        eprintln!(
            "  Refinement: final rel residual = {:.2e} ({} steps)",
            max_res_final / norm_rhs,
            refinement_steps
        );
    }
}

// ---------------------------------------------------------------------------
// Ruiz Equilibration
// ---------------------------------------------------------------------------

/// Ruiz equilibration for the constraint matrix A.
///
/// Iteratively scales rows and columns so that the max absolute value in each
/// row and column is approximately 1. This dramatically improves the conditioning
/// of the normal equations matrix N = A * D * A^T.
///
/// Returns (row_scale, col_scale) such that the equilibrated matrix is
/// diag(row_scale) * A * diag(col_scale).
fn ruiz_equilibration(a: &CscMatrix, rounds: usize) -> (Vec<f64>, Vec<f64>) {
    use xepa_core::equilibration::{Mode, ruiz};
    let factors = ruiz(a, Mode::Barrier, rounds, || false).expect("uninterruptible equilibration");
    (factors.rows, factors.cols)
}

/// Apply Ruiz equilibration to produce the scaled problem.
/// Returns (A_scaled, b_scaled, c_scaled) where:
///   A_scaled = R * A * C
///   b_scaled = R * b
///   c_scaled = C * c
fn apply_equilibration(
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    row_scale: &[f64],
    col_scale: &[f64],
) -> (CscMatrix, Vec<f64>, Vec<f64>) {
    let m = a.num_rows;
    let n = a.num_cols;

    // Scale matrix
    let mut a_scaled = a.clone();
    for j in 0..n {
        for p in a_scaled.col_ptrs[j]..a_scaled.col_ptrs[j + 1] {
            let i = a_scaled.row_indices[p];
            a_scaled.values[p] *= row_scale[i] * col_scale[j];
        }
    }

    // Scale RHS: b_scaled = R * b
    let b_scaled: Vec<f64> = (0..m).map(|i| b[i] * row_scale[i]).collect();

    // Scale cost: c_scaled = C * c
    let c_scaled: Vec<f64> = (0..n).map(|j| c[j] * col_scale[j]).collect();

    (a_scaled, b_scaled, c_scaled)
}

// ---------------------------------------------------------------------------
// IPM Solver
// ---------------------------------------------------------------------------

/// Estimate the number of non-zeros in A * A^T (lower triangle) without forming it.
///
/// Uses the column intersection counting approach: for each pair of rows (i, j)
/// that co-occur in any column of A, there will be a non-zero in A*A^T[i,j].
/// We count unique row pairs by iterating over columns and tracking which rows
/// are linked. This is O(nnz(A) * max_col_nnz) which is fast enough for the check.
///
/// Returns (estimated_nnz_lower_triangle, estimated_memory_bytes).
pub fn estimate_aat_memory(a: &CscMatrix) -> (usize, usize) {
    let m = a.num_rows;
    let n = a.num_cols;

    if m == 0 || n == 0 {
        return (0, 0);
    }

    // For the memory estimate, we need to account for both the A*A^T formation
    // and the Cholesky factor L. The Cholesky fill-in is typically 2-10x the
    // A*A^T nnz for large problems. We estimate conservatively.
    //
    // Simple upper bound on nnz(A*A^T): sum over columns k of (nnz_in_col_k choose 2)
    // This counts the number of (i,j) pairs that share a column, which is an upper
    // bound on nnz since pairs may share multiple columns.
    let mut aat_nnz_upper: u64 = 0;
    for k in 0..n {
        let col_nnz = (a.col_ptrs[k + 1] - a.col_ptrs[k]) as u64;
        // Each pair of rows in this column contributes to A*A^T
        // Lower triangle only: col_nnz * (col_nnz + 1) / 2 (including diagonal)
        aat_nnz_upper += col_nnz * (col_nnz + 1) / 2;
    }

    // Cap at maximum possible (dense lower triangle)
    let max_lower = (m as u64) * (m as u64 + 1) / 2;
    let aat_nnz = aat_nnz_upper.min(max_lower) as usize;

    // Memory estimate: A*A^T storage + Cholesky L factor (assume ~3x fill-in)
    // Each non-zero takes 8 bytes (f64) + 8 bytes (usize index) = 16 bytes
    // Plus the Cholesky factor L which can be 2-5x the input nnz
    let cholesky_fill_factor = 4usize; // conservative multiplier for L
    let total_nnz_estimate = aat_nnz.saturating_mul(1 + cholesky_fill_factor);
    let bytes_per_nnz = 16; // 8 bytes value + 8 bytes index
    let memory_bytes = total_nnz_estimate.saturating_mul(bytes_per_nnz);

    (aat_nnz, memory_bytes)
}

/// Interior Point Method solver using the Mehrotra predictor-corrector algorithm.
pub struct IPMSolver {
    reduce_leaves: bool,
    adaptive_refinement: bool,
    portable_only: bool,
    settings: IPMSettings,
}

/// Read-only standard-form iterate. Residuals refer to the equilibrated
/// equations and cannot certify a feasible point in the input model.
pub struct PrimalVisit<'a> {
    /// Number of completed Newton steps.
    pub iteration: usize,
    /// Infinity norm of the scaled primal residual divided by max(1, ||b||).
    pub relative_residual: f64,
    /// Standard-form objective, without any model offset.
    pub objective: f64,
    /// Current b'y, a progress signal only. The iterate may be dual infeasible.
    pub dual_estimate: f64,
    x: &'a [f64],
    scaling: &'a [f64],
}

impl PrimalVisit<'_> {
    /// Materialize the primal point in input coordinates only when needed.
    pub fn primal(&self) -> Vec<f64> {
        self.x
            .iter()
            .zip(self.scaling)
            .map(|(x, scale)| x * scale)
            .collect()
    }
}

type Visitor<'a> = dyn FnMut(PrimalVisit<'_>) -> bool + 'a;

struct Monitor<'a, 'b> {
    started: Instant,
    scaling: &'a [f64],
    visitor: Option<&'a mut Visitor<'b>>,
}

impl Monitor<'_, '_> {
    #[inline]
    fn stop(
        &mut self,
        iteration: usize,
        x: &[f64],
        relative_residual: f64,
        objective: f64,
        dual_estimate: f64,
    ) -> bool {
        self.visitor.as_mut().is_some_and(|visit| {
            visit(PrimalVisit {
                iteration,
                relative_residual,
                objective,
                dual_estimate,
                x,
                scaling: self.scaling,
            })
        })
    }
}

impl IPMSolver {
    /// Create a new solver with the given settings.
    pub fn new(settings: IPMSettings) -> Self {
        Self {
            settings,
            reduce_leaves: false,
            adaptive_refinement: false,
            portable_only: false,
        }
    }

    /// Eliminate pendant chains in large augmented systems. This changes
    /// the pivot sequence, so callers must check the recovered residual.
    pub fn with_leaf_reduction(mut self) -> Self {
        self.reduce_leaves = true;
        self
    }

    /// For leaf-reduced heuristic solves, start with a direct LDL solve.
    /// Restore iterative refinement if a trial step fails. All barrier
    /// residual checks, including the final original-space check, still apply.
    pub fn with_adaptive_refinement(mut self) -> Self {
        self.adaptive_refinement = true;
        self
    }

    /// Disable the optional platform factorization for this solver only.
    /// Keep leaf reduction and refinement policy independent of the backend.
    pub fn with_portable_factorization(mut self) -> Self {
        self.portable_only = true;
        self
    }

    /// Native symbolic analysis is not interruptible. Short pricing solves
    /// use the portable backend even when native pricing was requested.
    pub fn native_pricing_enabled(seconds: f64) -> bool {
        cfg!(xepa_accelerate)
            && seconds >= 60.
            && std::env::var("XEPA_IPM_NATIVE").as_deref() == Ok("amd")
    }

    /// Create a solver with default settings.
    pub fn with_defaults() -> Self {
        Self {
            settings: IPMSettings::default(),
            reduce_leaves: false,
            adaptive_refinement: false,
            portable_only: false,
        }
    }

    /// Solve the standard form LP:
    ///   min  c^T x
    ///   s.t. Ax = b, x >= 0
    ///
    /// # Arguments
    /// * `a` - Constraint matrix in CSC format (m x n)
    /// * `b` - Right-hand side vector (length m)
    /// * `c` - Cost vector (length n)
    ///
    /// # Returns
    /// An `IPMResult` containing the primal/dual solution and solve statistics.
    pub fn solve(&self, a: &CscMatrix, b: &[f64], c: &[f64]) -> IPMResult {
        self.solve_impl(a, b, c, None, None)
    }

    /// Solve with an external cancellation flag. If the flag is set to `true`,
    /// the solver will stop and return `IPMStatus::Cancelled`.
    pub fn solve_with_cancel(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        cancel: &AtomicBool,
    ) -> IPMResult {
        self.solve_impl(a, b, c, Some(cancel), None)
    }

    /// Visit finite iterates in either factorization path. Returning true
    /// stops this solve with Cancelled, never Optimal. This is intended for
    /// cooperative heuristics with their own original-model acceptance check.
    pub fn solve_until_primal(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        cancel: Option<&AtomicBool>,
        visitor: &mut dyn FnMut(PrimalVisit<'_>) -> bool,
    ) -> IPMResult {
        self.solve_impl(a, b, c, cancel, Some(visitor))
    }

    fn use_augmented(&self, a: &CscMatrix) -> bool {
        match self.settings.linear_system {
            LinearSystemType::AugmentedSystem => true,
            LinearSystemType::NormalEquations => false,
            LinearSystemType::Auto => {
                let (pairs, bytes) = estimate_aat_memory(a);
                // Prefer the better conditioned augmented equations unless
                // the row system is tiny or much smaller. Wide columns
                // can erase that advantage by generating cliques in A A^T.
                let kkt = a.values.len() + a.num_rows + a.num_cols;
                bytes > self.settings.memory_limit_bytes
                    || (a.num_rows >= 16
                        && (a.num_cols <= a.num_rows.saturating_mul(4)
                            || pairs > kkt.saturating_mul(4)))
            }
        }
    }

    fn solve_impl(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        cancel: Option<&AtomicBool>,
        visitor: Option<&mut Visitor<'_>>,
    ) -> IPMResult {
        let timer = Instant::now();

        let m = a.num_rows;
        let n = a.num_cols;

        assert_eq!(b.len(), m, "b length must equal number of rows in A");
        assert_eq!(c.len(), n, "c length must equal number of columns in A");

        let cancelled = cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
        if n == 0 || m == 0 || cancelled || self.settings.time_limit_secs <= 0.0 {
            return IPMResult {
                bounds: None,
                x: vec![0.0; n],
                y: vec![0.0; m],
                s: c.to_vec(),
                status: if cancelled {
                    IPMStatus::Cancelled
                } else if self.settings.time_limit_secs <= 0.0 {
                    IPMStatus::TimeLimit
                } else if b.iter().any(|&v| v.abs() > self.settings.tolerance) {
                    IPMStatus::Infeasible
                } else if c.iter().any(|&v| v < 0.0) {
                    IPMStatus::Unbounded
                } else {
                    IPMStatus::Optimal
                },
                iterations: 0,
                primal_objective: 0.0,
                dual_objective: 0.0,
                primal_infeasibility: norm_inf(b),
                dual_infeasibility: 0.0,
                complementarity_gap: 0.0,
                solve_time_secs: timer.elapsed().as_secs_f64(),
            };
        }

        // Determine which linear system formulation to use.
        let use_augmented = self.use_augmented(a);

        if use_augmented && self.settings.verbose {
            let (_aat_nnz, est_memory) = estimate_aat_memory(a);
            let est_gb = est_memory as f64 / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "  IPM: using augmented system (est. normal eq. memory: {:.1}GB, limit: {:.1}GB)",
                est_gb,
                self.settings.memory_limit_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        // If normal equations selected but memory check fails, return MemoryLimit.
        if !use_augmented && self.settings.linear_system == LinearSystemType::NormalEquations {
            let (aat_nnz, est_memory) = estimate_aat_memory(a);
            if est_memory > self.settings.memory_limit_bytes {
                let est_gb = est_memory as f64 / (1024.0 * 1024.0 * 1024.0);
                let limit_gb = self.settings.memory_limit_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                warn!(
                    aat_nnz,
                    est_gb,
                    limit_gb,
                    "IPM skipped: estimated Cholesky memory {:.1}GB exceeds limit {:.1}GB",
                    est_gb,
                    limit_gb
                );
                return IPMResult {
                    bounds: None,
                    x: vec![0.0; n],
                    y: vec![0.0; m],
                    s: vec![0.0; n],
                    status: IPMStatus::MemoryLimit,
                    iterations: 0,
                    primal_objective: 0.0,
                    dual_objective: 0.0,
                    primal_infeasibility: f64::INFINITY,
                    dual_infeasibility: f64::INFINITY,
                    complementarity_gap: f64::INFINITY,
                    solve_time_secs: timer.elapsed().as_secs_f64(),
                };
            }
        }

        // -----------------------------------------------------------------
        // Step 0: Ruiz equilibration for better conditioning
        // -----------------------------------------------------------------
        let (row_scale, col_scale) = if self.settings.equilibrate {
            ruiz_equilibration(a, 10)
        } else {
            (vec![1.; a.num_rows], vec![1.; a.num_cols])
        };
        if let Some(result) = self.setup_timeout(timer, b, c) {
            return result;
        }
        let (a_eq, b_eq, c_eq) = apply_equilibration(a, b, c, &row_scale, &col_scale);

        // Solve the equilibrated problem using the chosen formulation.
        let mut monitor = Monitor {
            started: timer,
            scaling: &col_scale,
            visitor,
        };
        let eq_result = if use_augmented {
            self.solve_inner_augmented(&a_eq, &b_eq, &c_eq, &row_scale, cancel, &mut monitor)
        } else {
            self.solve_inner(&a_eq, &b_eq, &c_eq, cancel, &mut monitor)
        };

        // Unscale the solution:
        //   x_orig = C * x_eq  (since A_eq * x_eq = b_eq => R*A*C * x_eq = R*b => A*(C*x_eq) = b)
        //   y_orig = R * y_eq  (dual scaling)
        //   s_orig = C^-1 * s_eq
        let mut x_orig = vec![0.0; n];
        let mut y_orig = vec![0.0; m];
        for j in 0..n {
            x_orig[j] = col_scale[j] * eq_result.x[j];
        }
        for i in 0..m {
            y_orig[i] = row_scale[i] * eq_result.y[i];
        }

        // Preserve the independently computed slack. Substituting c-A^T y
        // would make the reported dual residual identically zero.
        let s_orig: Vec<_> = eq_result
            .s
            .iter()
            .zip(&col_scale)
            .map(|(s, scale)| s / scale)
            .collect();

        // Compute final statistics in original space
        let norm_b = norm_inf(b).max(1.0);
        let norm_c = norm_inf(c).max(1.0);

        let mut r_b = vec![0.0; m];
        a.mul_vec(&x_orig, &mut r_b);
        for i in 0..m {
            r_b[i] = b[i] - r_b[i];
        }

        let mut r_c = vec![0.0; n];
        a.mul_transpose_vec(&y_orig, &mut r_c);
        for j in 0..n {
            r_c[j] = c[j] - r_c[j] - s_orig[j];
        }

        let primal_obj = dot(c, &x_orig);
        let dual_obj = dot(b, &y_orig);
        let primal_inf = norm_inf(&r_b) / norm_b;
        let dual_inf = norm_inf(&r_c) / norm_c;
        let mu_final = if n > 0 {
            dot(&x_orig, &s_orig) / n as f64
        } else {
            0.0
        };

        let elapsed = timer.elapsed().as_secs_f64();

        let mut status = eq_result.status;
        let tol = self.settings.tolerance;
        let scale = primal_obj.abs().max(dual_obj.abs()).max(1.0);
        // Callers can use a budget-limited iterate for rounding. A failed
        // unscale must never be advertised as a usable partial result.
        let finite = [primal_inf, dual_inf, primal_obj, dual_obj, mu_final]
            .iter()
            .all(|v| v.is_finite())
            && x_orig
                .iter()
                .chain(&s_orig)
                .chain(&y_orig)
                .all(|v| v.is_finite());
        if (!finite && status != IPMStatus::Cancelled)
            || (status == IPMStatus::Optimal
                && !(x_orig.iter().chain(&s_orig).all(|&v| v >= 0.0)
                    && primal_inf <= tol
                    && dual_inf <= tol
                    && mu_final <= tol
                    && (primal_obj - dual_obj).abs() <= tol * scale))
        {
            status = IPMStatus::NumericalError;
        }
        if status == IPMStatus::Optimal {
            info!(
                iterations = eq_result.iterations,
                primal_obj, dual_obj, elapsed, "IPM solve complete"
            );
        } else {
            warn!(
                %status,
                iterations = eq_result.iterations,
                primal_inf,
                dual_inf,
                mu_final,
                "IPM terminated without optimal solution"
            );
        }

        IPMResult {
            bounds: None,
            x: x_orig,
            y: y_orig,
            s: s_orig,
            status,
            iterations: eq_result.iterations,
            primal_objective: primal_obj,
            dual_objective: dual_obj,
            primal_infeasibility: primal_inf,
            dual_infeasibility: dual_inf,
            complementarity_gap: mu_final,
            solve_time_secs: elapsed,
        }
    }

    // Setup work (including equilibration and symbolic analysis) uses
    // the same budget as iterations. No iterate exists at this point.
    fn setup_timeout(&self, started: Instant, b: &[f64], c: &[f64]) -> Option<IPMResult> {
        let elapsed = started.elapsed().as_secs_f64();
        (elapsed >= self.settings.time_limit_secs).then(|| IPMResult {
            bounds: None,
            x: vec![0.; c.len()],
            y: vec![0.; b.len()],
            s: c.to_vec(),
            status: IPMStatus::TimeLimit,
            iterations: 0,
            primal_objective: 0.,
            dual_objective: 0.,
            primal_infeasibility: norm_inf(b),
            dual_infeasibility: 0.,
            complementarity_gap: 0.,
            solve_time_secs: elapsed,
        })
    }

    /// Inner solve on an (already equilibrated) problem.
    fn solve_inner(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        cancel: Option<&AtomicBool>,
        monitor: &mut Monitor<'_, '_>,
    ) -> IPMResult {
        let timer = monitor.started;
        if let Some(result) = self.setup_timeout(timer, b, c) {
            return result;
        }

        let m = a.num_rows;
        let n = a.num_cols;

        // Compute norms for relative convergence tests
        let norm_b = norm_inf(b).max(1.0);
        let norm_c = norm_inf(c).max(1.0);

        // -----------------------------------------------------------------
        // Step 1: Starting point -- Mehrotra's heuristic
        // -----------------------------------------------------------------
        let (mut x, mut y, mut s) = self.compute_initial_point(a, b, c, m, n, timer);

        if self.settings.verbose {
            let x_min = x.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let x_max = x.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let s_min = s.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let s_max = s.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let y_min = y.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let y_max = y.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let mu0 = dot(&x, &s) / n as f64;
            eprintln!(
                "  Init: x=[{:.2e},{:.2e}], s=[{:.2e},{:.2e}], y=[{:.2e},{:.2e}], mu0={:.2e}",
                x_min, x_max, s_min, s_max, y_min, y_max, mu0
            );
        }

        // Workspace vectors
        let mut r_b = vec![0.0; m]; // primal residual
        let mut r_c = vec![0.0; n]; // dual residual
        let mut dx_aff = vec![0.0; n];
        let mut dy_aff = vec![0.0; m];
        let mut ds_aff = vec![0.0; n];
        let mut dx = vec![0.0; n];
        let mut dy = vec![0.0; m];
        let mut ds = vec![0.0; n];
        let mut rhs = vec![0.0; m]; // normal equations RHS
        let mut tmp_n = vec![0.0; n]; // scratch vector length n
        let mut at_dy = vec![0.0; n]; // A^T * dy

        let mut iterations = 0;
        let mut status = IPMStatus::MaxIterations;

        // Every strictly positive diagonal generates the same structural
        // lower triangle in sparse_aat, even for numerical cancellations.
        let mut cached: Option<SparseCholesky> = None;
        let mut pattern = None;
        // Track regularization level for the Cholesky
        let mut base_reg = self.settings.primal_regularization.max(1e-8);
        let mut consecutive_failures = 0u32;

        // Track mu for stagnation detection
        let mut prev_mu = f64::MAX;

        // -----------------------------------------------------------------
        // Step 2: Main iteration loop
        // -----------------------------------------------------------------
        let time_limit = if self.settings.time_limit_secs.is_finite() {
            Some(std::time::Duration::from_secs_f64(
                self.settings.time_limit_secs,
            ))
        } else {
            None
        };

        for iter in 0..self.settings.max_iterations {
            // Check cancellation flag
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    status = IPMStatus::Cancelled;
                    iterations = iter;
                    break;
                }
            }

            // Check time limit
            if let Some(limit) = time_limit {
                if timer.elapsed() >= limit {
                    status = IPMStatus::TimeLimit;
                    iterations = iter;
                    if self.settings.verbose {
                        eprintln!(
                            "  IPM time limit reached ({:.1}s)",
                            self.settings.time_limit_secs
                        );
                    }
                    warn!(iter, "IPM time limit exceeded");
                    break;
                }
            }

            iterations = iter + 1;

            // (a) Compute residuals
            //   r_b = b - A*x
            a.mul_vec(&x, &mut r_b);
            for i in 0..m {
                r_b[i] = b[i] - r_b[i];
            }

            //   r_c = c - A^T*y - s
            a.mul_transpose_vec(&y, &mut r_c);
            for j in 0..n {
                r_c[j] = c[j] - r_c[j] - s[j];
            }

            //   mu = x^T s / n
            let mu = dot(&x, &s) / n as f64;

            // (b) Check convergence
            let primal_inf = norm_inf(&r_b) / norm_b;
            let dual_inf = norm_inf(&r_c) / norm_c;

            let primal_obj = dot(c, &x);
            let dual_obj = dot(b, &y);

            if ![primal_inf, dual_inf, mu, primal_obj, dual_obj]
                .iter()
                .all(|v| v.is_finite())
            {
                status = IPMStatus::NumericalError;
                break;
            }
            if self.settings.verbose {
                eprintln!(
                    "Iter {:3}: pObj={:+.8e}  dObj={:+.8e}  pInf={:.2e}  dInf={:.2e}  mu={:.2e}",
                    iter, primal_obj, dual_obj, primal_inf, dual_inf, mu
                );
            }
            trace!(
                iter,
                primal_obj, dual_obj, primal_inf, dual_inf, mu, "IPM iteration"
            );

            if monitor.stop(iter, &x, primal_inf, primal_obj, dual_obj) {
                status = IPMStatus::Cancelled;
                break;
            }
            let gap = (primal_obj - dual_obj).abs();
            let obj_scale = primal_obj.abs().max(dual_obj.abs()).max(1.0);
            if primal_inf <= self.settings.tolerance
                && dual_inf <= self.settings.tolerance
                && mu <= self.settings.tolerance
                && gap <= obj_scale * self.settings.tolerance
            {
                status = IPMStatus::Optimal;
                break;
            }

            // Detect infeasibility: if dual objective diverges to +inf
            // with bounded dual infeasibility, the primal is infeasible.
            if dual_inf < self.settings.tolerance * 100.0 && dual_obj > 1e20 {
                status = IPMStatus::Infeasible;
                warn!("Problem appears infeasible (dual objective diverging)");
                break;
            }

            // Detect unboundedness: if primal objective diverges to -inf
            if primal_inf < self.settings.tolerance * 100.0 && primal_obj < -1e20 {
                status = IPMStatus::Unbounded;
                warn!("Problem appears unbounded (primal objective diverging)");
                break;
            }

            // Detect mu stagnation: if mu hasn't decreased for many iterations,
            // we're stuck. Check after iteration 10 to give the algorithm time to warm up.
            if iter > 10 && mu > 0.99 * prev_mu {
                consecutive_failures += 1;
                if consecutive_failures > 8 {
                    warn!(iter, mu, "mu stagnated, terminating");
                    status = IPMStatus::NumericalError;
                    break;
                }
            } else {
                // Only reset if we made substantial progress
                if mu < 0.95 * prev_mu {
                    consecutive_failures = 0;
                }
            }
            prev_mu = mu;

            // (c) Form the scaling matrix D = X * S^{-1} (diagonal, stored as vector d)
            //     and the normal equations matrix N = A * diag(d) * A^T
            //
            //     Clamp extreme D values to prevent ill-conditioning.
            //     This is a standard technique used by IPOPT, OOQP, and HiGHS IPM.
            let d_min = 1e-30;
            let d_max = 1e10;
            let d: Vec<f64> = (0..n).map(|j| (x[j] / s[j]).clamp(d_min, d_max)).collect();

            // Estimate D conditioning and adjust regularization.
            // When the condition number of D is very large, the normal equations
            // need more regularization to produce accurate search directions.
            let d_min_val = d.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let d_max_val = d.iter().fold(0.0_f64, |a, &b| a.max(b));
            let d_cond = if d_min_val > 0.0 {
                d_max_val / d_min_val
            } else {
                1e20
            };
            if d_cond > 1e10 {
                // High condition number -- use proportionally more regularization
                let cond_reg = (d_cond.log10() - 10.0).max(0.0) * 1e-8;
                base_reg = base_reg.max(cond_reg);
            }

            // Check cancellation before expensive Cholesky operations
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    status = IPMStatus::Cancelled;
                    iterations = iter;
                    break;
                }
            }

            // Form the normal equations matrix without static regularization.
            // The Cholesky factorization handles dynamic regularization internally.

            // Sparse Cholesky factorization of the normal equations matrix.
            // The factorize call uses faer's dynamic regularization first,
            // then falls back to explicit diagonal perturbation with increasing delta.
            if d.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                status = IPMStatus::NumericalError;
                break;
            }
            let normal = pattern
                .get_or_insert_with(|| NormalEquationsBuilder::new(a))
                .fill(a, &d, 0.);
            if time_limit.is_some_and(|limit| timer.elapsed() >= limit) {
                status = IPMStatus::TimeLimit;
                break;
            }
            let factor = match cached.take() {
                Some(mut chol) => chol.refactorize_with_reg(normal, base_reg).map(|_| chol),
                None => SparseCholesky::factorize(normal, base_reg),
            };
            let chol = match factor {
                Ok(c) => {
                    if self.settings.verbose && iter == 0 {
                        eprintln!("  DEBUG: Cholesky succeeded at iter 0, L nnz={}", c.l_nnz());
                    }
                    c
                }
                Err(e) => {
                    if self.settings.verbose {
                        eprintln!("  DEBUG: Cholesky FAILED at iter {}: {}", iter, e);
                    }
                    // Bump regularization and retry once — factorize already
                    // does internal retry with increasing delta, so one more
                    // attempt with higher base_reg is usually sufficient.
                    base_reg = (base_reg * 10.0).max(1e-2);
                    warn!(iter, base_reg, "Cholesky failed, increased regularization");
                    if time_limit.is_some_and(|limit| timer.elapsed() >= limit) {
                        status = IPMStatus::TimeLimit;
                        break;
                    }
                    match SparseCholesky::factorize(normal, base_reg) {
                        Ok(c) => c,
                        Err(_) => {
                            status = IPMStatus::NumericalError;
                            warn!("Cholesky factorization failed even with strong regularization");
                            break;
                        }
                    }
                }
            };

            base_reg = chol.applied_shift();

            // =================================================================
            // (d) PREDICTOR STEP (affine scaling direction, target XS = 0)
            // =================================================================
            // Normal equations for the affine direction:
            //   (ADA^T)*dy_aff = r_b + A*(D*r_c + x)
            //
            //   dx_aff = D*(A^T * dy_aff - r_c) - x
            //   ds_aff = -s - (S/X)*dx_aff
            //
            // Derivation: From KKT with rhs_xs = -XSe (affine step):
            //   ds = (-xs - s*dx)/x  = -s - (s/x)*dx
            //   Substituting into A^T*dy + ds = r_c:
            //     dx = (x/s)*(A^T*dy - r_c) - x + xs/s = D*(A^T*dy - r_c) - x + x
            //   Wait, let me redo: ds = -(xs + s*dx)/x
            //   A^T*dy + ds = r_c  =>  A^T*dy - s - (s/x)*dx = r_c
            //   => dx = (x/s)*(A^T*dy - r_c - s) = D*(A^T*dy - r_c - s)
            //   = D*A^T*dy - D*r_c - D*s = D*A^T*dy - D*r_c - x
            //
            //   Substituting into A*dx = r_b:
            //   A*(D*A^T*dy - D*r_c - x) = r_b
            //   ADA^T*dy = r_b + A*(D*r_c + x)

            // Compute D*r_c + x
            for j in 0..n {
                tmp_n[j] = d[j] * r_c[j] + x[j];
            }
            // rhs = r_b + A * tmp_n
            a.mul_vec(&tmp_n, &mut rhs);
            for i in 0..m {
                rhs[i] += r_b[i];
            }

            // Solve (A*D*A^T) * dy_aff = rhs
            chol.solve(&rhs, &mut dy_aff);

            // Iterative refinement against the TRUE normal equations (unregularized)
            refine_normal_equations(
                a,
                &d,
                &chol,
                &rhs,
                &mut dy_aff,
                self.settings.refinement_steps,
                self.settings.verbose && iter == 0,
            );

            // Check for NaN in solution
            if dy_aff.iter().any(|v| !v.is_finite()) {
                if self.settings.verbose {
                    let nan_count = dy_aff.iter().filter(|v| !v.is_finite()).count();
                    eprintln!(
                        "  DEBUG: NaN in dy_aff ({} of {}), base_reg={:.2e}",
                        nan_count, m, base_reg
                    );
                }
                warn!(iter, "NaN/Inf in predictor dy, increasing regularization");
                base_reg = (base_reg * 3.0).max(1e-2);
                continue;
            }

            // dx_aff = D * (A^T * dy_aff - r_c) - x
            a.mul_transpose_vec(&dy_aff, &mut at_dy);
            for j in 0..n {
                dx_aff[j] = d[j] * (at_dy[j] - r_c[j]) - x[j];
            }

            // Recover ds from dual feasibility without dividing by tiny x.
            for j in 0..n {
                ds_aff[j] = r_c[j] - at_dy[j];
            }

            // =================================================================
            // (e) CENTERING PARAMETER (Mehrotra heuristic)
            // =================================================================
            let alpha_aff_primal = max_step(&x, &dx_aff);
            let alpha_aff_dual = max_step(&s, &ds_aff);

            // mu_aff = (x + alpha_aff_p * dx_aff)^T (s + alpha_aff_d * ds_aff) / n
            let mu_aff: f64 = (0..n)
                .map(|j| {
                    (x[j] + alpha_aff_primal * dx_aff[j]) * (s[j] + alpha_aff_dual * ds_aff[j])
                })
                .sum::<f64>()
                / n as f64;

            // sigma = (mu_aff / mu)^3, clamped
            let sigma = if mu > 1e-30 {
                (mu_aff / mu).powi(3).clamp(1e-12, 0.99)
            } else {
                0.1
            };

            // =================================================================
            // (f) CORRECTOR STEP (combined centering + corrector direction)
            // =================================================================
            // The combined direction solves the same KKT system but with modified
            // complementarity rhs:
            //   rhs_xs = -XSe + sigma*mu*e - DXaff * DSaff * e
            //
            // Normal equations RHS becomes:
            //   (ADA^T)*dy = r_b + A*(D*r_c + x - (sigma*mu - dxa*dsa)/s )
            //              = r_b + A*(D*r_c + x + rhs_correction)
            // where rhs_correction_j = -(sigma*mu - dx_aff_j * ds_aff_j) / s_j

            for j in 0..n {
                let correction = (sigma * mu - dx_aff[j] * ds_aff[j]) / s[j];
                tmp_n[j] = d[j] * r_c[j] + x[j] - correction;
            }
            a.mul_vec(&tmp_n, &mut rhs);
            for i in 0..m {
                rhs[i] += r_b[i];
            }

            // Solve (ADA^T) * dy = rhs (reusing the same Cholesky factor)
            chol.solve(&rhs, &mut dy);

            // Iterative refinement against the TRUE normal equations (unregularized)
            refine_normal_equations(
                a,
                &d,
                &chol,
                &rhs,
                &mut dy,
                self.settings.refinement_steps,
                false,
            );

            // Check for NaN
            cached = Some(chol);
            if dy.iter().any(|v| !v.is_finite()) {
                warn!(iter, "NaN/Inf in corrector dy, increasing regularization");
                base_reg = (base_reg * 3.0).max(1e-2);
                continue;
            }

            // The combined direction includes the second-order correction.
            a.mul_transpose_vec(&dy, &mut at_dy);
            for j in 0..n {
                let cc = sigma * mu - dx_aff[j] * ds_aff[j];
                dx[j] = d[j] * (at_dy[j] - r_c[j]) - x[j] + cc / s[j];
                ds[j] = r_c[j] - at_dy[j];
            }

            // =================================================================
            // (g) STEP LENGTH (fraction-to-boundary rule)
            // =================================================================
            let alpha_primal = self.settings.step_fraction * max_step(&x, &dx);
            let alpha_dual = self.settings.step_fraction * max_step(&s, &ds);

            if self.settings.verbose {
                eprintln!(
                    "  step: alpha_p={:.6e}  alpha_d={:.6e}  sigma={:.6e}",
                    alpha_primal, alpha_dual, sigma
                );
            }

            // If step sizes are too small, the search direction is bad.
            if alpha_primal < 1e-10 && alpha_dual < 1e-10 {
                base_reg = (base_reg * 2.0).max(1e-2);
                if self.settings.verbose {
                    eprintln!(
                        "  Step too small ({:.2e}, {:.2e}), bumping reg to {:.2e}",
                        alpha_primal, alpha_dual, base_reg
                    );
                }
                // Don't count this as stagnation since we'll retry with more regularization
                continue;
            }

            // =================================================================
            // (h) UPDATE iterates with backtrack safety
            // =================================================================
            // Save iterates in case we need to backtrack.
            let x_prev: Vec<f64> = x.clone();
            let s_prev: Vec<f64> = s.clone();
            let y_prev: Vec<f64> = y.clone();

            for j in 0..n {
                x[j] += alpha_primal * dx[j];
                s[j] += alpha_dual * ds[j];
                // Safety clamp: ensure strict positivity.
                // Use 1e-18 (not 1e-25) to keep x/s ratios within
                // a manageable range for the D = x/s scaling matrix.
                if x[j] < 1e-18 {
                    x[j] = 1e-18;
                }
                if s[j] < 1e-18 {
                    s[j] = 1e-18;
                }
            }
            for i in 0..m {
                y[i] += alpha_dual * dy[i];
            }

            // Check for NaN/Inf in iterates — if any component is non-finite,
            // the step produced garbage. Restore and increase regularization.
            let has_nan = x.iter().any(|v| !v.is_finite())
                || s.iter().any(|v| !v.is_finite())
                || y.iter().any(|v| !v.is_finite());
            if has_nan {
                x.copy_from_slice(&x_prev);
                s.copy_from_slice(&s_prev);
                y.copy_from_slice(&y_prev);
                base_reg = (base_reg * 5.0).max(1e-3);
                warn!(
                    iter,
                    base_reg, "NaN/Inf in iterates after step, restoring and increasing reg"
                );
                consecutive_failures += 1;
                if consecutive_failures > 15 {
                    status = IPMStatus::NumericalError;
                    warn!(iter, "Too many NaN/Inf failures");
                    break;
                }
                continue;
            }

            // Verify the step didn't make things significantly worse.
            // Check primal and dual infeasibility of the new iterate.
            {
                let mut new_rb = vec![0.0; m];
                a.mul_vec(&x, &mut new_rb);
                for i in 0..m {
                    new_rb[i] = b[i] - new_rb[i];
                }
                let new_pinf = norm_inf(&new_rb) / norm_b;

                let mut new_rc = vec![0.0; n];
                a.mul_transpose_vec(&y, &mut new_rc);
                for j in 0..n {
                    new_rc[j] = c[j] - new_rc[j] - s[j];
                }
                let new_dinf = norm_inf(&new_rc) / norm_c;

                // Backtrack if either residual got much worse.
                let backtrack = (iter > 3)
                    && (
                        // Primal infeasibility got much worse
                        new_pinf > primal_inf * 10.0 + 1e-6
                    // Dual infeasibility jumped significantly
                    || (new_dinf > 0.5 && dual_inf < 0.1)
                    || (new_dinf > dual_inf * 10.0 + 1e-4 && dual_inf < 1.0)
                    );

                if backtrack {
                    if self.settings.verbose {
                        eprintln!(
                            "  Backtrack: pInf {:.2e}->{:.2e}, dInf {:.2e}->{:.2e}, bumping reg",
                            primal_inf, new_pinf, dual_inf, new_dinf,
                        );
                    }
                    // Restore iterates
                    x.copy_from_slice(&x_prev);
                    s.copy_from_slice(&s_prev);
                    y.copy_from_slice(&y_prev);
                    base_reg = (base_reg * 2.0).max(1e-2);
                    consecutive_failures += 1;
                    if consecutive_failures > 8 {
                        status = IPMStatus::NumericalError;
                        break;
                    }
                    continue;
                }
            }

            // After a successful step, try to decrease regularization
            // for better accuracy in subsequent iterations.
            if alpha_primal > 0.1 && alpha_dual > 0.1 {
                base_reg = (base_reg * 0.7).max(self.settings.primal_regularization.max(1e-8));
            }

            trace!(alpha_primal, alpha_dual, sigma, "Step taken");
        }

        // -----------------------------------------------------------------
        // Final solution statistics
        // -----------------------------------------------------------------
        a.mul_vec(&x, &mut r_b);
        for i in 0..m {
            r_b[i] = b[i] - r_b[i];
        }
        a.mul_transpose_vec(&y, &mut r_c);
        for j in 0..n {
            r_c[j] = c[j] - r_c[j] - s[j];
        }

        let primal_obj = dot(c, &x);
        let dual_obj = dot(b, &y);
        let primal_inf = norm_inf(&r_b) / norm_b;
        let dual_inf = norm_inf(&r_c) / norm_c;
        let mu_final = dot(&x, &s) / n as f64;

        IPMResult {
            bounds: None,
            x,
            y,
            s,
            status,
            iterations,
            primal_objective: primal_obj,
            dual_objective: dual_obj,
            primal_infeasibility: primal_inf,
            dual_infeasibility: dual_inf,
            complementarity_gap: mu_final,
            solve_time_secs: timer.elapsed().as_secs_f64(),
        }
    }

    /// Inner solve using the augmented system formulation.
    ///
    /// Same Mehrotra predictor-corrector algorithm as `solve_inner`, but uses
    /// the augmented (quasi-definite) KKT system instead of normal equations
    /// Cholesky. This is used when the normal equations matrix would be too
    /// dense or when explicitly requested.
    ///
    /// The augmented system solves:
    /// ```text
    /// [-D⁻¹   A^T] [dx]   [rhs_x]
    /// [ A    δ·I ] [dy] = [rhs_y]
    /// ```
    fn solve_inner_augmented(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        row_scale: &[f64],
        cancel: Option<&AtomicBool>,
        monitor: &mut Monitor<'_, '_>,
    ) -> IPMResult {
        let timer = monitor.started;
        if let Some(result) = self.setup_timeout(timer, b, c) {
            return result;
        }

        let m = a.num_rows;
        let n = a.num_cols;

        let norm_b = norm_inf(b).max(1.0);
        let norm_c = norm_inf(c).max(1.0);

        // Create the augmented system solver (symbolic factorization).
        // Native analysis cannot be interrupted. Reserve it for substantial
        // pricing solves, with the portable path available on any platform.
        let native_budget = (self.adaptive_refinement
            && !self.portable_only
            && Self::native_pricing_enabled(
                self.settings.time_limit_secs - timer.elapsed().as_secs_f64(),
            ))
        .then_some(self.settings.memory_limit_bytes);
        let mut aug_solver = match ReducedSystem::new(a, self.reduce_leaves, native_budget) {
            Ok(s) => s,
            Err(e) => {
                warn!("Augmented system solver creation failed: {}", e);
                return IPMResult {
                    bounds: None,
                    x: vec![0.0; n],
                    y: vec![0.0; m],
                    s: vec![0.0; n],
                    status: IPMStatus::NumericalError,
                    iterations: 0,
                    primal_objective: 0.0,
                    dual_objective: 0.0,
                    primal_infeasibility: f64::INFINITY,
                    dual_infeasibility: f64::INFINITY,
                    complementarity_gap: f64::INFINITY,
                    solve_time_secs: timer.elapsed().as_secs_f64(),
                };
            }
        };

        if let Some(result) = self.setup_timeout(timer, b, c) {
            return result;
        }
        aug_solver.refine = !self.adaptive_refinement;
        // Project onto the equality constraints using the existing KKT pattern.
        // With D = I the Schur complement is A A^T + delta I. Forming
        // it explicitly here would defeat the memory guard in Auto mode.
        let (mut x, mut y, mut s) = if aug_solver.factorize(a, &vec![1.0; n], 1e-6).is_ok() {
            let mut rhs = vec![0.0; n + m];
            let mut sol = vec![0.0; n + m];
            self.project_initial_point(a, b, c, |input, output| {
                rhs[n..].copy_from_slice(input);
                aug_solver.solve(&rhs, &mut sol);
                output.copy_from_slice(&sol[n..]);
            })
        } else {
            (vec![1.0; n], vec![0.0; m], vec![1.0; n])
        };

        if self.settings.verbose {
            let mu0 = dot(&x, &s) / n as f64;
            eprintln!(
                "  Augmented system IPM: n={}, m={}, aug_dim={}, mu0={:.2e}",
                n,
                m,
                n + m,
                mu0
            );
        }

        // Workspace vectors
        let residuals = |x: &[f64], y: &[f64], s: &[f64], rb: &mut [f64], rc: &mut [f64]| {
            a.mul_vec(x, rb);
            for i in 0..m {
                rb[i] = b[i] - rb[i];
            }
            a.mul_transpose_vec(y, rc);
            for j in 0..n {
                rc[j] = c[j] - rc[j] - s[j];
            }
        };
        let mut residuals_valid = false;
        let mut d_inv = vec![0.0; n];
        let mut r_b = vec![0.0; m];
        let mut r_c = vec![0.0; n];
        let mut dx_aff = vec![0.0; n];
        let mut dy_aff = vec![0.0; m];
        let mut ds_aff = vec![0.0; n];
        let mut dx = vec![0.0; n];
        let mut dy = vec![0.0; m];
        let mut ds = vec![0.0; n];
        // Augmented system RHS and solution vectors (length n+m)
        let mut aug_rhs = vec![0.0; n + m];
        let mut aug_sol = vec![0.0; n + m];

        let mut iterations = 0;
        let mut status = IPMStatus::MaxIterations;

        let mut consecutive_failures = 0u32;
        let mut prev_mu = f64::MAX;
        let mut dual_reg_delta = 1e-8_f64;

        let time_limit = if self.settings.time_limit_secs.is_finite() {
            Some(std::time::Duration::from_secs_f64(
                self.settings.time_limit_secs,
            ))
        } else {
            None
        };

        for iter in 0..self.settings.max_iterations {
            // Check cancellation
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    status = IPMStatus::Cancelled;
                    iterations = iter;
                    break;
                }
            }

            // Check time limit
            if let Some(limit) = time_limit {
                if timer.elapsed() >= limit {
                    status = IPMStatus::TimeLimit;
                    iterations = iter;
                    if self.settings.verbose {
                        eprintln!(
                            "  IPM (augmented) time limit reached ({:.1}s)",
                            self.settings.time_limit_secs
                        );
                    }
                    break;
                }
            }

            iterations = iter + 1;

            // The accepted step already evaluated both residuals for
            // backtracking. A rejected trial overwrites those buffers.
            if !residuals_valid {
                residuals(&x, &y, &s, &mut r_b, &mut r_c);
                residuals_valid = true;
            }
            #[cfg(test)]
            {
                // Check against a fresh product on every tested iteration,
                // including retries following rejected trial steps.
                let (mut rb, mut rc) = (vec![0.; m], vec![0.; n]);
                residuals(&x, &y, &s, &mut rb, &mut rc);
                assert_eq!(r_b, rb);
                assert_eq!(r_c, rc);
            }

            let mu = dot(&x, &s) / n as f64;

            // (b) Check convergence
            let primal_inf = norm_inf(&r_b) / norm_b;
            let dual_inf = norm_inf(&r_c) / norm_c;
            let primal_obj = dot(c, &x);
            let dual_obj = dot(b, &y);

            if ![primal_inf, dual_inf, mu, primal_obj, dual_obj]
                .iter()
                .all(|v| v.is_finite())
            {
                status = IPMStatus::NumericalError;
                break;
            }
            if self.settings.verbose {
                eprintln!(
                    "Iter {:3} (aug): pObj={:+.8e}  dObj={:+.8e}  pInf={:.2e}  dInf={:.2e}  mu={:.2e}",
                    iter, primal_obj, dual_obj, primal_inf, dual_inf, mu
                );
            }
            trace!(
                iter,
                primal_obj, dual_obj, primal_inf, dual_inf, mu, "IPM augmented iteration"
            );

            if monitor.stop(iter, &x, primal_inf, primal_obj, dual_obj) {
                status = IPMStatus::Cancelled;
                break;
            }
            let gap = (primal_obj - dual_obj).abs();
            let obj_scale = primal_obj.abs().max(dual_obj.abs()).max(1.0);
            // Near the solution a final step can degrade primal feasibility
            // even as the gap closes. Allow a correction attempt in that case.
            // Both the scaled and original residual must pass before acceptance.
            if primal_inf <= 100.0 * self.settings.tolerance
                && dual_inf <= self.settings.tolerance
                && mu <= self.settings.tolerance
                && gap <= obj_scale * self.settings.tolerance
            {
                let accurate = |res: &[f64]| {
                    res.iter().zip(row_scale).all(|(v, scale)| {
                        v.abs() <= self.settings.tolerance * norm_b.min(scale * 10.0)
                    })
                };
                if accurate(&r_b) {
                    status = IPMStatus::Optimal;
                    break;
                }
                // Weighted least-norm correction on the apparent support.
                // Keep the dual fixed.
                let weights: Vec<_> = x.iter().map(|v| 1.0 / v.clamp(1e-14, 1.0)).collect();
                if time_limit.is_some_and(|limit| timer.elapsed() >= limit) {
                    status = IPMStatus::TimeLimit;
                    break;
                }
                if aug_solver.factorize(a, &weights, 1e-12).is_ok() {
                    aug_rhs[..n].fill(0.0);
                    aug_rhs[n..].copy_from_slice(&r_b);
                    aug_solver.solve(&aug_rhs, &mut aug_sol);
                    for j in 0..n {
                        dx[j] = (x[j] + aug_sol[j]).max(0.0);
                    }
                    a.mul_vec(&dx, &mut dy);
                    for i in 0..m {
                        dy[i] -= b[i];
                    }
                    let obj = dot(c, &dx);
                    if accurate(&dy)
                        && dot(&dx, &s) <= n as f64 * self.settings.tolerance
                        && (obj - dual_obj).abs()
                            <= obj.abs().max(dual_obj.abs()).max(1.) * self.settings.tolerance
                    {
                        x.copy_from_slice(&dx);
                        status = IPMStatus::Optimal;
                        break;
                    }
                }
            }

            // Detect infeasibility/unboundedness
            if dual_inf < self.settings.tolerance * 100.0 && dual_obj > 1e20 {
                status = IPMStatus::Infeasible;
                warn!("Problem appears infeasible (dual objective diverging)");
                break;
            }
            if primal_inf < self.settings.tolerance * 100.0 && primal_obj < -1e20 {
                status = IPMStatus::Unbounded;
                warn!("Problem appears unbounded (primal objective diverging)");
                break;
            }

            // Stagnation detection
            if iter > 10 && mu > 0.99 * prev_mu {
                consecutive_failures += 1;
                if consecutive_failures > 8 {
                    warn!(iter, mu, "mu stagnated (augmented), terminating");
                    status = IPMStatus::NumericalError;
                    break;
                }
            } else if mu < 0.95 * prev_mu {
                consecutive_failures = 0;
            }
            prev_mu = mu;

            // Check cancellation before expensive factorization
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    status = IPMStatus::Cancelled;
                    iterations = iter;
                    break;
                }
            }

            // Large s/x identifies variables near zero. Capping it can
            // reverse the predicted step on tightly bound columns.
            for j in 0..n {
                d_inv[j] = (s[j] / x[j]).max(1e-12);
            }

            if time_limit.is_some_and(|limit| timer.elapsed() >= limit) {
                status = IPMStatus::TimeLimit;
                break;
            }
            // Factorize the augmented system
            if let Err(e) = aug_solver.factorize(a, &d_inv, dual_reg_delta) {
                warn!(iter, %e, "Augmented LDLT factorization failed");
                dual_reg_delta *= 10.0;
                if dual_reg_delta > 1e-2 {
                    status = IPMStatus::NumericalError;
                    break;
                }
                aug_solver.refine = true;
                continue;
            }

            // =================================================================
            // (d) PREDICTOR STEP (affine direction)
            // =================================================================
            // Augmented system for affine step:
            //   [-D⁻¹   A^T] [dx_aff]   [r_c + s]
            //   [ A    δ·I ] [dy_aff] = [r_b    ]
            //
            // The RHS comes from eliminating ds from the KKT system with r_xs = -XSe:
            //   rhs_x = r_c + s  (= r_c - (-XSe)/X = r_c + s)
            //   rhs_y = r_b
            for j in 0..n {
                aug_rhs[j] = r_c[j] + s[j];
            }
            aug_rhs[n..].copy_from_slice(&r_b);

            aug_solver.solve(&aug_rhs, &mut aug_sol);

            // Extract dx_aff and dy_aff
            dx_aff.copy_from_slice(&aug_sol[..n]);
            dy_aff.copy_from_slice(&aug_sol[n..]);

            // Check for NaN
            if aug_sol.iter().any(|v| !v.is_finite()) {
                warn!(iter, "NaN/Inf in augmented predictor, increasing dual reg");
                dual_reg_delta *= 3.0;
                aug_solver.refine = true;
                continue;
            }

            // Use complementarity for small s/x and dual feasibility for
            // large s/x, avoiding cancellation in the less stable equation.
            a.mul_transpose_vec(&dy_aff, &mut ds_aff);
            for j in 0..n {
                ds_aff[j] = if s[j] < x[j] {
                    -s[j] * (1.0 + dx_aff[j] / x[j])
                } else {
                    r_c[j] - ds_aff[j]
                };
            }

            // =================================================================
            // (e) CENTERING PARAMETER
            // =================================================================
            let alpha_aff_primal = max_step(&x, &dx_aff);
            let alpha_aff_dual = max_step(&s, &ds_aff);

            let mu_aff: f64 = (0..n)
                .map(|j| {
                    (x[j] + alpha_aff_primal * dx_aff[j]) * (s[j] + alpha_aff_dual * ds_aff[j])
                })
                .sum::<f64>()
                / n as f64;

            let sigma = if mu > 1e-30 {
                (mu_aff / mu).powi(3).clamp(1e-12, 0.99)
            } else {
                0.1
            };

            // =================================================================
            // (f) CORRECTOR STEP
            // =================================================================
            // For the corrector, the augmented system RHS changes:
            //   rhs_x = r_c + s - (σμ - dx_aff*ds_aff)/x
            //   rhs_y = r_b
            for j in 0..n {
                let correction = (sigma * mu - dx_aff[j] * ds_aff[j]) / x[j];
                aug_rhs[j] = r_c[j] + s[j] - correction;
            }
            // The predictor solve preserves the lower block of aug_rhs.

            // Reuse the same factorization for the corrector solve
            aug_solver.solve(&aug_rhs, &mut aug_sol);

            // Check for NaN
            if aug_sol.iter().any(|v| !v.is_finite()) {
                warn!(iter, "NaN/Inf in augmented corrector, increasing dual reg");
                dual_reg_delta *= 3.0;
                aug_solver.refine = true;
                continue;
            }

            let (dx, dy) = aug_sol.split_at(n);

            // Use complementarity for small s/x and dual feasibility for
            // large s/x, avoiding cancellation in the less stable equation.
            a.mul_transpose_vec(dy, &mut ds);
            for j in 0..n {
                ds[j] = if s[j] < x[j] {
                    (sigma * mu - dx_aff[j] * ds_aff[j] - s[j] * dx[j]) / x[j] - s[j]
                } else {
                    r_c[j] - ds[j]
                };
            }

            // =================================================================
            // (g) STEP LENGTH
            // =================================================================
            let alpha_primal = self.settings.step_fraction * max_step(&x, dx);
            let alpha_dual = self.settings.step_fraction * max_step(&s, &ds);

            if self.settings.verbose {
                eprintln!(
                    "  step (aug): alpha_p={:.6e}  alpha_d={:.6e}  sigma={:.6e}",
                    alpha_primal, alpha_dual, sigma
                );
            }

            if alpha_primal < 1e-10 && alpha_dual < 1e-10 {
                dual_reg_delta = (dual_reg_delta * 2.0).max(1e-6);
                aug_solver.refine = true;
                continue;
            }

            // =================================================================
            // (h) UPDATE with backtrack safety
            // =================================================================
            // Reuse the spent affine directions as trial iterates.
            // Until acceptance, the current iterate remains intact.
            for j in 0..n {
                dx_aff[j] = x[j] + alpha_primal * dx[j];
                ds_aff[j] = s[j] + alpha_dual * ds[j];
                if dx_aff[j] < 1e-18 {
                    dx_aff[j] = 1e-18;
                }
                if ds_aff[j] < 1e-18 {
                    ds_aff[j] = 1e-18;
                }
            }
            for i in 0..m {
                dy_aff[i] = y[i] + alpha_dual * dy[i];
            }
            if dx_aff
                .iter()
                .chain(&ds_aff)
                .chain(&dy_aff)
                .any(|v| !v.is_finite())
            {
                dual_reg_delta = (dual_reg_delta * 5.0).max(1e-5);
                consecutive_failures += 1;
                if consecutive_failures > 15 {
                    status = IPMStatus::NumericalError;
                    break;
                }
                aug_solver.refine = true;
                continue;
            }

            // Backtrack check (same logic as solve_inner)
            {
                residuals(&dx_aff, &dy_aff, &ds_aff, &mut r_b, &mut r_c);
                let new_pinf = norm_inf(&r_b) / norm_b;
                let new_dinf = norm_inf(&r_c) / norm_c;
                let backtrack = (iter > 3)
                    && (new_pinf > primal_inf * 10.0 + 1e-6
                        || (new_dinf > 0.5 && dual_inf < 0.1)
                        || (new_dinf > dual_inf * 10.0 + 1e-4 && dual_inf < 1.0));

                if backtrack {
                    if self.settings.verbose {
                        eprintln!(
                            "  Backtrack (aug): pInf {:.2e}->{:.2e}, dInf {:.2e}->{:.2e}",
                            primal_inf, new_pinf, dual_inf, new_dinf,
                        );
                    }
                    residuals_valid = false;
                    dual_reg_delta = (dual_reg_delta * 2.0).max(1e-6);
                    consecutive_failures += 1;
                    if consecutive_failures > 8 {
                        status = IPMStatus::NumericalError;
                        break;
                    }
                    aug_solver.refine = true;
                    continue;
                }
            }

            std::mem::swap(&mut x, &mut dx_aff);
            std::mem::swap(&mut y, &mut dy_aff);
            std::mem::swap(&mut s, &mut ds_aff);

            // After successful step, try to decrease dual regularization
            if alpha_primal > 0.1 && alpha_dual > 0.1 {
                dual_reg_delta = (dual_reg_delta * 0.7).max(1e-10);
            }

            trace!(alpha_primal, alpha_dual, sigma, "Augmented step taken");
        }

        // Final statistics
        a.mul_vec(&x, &mut r_b);
        for i in 0..m {
            r_b[i] = b[i] - r_b[i];
        }
        a.mul_transpose_vec(&y, &mut r_c);
        for j in 0..n {
            r_c[j] = c[j] - r_c[j] - s[j];
        }

        let primal_obj = dot(c, &x);
        let dual_obj = dot(b, &y);
        let primal_inf = norm_inf(&r_b) / norm_b;
        let dual_inf = norm_inf(&r_c) / norm_c;
        let mu_final = dot(&x, &s) / n as f64;

        IPMResult {
            bounds: None,
            x,
            y,
            s,
            status,
            iterations,
            primal_objective: primal_obj,
            dual_objective: dual_obj,
            primal_infeasibility: primal_inf,
            dual_infeasibility: dual_inf,
            complementarity_gap: mu_final,
            solve_time_secs: timer.elapsed().as_secs_f64(),
        }
    }

    /// Compute Mehrotra's initial point heuristic.
    ///
    /// Instead of the naive x = e, s = e, y = 0, compute an initial point
    /// that is closer to feasibility. The heuristic solves:
    ///   min ||x||^2  s.t. Ax = b   =>  x_hat = A^T (A A^T)^{-1} b
    ///   min ||s||^2  s.t. A^T y + s = c  =>  y_hat = (A A^T)^{-1} A c, s_hat = c - A^T y_hat
    /// Then shift x and s to be strictly positive.
    ///
    /// This follows the Mehrotra starting point from the LIPSOL paper
    /// (Zhang 1996) with modifications for numerical robustness.
    fn compute_initial_point(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        m: usize,
        n: usize,
        timer: Instant,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        // For numerical safety, use unit diagonal for the initial AAT solve
        let theta = vec![1.0; n];
        let aat = sparse_aat(a, &theta);
        if timer.elapsed().as_secs_f64() >= self.settings.time_limit_secs {
            // The loop checks this same clock before the first iteration.
            return (vec![1.; n], vec![0.; m], vec![1.; n]);
        }

        // Try to factorize AAT. If it fails (e.g., rank deficient), fall back
        // to the simple starting point.
        let chol = match SparseCholesky::factorize(&aat, 1e-6) {
            Ok(c) => c,
            Err(_) => {
                debug!("Initial AAT factorization failed, using simple starting point");
                return (vec![1.0; n], vec![0.0; m], vec![1.0; n]);
            }
        };

        self.project_initial_point(a, b, c, |input, output| chol.solve(input, output))
    }

    fn project_initial_point(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        mut solve: impl FnMut(&[f64], &mut [f64]),
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (m, n) = (a.num_rows, a.num_cols);
        // Verify the projection quality by checking residual on b
        let mut check_y = vec![0.0; m];
        solve(b, &mut check_y);
        // Compute AAT * check_y
        let mut check_ax = vec![0.0; n];
        a.mul_transpose_vec(&check_y, &mut check_ax);
        let mut check_aatx = vec![0.0; m];
        a.mul_vec(&check_ax, &mut check_aatx);
        let mut max_res = 0.0_f64;
        let mut max_b = 0.0_f64;
        for i in 0..m {
            max_res = max_res.max((check_aatx[i] - b[i]).abs());
            max_b = max_b.max(b[i].abs());
        }
        let rel_res = if max_b > 0.0 {
            max_res / max_b
        } else {
            max_res
        };
        if rel_res > 1e-4 {
            // AAT solve is too inaccurate -- fall back to simple starting point
            debug!(
                rel_res,
                "Initial AAT solve inaccurate, using simple starting point"
            );
            return (vec![1.0; n], vec![0.0; m], vec![1.0; n]);
        }

        // x_hat = A^T * (AAT)^{-1} * b
        let mut x_hat = check_ax;

        // y_hat = (AAT)^{-1} * A * c
        let mut ac = vec![0.0; m];
        a.mul_vec(c, &mut ac);
        let mut y_hat = vec![0.0; m];
        solve(&ac, &mut y_hat);

        // s_hat = c - A^T * y_hat
        let mut s_hat = vec![0.0; n];
        a.mul_transpose_vec(&y_hat, &mut s_hat);
        for j in 0..n {
            s_hat[j] = c[j] - s_hat[j];
        }

        // Shift to ensure strict positivity:
        // delta_x = max(-1.5 * min(x_hat), 0)
        // delta_s = max(-1.5 * min(s_hat), 0)
        let x_min = x_hat.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let s_min = s_hat.iter().fold(f64::INFINITY, |a, &b| a.min(b));

        let delta_x = if x_min < 0.0 { -1.5 * x_min } else { 0.0 };
        let delta_s = if s_min < 0.0 { -1.5 * s_min } else { 0.0 };

        for j in 0..n {
            x_hat[j] += delta_x;
            s_hat[j] += delta_s;
        }

        // Further shift to ensure a good initial mu (Mehrotra heuristic):
        // delta_x_bar = 0.5 * x_hat^T * s_hat / sum(s_hat)
        // delta_s_bar = 0.5 * x_hat^T * s_hat / sum(x_hat)
        let xs_sum = dot(&x_hat, &s_hat);
        let x_sum: f64 = x_hat.iter().sum();
        let s_sum: f64 = s_hat.iter().sum();

        let delta_x_bar = if s_sum > 1e-30 {
            0.5 * xs_sum / s_sum
        } else {
            1.0
        };
        let delta_s_bar = if x_sum > 1e-30 {
            0.5 * xs_sum / x_sum
        } else {
            1.0
        };

        for j in 0..n {
            x_hat[j] += delta_x_bar;
            s_hat[j] += delta_s_bar;
        }

        // Final safety: ensure all values are at least a small positive number.
        // Use a smaller minimum to avoid distorting the starting point too much.
        let min_val = 1e-6;
        for j in 0..n {
            if x_hat[j] < min_val {
                x_hat[j] = min_val;
            }
            if s_hat[j] < min_val {
                s_hat[j] = min_val;
            }
        }

        // NOTE: We do NOT rescale mu here. The Mehrotra starting point naturally
        // produces x and s that are balanced. Rescaling destroys the
        // x/s ratio which makes D = x/s have a huge condition number.
        // A large initial mu is fine -- the IPM will reduce it.

        (x_hat, y_hat, s_hat)
    }
}

// ---------------------------------------------------------------------------
// Vector utilities
// ---------------------------------------------------------------------------

/// Dot product of two vectors.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(ai, bi)| ai * bi).sum()
}

/// Infinity norm of a vector.
#[inline]
fn norm_inf(v: &[f64]) -> f64 {
    // f64::max skips NaNs, which can make a failed solve appear feasible.
    v.iter().fold(0.0_f64, |norm, x| {
        if x.is_nan() {
            f64::INFINITY
        } else {
            norm.max(x.abs())
        }
    })
}

/// Compute the maximum step alpha in [0, 1] such that v + alpha * dv >= 0
/// for all components. Returns 1.0 if no component is limiting.
///
/// Uses a minimum direction threshold to avoid numerical instability when
/// dv[i] is near-zero (e.g., 1e-20 from roundoff), which would produce
/// astronomical ratios -v[i]/dv[i].
#[inline]
fn max_step(v: &[f64], dv: &[f64]) -> f64 {
    debug_assert_eq!(v.len(), dv.len());
    let mut alpha = 1.0_f64;
    for i in 0..v.len() {
        if dv[i] < -1e-20 {
            let ratio = -v[i] / dv[i];
            if ratio < alpha {
                alpha = ratio;
            }
        }
    }
    alpha
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equilibration_time_counts_for_both_factorizations() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 1,
            col_ptrs: vec![0, 1],
            row_indices: vec![0],
            values: vec![1.],
        };
        let solver = IPMSolver::new(IPMSettings {
            time_limit_secs: 1.,
            ..Default::default()
        });
        let mut monitor = Monitor {
            started: Instant::now() - std::time::Duration::from_secs(2),
            scaling: &[1.],
            visitor: None,
        };
        let normal = solver.solve_inner(&a, &[1.], &[1.], None, &mut monitor);
        let augmented = solver.solve_inner_augmented(&a, &[1.], &[1.], &[1.], None, &mut monitor);
        for result in [normal, augmented] {
            assert_eq!(result.status, IPMStatus::TimeLimit);
            assert_eq!(result.iterations, 0);
            assert!(result.solve_time_secs >= 2.);
        }
    }

    #[test]
    fn nonfinite_residuals_cannot_pass_as_limited_iterates() {
        assert_eq!(norm_inf(&[0.0, f64::NAN, 1.0]), f64::INFINITY);
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 0],
            values: vec![1.0, 1.0],
        };
        for linear_system in [
            LinearSystemType::NormalEquations,
            LinearSystemType::AugmentedSystem,
        ] {
            let solver = IPMSolver::new(IPMSettings {
                linear_system,
                max_iterations: 1,
                ..Default::default()
            });
            // A huge finite slack cap and a large penalty overflow the
            // initial objective, before there is a useful primal iterate.
            let result = solver.solve(&a, &[f64::MAX / 100.0], &[1e9, 1e9]);
            assert_eq!(result.status, IPMStatus::NumericalError);
        }
    }

    /// Simple 2-variable LP:
    ///   min  -x1 - x2
    ///   s.t. x1 + x2 + x3 = 1  (x3 is slack)
    ///        x1, x2, x3 >= 0
    ///
    /// Optimal: x1 = 1 or x2 = 1 (degenerate), obj = -1
    /// Actually: any (x1, x2) with x1+x2=1, x1,x2>=0 is optimal.
    /// The IPM will find the analytic center of optimal face.
    #[test]
    fn test_simple_lp() {
        // A = [1, 1, 1] (1x3 matrix in CSC)
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 3],
            row_indices: vec![0, 0, 0],
            values: vec![1.0, 1.0, 1.0],
        };
        let b = vec![1.0];
        let c = vec![-1.0, -1.0, 0.0];

        let solver = IPMSolver::new(IPMSettings {
            verbose: true,
            ..Default::default()
        });
        let result = solver.solve(&a, &b, &c);

        assert_eq!(result.status, IPMStatus::Optimal);
        assert!((result.primal_objective - (-1.0)).abs() < 1e-6);
        assert!(result.primal_infeasibility < 1e-7);
        assert!(result.dual_infeasibility < 1e-7);
        // x1 + x2 should be close to 1
        assert!((result.x[0] + result.x[1] - 1.0).abs() < 1e-6);
        // x3 (slack) should be close to 0
        assert!(result.x[2] < 1e-4);
    }

    /// Diet problem (>= constraints converted to standard form with surplus):
    ///   min  2*x1 + 3*x2
    ///   s.t. x1 + x2 >= 4   =>  x1 + x2 - x3       = 4
    ///        2*x1 + x2 >= 6  =>  2*x1 + x2     - x4 = 6
    ///        x1, x2, x3, x4 >= 0
    ///
    /// Optimal: x1=4, x2=0, x3=0, x4=2, obj=8
    #[test]
    fn test_diet_problem() {
        // A (2x4) in CSC format:
        // col 0 (x1): rows 0,1 vals 1,2
        // col 1 (x2): rows 0,1 vals 1,1
        // col 2 (x3): row 0 val -1  (surplus)
        // col 3 (x4): row 1 val -1  (surplus)
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 4,
            col_ptrs: vec![0, 2, 4, 5, 6],
            row_indices: vec![0, 1, 0, 1, 0, 1],
            values: vec![1.0, 2.0, 1.0, 1.0, -1.0, -1.0],
        };
        let b = vec![4.0, 6.0];
        let c = vec![2.0, 3.0, 0.0, 0.0];

        let solver = IPMSolver::new(IPMSettings {
            verbose: false,
            ..Default::default()
        });
        let result = solver.solve(&a, &b, &c);

        assert_eq!(result.status, IPMStatus::Optimal);
        assert!(
            (result.primal_objective - 8.0).abs() < 1e-5,
            "expected obj ~8.0, got {}",
            result.primal_objective
        );
        assert!((result.x[0] - 4.0).abs() < 1e-5);
        assert!(result.x[1] < 1e-4); // x2 ~ 0
    }

    /// Infeasible problem:
    ///   min  x1
    ///   s.t. x1 + x2 = 1
    ///        x1 + x2 = 2
    ///        x1, x2 >= 0
    ///
    /// This is infeasible (contradictory constraints).
    #[test]
    fn test_infeasible() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 4],
            row_indices: vec![0, 1, 0, 1],
            values: vec![1.0, 1.0, 1.0, 1.0],
        };
        let b = vec![1.0, 2.0];
        let c = vec![1.0, 0.0];

        let solver = IPMSolver::new(IPMSettings {
            verbose: false,
            ..Default::default()
        });
        let result = solver.solve(&a, &b, &c);

        // The solver may report NumericalError or MaxIterations for infeasible problems
        // since detecting infeasibility via IPM is not always clean
        assert_ne!(result.status, IPMStatus::Optimal);
    }

    /// Larger LP: transportation problem
    ///   min  sum c_ij * x_ij
    ///   s.t. sum_j x_ij = supply_i  for each source i
    ///        sum_i x_ij = demand_j  for each destination j
    ///        x_ij >= 0
    #[test]
    fn test_transportation() {
        // 2 sources, 3 destinations => 6 variables, 5 constraints
        // But supply + demand constraints: 2 + 3 = 5, but one is redundant
        // Use 4 constraints (drop last demand constraint)
        // Variables: x11, x12, x13, x21, x22, x23
        // Supply: x11+x12+x13 = 10, x21+x22+x23 = 15
        // Demand: x11+x21 = 8, x12+x22 = 7 (x13+x23 = 10 implied)
        // But we need standard form: add slack for the implied constraint
        // Actually, let's use all 5 constraints but with a slack:
        // To avoid rank deficiency, use 4 constraints + 1 slack.
        // Keep it simple: 2 supply + 2 demand = 4 constraints, 6 vars + 2 slacks = 8

        // Actually let's do it properly: 2 supply + 3 demand = 5 constraints
        // This is rank-deficient (rank 4), so drop one constraint.
        // Use 4 constraints, 6 variables.

        // Supply: row 0: x11+x12+x13 = 10
        //         row 1: x21+x22+x23 = 15
        // Demand: row 2: x11+x21 = 8
        //         row 3: x12+x22 = 7
        // (x13+x23 = 10 is implied since total supply = total demand = 25... wait 10+15=25, 8+7+10=25)
        // Total demand must equal total supply for feasibility.

        // Actually for a clean test: supply = [10, 15], demand = [8, 7, 10], total = 25 = 25.
        // Drop last demand constraint.

        // Costs: c = [2, 3, 1, 5, 4, 8] for x11..x23
        let n = 6;
        let m = 4;

        // CSC format for A (4x6):
        // x11 (col 0): rows 0,2 (supply1, demand1)
        // x12 (col 1): rows 0,3 (supply1, demand2)
        // x13 (col 2): row 0 (supply1)
        // x21 (col 3): rows 1,2 (supply2, demand1)
        // x22 (col 4): rows 1,3 (supply2, demand2)
        // x23 (col 5): row 1 (supply2)
        let a = CscMatrix {
            num_rows: m,
            num_cols: n,
            col_ptrs: vec![0, 2, 4, 5, 7, 9, 10],
            row_indices: vec![0, 2, 0, 3, 0, 1, 2, 1, 3, 1],
            values: vec![1.0; 10],
        };
        let b = vec![10.0, 15.0, 8.0, 7.0];
        let c = vec![2.0, 3.0, 1.0, 5.0, 4.0, 8.0];

        let solver = IPMSolver::new(IPMSettings {
            verbose: true,
            ..Default::default()
        });
        let result = solver.solve(&a, &b, &c);

        assert_eq!(result.status, IPMStatus::Optimal);
        // Check feasibility
        assert!(result.primal_infeasibility < 1e-6);
        assert!(result.dual_infeasibility < 1e-6);

        // The optimal solution should satisfy all supply/demand constraints
        let x = &result.x;
        let supply1 = x[0] + x[1] + x[2];
        let supply2 = x[3] + x[4] + x[5];
        assert!((supply1 - 10.0).abs() < 1e-5);
        assert!((supply2 - 15.0).abs() < 1e-5);
    }

    #[test]
    fn test_empty_problem() {
        let a = CscMatrix {
            num_rows: 0,
            num_cols: 0,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
        let result = IPMSolver::with_defaults().solve(&a, &[], &[]);
        assert_eq!(result.status, IPMStatus::Optimal);
        assert_eq!(result.iterations, 0);
    }

    #[test]
    fn adaptive_leaf_directions_preserve_original_feasibility_and_cost() {
        let m = 32;
        let mut a = CscMatrix {
            num_rows: m,
            num_cols: 2 * m,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
        for j in 0..m {
            a.row_indices.extend([j, (j + 1) % m, j]);
            a.values.extend([1., 0.5, 1.]);
            a.col_ptrs.extend([3 * j + 2, 3 * j + 3]);
        }
        let b = vec![1.5; m];
        let c: Vec<_> = (0..2 * m)
            .map(|j| if j % 2 == 0 { 1. } else { 1000. })
            .collect();
        let solver = IPMSolver::new(IPMSettings {
            linear_system: LinearSystemType::AugmentedSystem,
            ..Default::default()
        })
        .with_leaf_reduction()
        .with_adaptive_refinement();
        let res = solver.solve(&a, &b, &c);
        assert_eq!(res.status, IPMStatus::Optimal);
        let mut ax = vec![0.; m];
        a.mul_vec(&res.x, &mut ax);
        assert!(ax.iter().all(|v| (v - 1.5).abs() < 1e-7));
        assert!(res.x.iter().all(|v| *v >= 0.));
        assert!((res.primal_objective - m as f64).abs() < 1e-6);
        assert!((res.dual_objective - m as f64).abs() < 1e-6);
        let stop = AtomicBool::new(true);
        assert_eq!(
            solver.solve_with_cancel(&a, &b, &c, &stop).status,
            IPMStatus::Cancelled
        );
    }

    #[test]
    fn cooperative_stop_unscales_without_claiming_optimality() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 0],
            values: vec![1e-3, 100.],
        };
        for linear_system in [
            LinearSystemType::NormalEquations,
            LinearSystemType::AugmentedSystem,
        ] {
            let solver = IPMSolver::new(IPMSettings {
                linear_system,
                ..Default::default()
            });
            let mut seen = Vec::new();
            let result = solver.solve_until_primal(&a, &[5.], &[2., 3.], None, &mut |it| {
                let x = it.primal();
                let obj = 2. * x[0] + 3. * x[1];
                assert!((obj - it.objective).abs() <= 1e-12 * obj.abs().max(1.));
                seen.push(x);
                it.iteration == 1
            });
            assert_eq!(result.status, IPMStatus::Cancelled);
            assert_eq!(seen.len(), 2);
            assert_eq!(result.x, seen[1]);
            let flag = AtomicBool::new(true);
            let stopped =
                solver.solve_until_primal(&a, &[5.], &[2., 3.], Some(&flag), &mut |_| panic!());
            assert_eq!(stopped.status, IPMStatus::Cancelled);
            let regular = solver.solve(&a, &[5.], &[2., 3.]);
            let observed = solver.solve_until_primal(&a, &[5.], &[2., 3.], None, &mut |_| false);
            assert_eq!(regular.status, observed.status);
            assert_eq!(regular.x, observed.x);
        }
    }

    #[test]
    fn augmented_projection_and_cancel_agree_on_scaled_problem() {
        // Independent pairs with dissimilar scales. Each has one very
        // expensive alternative and one with zero marginal cost.
        let m = 32;
        let mut a = CscMatrix {
            num_rows: m,
            num_cols: 2 * m,
            col_ptrs: (0..=2 * m).collect(),
            row_indices: (0..2 * m).map(|j| j / 2).collect(),
            values: vec![1.; 2 * m],
        };
        let mut c = vec![0.; 2 * m];
        for i in 0..m {
            a.values[2 * i] = if i % 2 == 0 { 1e-2 } else { 1e2 };
            c[2 * i + 1] = 1000.;
        }
        let b = vec![2.; m];
        let solver = IPMSolver::with_defaults();
        assert!(solver.use_augmented(&a));
        let flag = AtomicBool::new(false);
        let result = solver.solve(&a, &b, &c);
        let other = solver.solve_with_cancel(&a, &b, &c, &flag);
        assert_eq!(result.status, IPMStatus::Optimal);
        assert_eq!(other.status, result.status);
        assert_eq!(other.x, result.x);
        assert!(result.primal_objective.abs() < 1e-8);
        assert!((result.dual_objective - result.primal_objective).abs() <= 1e-8);
        let mut at_y = vec![0.; 2 * m];
        a.mul_transpose_vec(&result.y, &mut at_y);
        for j in 0..2 * m {
            assert!((c[j] - at_y[j] - result.s[j]).abs() < 1e-5);
        }
        flag.store(true, Ordering::Relaxed);
        assert_eq!(
            solver.solve_with_cancel(&a, &b, &c, &flag).status,
            IPMStatus::Cancelled
        );
        let normal = IPMSolver::new(IPMSettings {
            linear_system: LinearSystemType::NormalEquations,
            memory_limit_bytes: 1,
            ..Default::default()
        });
        assert_eq!(normal.solve(&a, &b, &c).status, IPMStatus::MemoryLimit);
    }

    #[test]
    fn residuals_use_independent_slacks_before_convergence() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 0],
            values: vec![2., 3.],
        };
        let solver = IPMSolver::new(IPMSettings {
            max_iterations: 0,
            ..Default::default()
        });
        let r = solver.solve(&a, &[1.], &[-1., 0.]);
        assert_eq!(r.status, IPMStatus::MaxIterations);
        assert!(r.dual_infeasibility > 0.01);
        let residual = (-1. - 2. * r.y[0] - r.s[0])
            .abs()
            .max((-3. * r.y[0] - r.s[1]).abs());
        assert!((r.dual_infeasibility - residual).abs() < 1e-12);
    }
}
