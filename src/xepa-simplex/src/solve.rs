//! Core dual simplex iteration loop.
//!
//! Assembles all components (sparse LU, pricing, ratio test, crash) into
//! a complete dual simplex solver.

mod pami;
mod refactor;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use tracing::{debug, trace, warn};

use crate::basis::{SimplexBasis, VarStatus};
use crate::constants::*;
use crate::crash;
use crate::data::SimplexData;
use crate::lu::hyper::HyperWorkspace;
use crate::lu::markowitz;
use crate::perturbation;
use crate::pricing::{self, DualPricing, PricingStrategy};
use crate::ratiotest;
use crate::scaling;

use xepa_core::lp::LpProblem;

/// Write an LP problem in free MPS format (debug utility).
fn write_mps_free(lp: &LpProblem, path: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(f, "NAME          reduced")?;
    writeln!(f, "ROWS")?;
    writeln!(f, " N  OBJ")?;
    for i in 0..lp.num_rows {
        let lo_fin = lp.row_lower[i].is_finite();
        let hi_fin = lp.row_upper[i].is_finite();
        let kind = if lo_fin && hi_fin && (lp.row_lower[i] - lp.row_upper[i]).abs() < 1e-10 {
            'E'
        } else if lo_fin && hi_fin {
            'L' // will add range
        } else if lo_fin {
            'G'
        } else {
            'L'
        };
        writeln!(f, " {kind}  R{i}")?;
    }
    writeln!(f, "COLUMNS")?;
    for j in 0..lp.num_cols {
        for p in lp.a_matrix.col_ptrs[j]..lp.a_matrix.col_ptrs[j + 1] {
            let i = lp.a_matrix.row_indices[p];
            let v = lp.a_matrix.values[p];
            writeln!(f, "    C{j}  R{i}  {v:.15e}")?;
        }
        if lp.cost[j] != 0.0 {
            writeln!(f, "    C{j}  OBJ  {:.15e}", lp.cost[j])?;
        }
    }
    writeln!(f, "RHS")?;
    for i in 0..lp.num_rows {
        let lo_fin = lp.row_lower[i].is_finite();
        let hi_fin = lp.row_upper[i].is_finite();
        if lo_fin && hi_fin && (lp.row_lower[i] - lp.row_upper[i]).abs() < 1e-10 {
            writeln!(f, "    RHS1  R{i}  {:.15e}", lp.row_lower[i])?;
        } else if lo_fin && hi_fin {
            writeln!(f, "    RHS1  R{i}  {:.15e}", lp.row_upper[i])?;
        } else if lo_fin {
            writeln!(f, "    RHS1  R{i}  {:.15e}", lp.row_lower[i])?;
        } else if hi_fin {
            writeln!(f, "    RHS1  R{i}  {:.15e}", lp.row_upper[i])?;
        }
    }
    // RANGES for rows with both finite lower and upper (non-equality)
    let mut has_ranges = false;
    for i in 0..lp.num_rows {
        let lo = lp.row_lower[i];
        let hi = lp.row_upper[i];
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() > 1e-10 {
            if !has_ranges {
                writeln!(f, "RANGES")?;
                has_ranges = true;
            }
            writeln!(f, "    RNG1  R{i}  {:.15e}", hi - lo)?;
        }
    }
    writeln!(f, "BOUNDS")?;
    for j in 0..lp.num_cols {
        let lo = lp.col_lower[j];
        let hi = lp.col_upper[j];
        if lo == f64::NEG_INFINITY && hi == f64::INFINITY {
            writeln!(f, " FR BND1  C{j}")?;
        } else {
            if lo != 0.0 {
                if lo == f64::NEG_INFINITY {
                    writeln!(f, " MI BND1  C{j}")?;
                } else {
                    writeln!(f, " LO BND1  C{j}  {lo:.15e}")?;
                }
            }
            if hi < f64::INFINITY {
                writeln!(f, " UP BND1  C{j}  {hi:.15e}")?;
            }
        }
    }
    writeln!(f, "ENDATA")?;
    Ok(())
}

/// Status of the simplex solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimplexStatus {
    /// Optimal solution found.
    Optimal,
    /// Problem is infeasible.
    Infeasible,
    /// Problem is unbounded.
    Unbounded,
    /// Iteration limit reached.
    IterationLimit,
    /// Time limit reached.
    TimeLimit,
    /// Dual objective exceeded caller-supplied cutoff (e.g. MIP incumbent).
    DualObjectiveLimit,
    /// Numerical difficulties.
    NumericalError,
}

impl std::fmt::Display for SimplexStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Optimal => write!(f, "Optimal"),
            Self::Infeasible => write!(f, "Infeasible"),
            Self::Unbounded => write!(f, "Unbounded"),
            Self::IterationLimit => write!(f, "IterationLimit"),
            Self::TimeLimit => write!(f, "TimeLimit"),
            Self::DualObjectiveLimit => write!(f, "DualObjectiveLimit"),
            Self::NumericalError => write!(f, "NumericalError"),
        }
    }
}

/// Result of the simplex solve.
#[derive(Debug, Clone)]
pub struct SimplexResult {
    /// Primal solution (length num_cols, original variables only).
    pub x: Vec<f64>,
    /// Rounded dual solution / shadow prices (length num_rows). For an
    /// ill-conditioned triangular basis use reduced_costs() to avoid
    /// multiplying the rounded prices back into the matrix.
    pub y: Vec<f64>,
    /// Objective value.
    pub objective: f64,
    /// Solve status.
    pub status: SimplexStatus,
    /// Number of iterations performed.
    pub iterations: usize,
    /// The basis at termination.
    pub basis: SimplexBasis,
    /// Solve time.
    pub solve_time: Duration,
    /// Per-phase timing breakdown.
    pub timing: SimplexTiming,
}

impl SimplexResult {
    /// Original structural reduced costs, c - A^T y, in user objective units.
    pub fn reduced_costs(&self, p: &LpProblem) -> Option<Vec<f64>> {
        if self.status != SimplexStatus::Optimal
            || self.y.len() != p.num_rows
            || self.x.len() != p.num_cols
        {
            return None;
        }
        if self.timing.triangular_pivots != 0 {
            return crate::recover::chain::reduced_costs(p, self);
        }
        let mut costs = p.cost.clone();
        for (j, c) in costs.iter_mut().enumerate() {
            *c = crate::session::price(p, j, &self.y);
            if !c.is_finite() {
                return None;
            }
        }
        Some(costs)
    }
}

/// Timing breakdown for major simplex phases.
#[derive(Debug, Clone, Default)]
pub struct SimplexTiming {
    /// A checked dual and reduced costs survived a change of bounds.
    pub reused_prices: bool,
    /// Number of changed nonbasic columns in the batched FTRAN.
    pub bound_columns: usize,
    /// Basis exchanges during sparse crossover, separate from simplex iterations.
    pub dual_pushes: usize,
    pub major_iterations: usize,
    pub minor_iterations: usize,
    pub parallel_columns: usize,
    /// Original basis pivots recovered by exact triangular back substitution.
    pub triangular_pivots: usize,
    pub primal_pushes: usize,
    /// Time spent in factorization/re-factorization paths (includes all post-factorize work).
    pub factorization: Duration,
    /// Time spent in pricing (leaving and reduced-cost feasibility checks).
    pub pricing: Duration,
    /// Time spent in ratio test / entering selection.
    pub ratio_test: Duration,
    /// Time spent in BTRAN calls.
    pub btran: Duration,
    /// Time spent in FTRAN calls.
    pub ftran: Duration,
    /// Time spent in update and basis-change logic.
    pub update: Duration,
    /// Time in pure LU factorization (subset of factorization).
    pub pure_factorize: Duration,
    /// Time in post-factorize recomputation (x_B, duals).
    pub post_factorize: Duration,
    /// Time in DSE weight recomputation.
    pub dse_recompute: Duration,
    /// Number of refactorization events.
    pub refactorize_count: usize,
    /// Count of alpha cross-check failures.
    pub alpha_fail_count: usize,
    /// Count of tiny pivot refactorizations.
    pub tiny_pivot_count: usize,
    /// Count of FT update failures.
    pub ft_fail_count: usize,
    pub fill_refactors: usize,
    /// Count of anti-cycle triggers.
    pub anti_cycle_count: usize,
    /// Count of no-entering retries in main loop.
    pub no_entering_count: usize,
    /// Count of progress stall triggers.
    pub progress_stall_count: usize,
    /// Count of degenerate stall triggers.
    pub degenerate_stall_count: usize,
    /// Count of degenerate dual steps (theta_dual ≈ 0).
    pub degenerate_dual_count: usize,
    /// Count of degenerate primal steps (theta ≈ 0, no flips).
    pub degenerate_primal_count: usize,
    /// Total BFRT flips across all iterations.
    pub total_bfrt_flips: usize,
    /// Cleanup phase iteration count (after perturbation removal).
    pub cleanup_iterations: usize,
    pub phase_one_iterations: usize,
    /// EXPAND anti-degeneracy shifts applied.
    pub expand_shift_count: usize,
    /// DSE weight validation rejections (row re-selected due to bad weight).
    pub dse_reject_count: usize,
}

impl SimplexTiming {
    pub(crate) fn accumulate(&mut self, r: &Self) {
        self.dual_pushes += r.dual_pushes;
        self.major_iterations += r.major_iterations;
        self.minor_iterations += r.minor_iterations;
        self.parallel_columns += r.parallel_columns;
        self.primal_pushes += r.primal_pushes;
        self.phase_one_iterations += r.phase_one_iterations;
        self.factorization += r.factorization;
        self.pricing += r.pricing;
        self.ratio_test += r.ratio_test;
        self.btran += r.btran;
        self.ftran += r.ftran;
        self.update += r.update;
        self.pure_factorize += r.pure_factorize;
        self.post_factorize += r.post_factorize;
        self.dse_recompute += r.dse_recompute;
        self.refactorize_count += r.refactorize_count;
        self.alpha_fail_count += r.alpha_fail_count;
        self.tiny_pivot_count += r.tiny_pivot_count;
        self.ft_fail_count += r.ft_fail_count;
        self.fill_refactors += r.fill_refactors;
        self.anti_cycle_count += r.anti_cycle_count;
        self.no_entering_count += r.no_entering_count;
        self.progress_stall_count += r.progress_stall_count;
        self.degenerate_stall_count += r.degenerate_stall_count;
        self.degenerate_dual_count += r.degenerate_dual_count;
        self.degenerate_primal_count += r.degenerate_primal_count;
        self.total_bfrt_flips += r.total_bfrt_flips;
        self.cleanup_iterations += r.cleanup_iterations;
        self.expand_shift_count += r.expand_shift_count;
        self.dse_reject_count += r.dse_reject_count;
    }
}

/// Configuration for the dual simplex solver.
#[derive(Debug, Clone)]
pub struct SimplexConfig {
    /// Equilibrate original LP rows and columns before a cold solve.
    pub equilibrate: bool,
    /// Maximum number of iterations (default: 100_000_000).
    pub max_iterations: usize,
    /// Primal feasibility tolerance (default: 1e-7).
    pub primal_tol: f64,
    /// Dual feasibility tolerance (default: 1e-7).
    pub dual_tol: f64,
    /// Minimum acceptable pivot magnitude (default: 1e-8).
    pub pivot_tol: f64,
    /// Markowitz threshold for LU factorization (default: 0.1).
    pub markowitz_threshold: f64,
    /// Max FT updates before refactorization (default: 100).
    pub max_ft_updates: usize,
    /// Pricing strategy (default: DSE).
    pub pricing: PricingStrategy,
    /// Enable the backward bound-flipping Harris ratio test.
    pub use_bfrt: bool,
    /// Enable cost perturbation (default: true).
    pub use_perturbation: bool,
    /// Enable triangular crash (default: false).
    pub use_crash: bool,
    /// Time limit in seconds (default: infinity).
    pub time_limit: f64,
    /// Print progress (default: false).
    pub verbose: bool,
    /// Enable presolve (default: false).
    pub use_presolve: bool,
    /// Optional dual objective cutoff for early MIP node pruning (original minimization units).
    pub dual_objective_limit: Option<f64>,
}

impl Default for SimplexConfig {
    fn default() -> Self {
        Self {
            equilibrate: true,
            max_iterations: 100_000_000,
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            pivot_tol: 1e-8,
            markowitz_threshold: 0.1,
            max_ft_updates: 100,
            pricing: PricingStrategy::DualSteepestEdge,
            use_bfrt: true,
            use_perturbation: true,
            use_crash: false,
            time_limit: f64::INFINITY,
            verbose: false,
            use_presolve: false,
            dual_objective_limit: None,
        }
    }
}

/// Keep only the ten columns the ratio test can try. Preserve model
/// order on equal scores, including when merging blocks after edits.
#[derive(Default)]
struct PrimalCandidates {
    entries: [(usize, f64); 10],
    len: usize,
}
impl PrimalCandidates {
    fn offer(&mut self, column: usize, score: f64) {
        let end = self.len.min(self.entries.len() - 1);
        if self.len > end && score <= self.entries[end].1 {
            return;
        }
        let mut pos = end;
        while pos > 0 && score > self.entries[pos - 1].1 {
            self.entries[pos] = self.entries[pos - 1];
            pos -= 1;
        }
        self.entries[pos] = (column, score);
        self.len = end + 1;
    }
    fn ranked(&self) -> &[(usize, f64)] {
        &self.entries[..self.len]
    }
}

/// Each bit denotes an improving or newly touched column. A block
/// outside the pivot row retains both its scores and its ranking.
#[derive(Default)]
struct PriceBlock {
    active: [u64; 4],
    best: PrimalCandidates,
    dirty: bool,
}

#[derive(Default)]
struct PrimalIndex {
    blocks: Vec<PriceBlock>,
    valid: bool,
}

impl PrimalIndex {
    fn reset(&mut self) {
        self.valid = false;
    }
    fn touch(&mut self, j: usize) {
        if self.valid {
            let block = &mut self.blocks[j / 256];
            block.active[(j / 64) % 4] |= 1 << (j % 64);
            block.dirty = true;
        }
    }
    fn best(&mut self, n: usize, mut merit: impl FnMut(usize) -> Option<f64>) -> PrimalCandidates {
        let mut result = PrimalCandidates::default();
        if !self.valid {
            self.blocks.clear();
            self.blocks
                .resize_with(n.div_ceil(256), PriceBlock::default);
            for j in 0..n {
                if let Some(score) = merit(j) {
                    let block = &mut self.blocks[j / 256];
                    block.active[j / 64 % 4] |= 1 << (j % 64);
                    block.best.offer(j, score);
                }
            }
            self.valid = true;
        }
        for (block_id, block) in self.blocks.iter_mut().enumerate() {
            if block.dirty {
                block.best.len = 0;
                for (word, bits) in block.active.iter_mut().enumerate() {
                    let mut todo = *bits;
                    while todo != 0 {
                        let bit = todo.trailing_zeros() as usize;
                        todo &= todo - 1;
                        let j = block_id * 256 + word * 64 + bit;
                        if let Some(score) = merit(j) {
                            block.best.offer(j, score);
                        } else {
                            *bits &= !(1 << bit);
                        }
                    }
                }
                block.dirty = false;
            }
            for &(j, score) in block.best.ranked() {
                if result.len == result.entries.len() && score <= result.entries[result.len - 1].1 {
                    break;
                }
                result.offer(j, score);
            }
        }
        result
    }
}

#[test]
fn primal_index_tracks_flips_sparse_price_changes_and_dense_rebuilds() {
    let n = 65_543;
    let mut costs = vec![0i32; n];
    let mut index = PrimalIndex::default();
    let mut state = 325u64;
    for step in 0..128 {
        if step % 29 == 0 {
            index.reset();
            costs.rotate_left(15);
        }
        for k in 0..137 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = if k == 0 {
                n - 1
            } else {
                (state >> 16) as usize % n
            };
            costs[j] = (state % 131) as i32 - 65;
            index.touch(j);
        }
        let merit = |j: usize| (costs[j] < 0).then_some(-costs[j] as f64);
        let actual = index.best(n, merit);
        let mut all: Vec<_> = (0..n).filter_map(|j| merit(j).map(|s| (j, s))).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(10);
        assert_eq!(actual.ranked(), all);
    }
}

/// Prices and primal point of a verified node in internal minimization
/// units. The matrix and ordered basis pin the coordinates. Bound edits
/// need no invalidation, while objective edits must clear the point.
pub(crate) struct NodePoint {
    pub matrix: std::sync::Weak<crate::data::SimplexMatrix>,
    pub basic: Vec<usize>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub reduced: Vec<f64>,
}

impl NodePoint {
    pub fn matches(&self, d: &SimplexData, b: &SimplexBasis) -> bool {
        self.matrix.ptr_eq(&std::sync::Arc::downgrade(&d.matrix)) && self.basic == b.basic_vars
    }

    /// Strictly retain the old dual face. If a released bound would
    /// require phase I or a different face, use regular initialization.
    fn update(
        &self,
        d: &SimplexData,
        b: &SimplexBasis,
        lu: &crate::lu::SparseLU,
        tol: f64,
        ws: &mut SolveWorkspace,
        timing: &mut SimplexTiming,
    ) -> Option<Vec<f64>> {
        if !self.matches(d, b) {
            return None;
        }
        let mut x = self.x.clone();
        let mut count = 0;
        for (j, status) in b.var_status.iter().enumerate() {
            let dj = self.reduced[j];
            if !dj.is_finite() {
                return None;
            }
            let v = match status {
                VarStatus::Basic if dj.abs() <= tol => continue,
                VarStatus::Fixed if d.lower[j] == d.upper[j] => d.lower[j],
                VarStatus::AtLower if dj >= -tol => d.lower[j],
                VarStatus::AtUpper if dj <= tol => d.upper[j],
                VarStatus::FreeNonbasic if dj.abs() <= tol => 0.,
                _ => return None,
            };
            if v == x[j] {
                continue;
            }
            let delta = x[j] - v;
            if !delta.is_finite() {
                return None;
            }
            x[j] = v;
            count += 1;
            if j < d.num_cols {
                for (i, a) in d.column(j) {
                    ws.rhs[i] = a.mul_add(delta, ws.rhs[i]);
                }
            } else {
                ws.rhs[j - d.num_cols] += delta;
            }
        }
        // B dx_B = -N dx_N. A changed basic bound only affects
        // feasibility. All nonbasic changes share one triangular solve.
        if count != 0 {
            for (i, &v) in ws.rhs.iter().enumerate() {
                if v != 0. {
                    ws.sparse_col_idx.push(i);
                    ws.sparse_col_val.push(v);
                }
            }
            lu.ftran_indexed(
                &ws.sparse_col_idx,
                &ws.sparse_col_val,
                &mut ws.pivot_col,
                &mut ws.hyper,
                &mut ws.pivot_col_idx,
            );
            for &i in &ws.pivot_col_idx {
                x[self.basic[i]] += ws.pivot_col[i];
                if !x[self.basic[i]].is_finite() {
                    return None;
                }
            }
        }
        timing.bound_columns = count;
        timing.reused_prices = true;
        Some(x)
    }
}

/// What can be retained from a previous solve or crossover.
pub(crate) enum RepairStart {
    Node(Option<std::sync::Arc<NodePoint>>),
    Dual,
    Primal(Vec<f64>),
    Crossover,
}

/// The dual simplex solver.
pub struct DualSimplexSolver {
    pub(crate) config: SimplexConfig,
}
pub(crate) struct SolveWorkspace {
    pricing: Option<DualPricing>,
    matrix: std::sync::Weak<crate::data::SimplexMatrix>,
    omitted: Vec<usize>,
    primal: PrimalIndex,
    pricing_rows: Option<xepa_core::CsrMatrix>,
    pivot_col: Vec<f64>,
    pivot_col_idx: Vec<usize>,
    pivot_row_dense: Vec<f64>,
    pivot_row_idx: Vec<usize>,
    col_buf: Vec<f64>,
    flip_col: Vec<f64>,
    flip_support: Vec<usize>,
    flip_rhs: Vec<f64>,
    flip_mark: Vec<bool>,
    rhs: Vec<f64>,
    c_b: Vec<f64>,
    ratio: ratiotest::RatioTestWorkspace,
    touched: Vec<usize>,
    marked: Vec<bool>,
    dense_price: bool,
    /// Pre-allocated workspace for hyper-sparse FTRAN/BTRAN.
    hyper: HyperWorkspace,
    /// Sparse column indices buffer for hyper-sparse FTRAN.
    sparse_col_idx: Vec<usize>,
    /// Sparse column values buffer for hyper-sparse FTRAN.
    sparse_col_val: Vec<f64>,
}

impl SolveWorkspace {
    // A child can only fix more columns. Backtracking may release
    // one that was absent from the compact CSR, requiring a rebuild.
    fn prepare_rows(&mut self, d: &SimplexData) {
        let matrix = std::sync::Arc::downgrade(&d.matrix);
        if self.pricing_rows.is_some()
            && self.matrix.ptr_eq(&matrix)
            && self
                .omitted
                .iter()
                .all(|&j| d.lower[j] == 0. && d.upper[j] == 0.)
        {
            return;
        }
        self.matrix = matrix;
        self.pricing_rows = Self::compact_rows(d);
        self.omitted.clear();
        if self.pricing_rows.is_some() {
            self.omitted
                .extend((0..d.num_cols).filter(|&j| d.lower[j] == 0. && d.upper[j] == 0.));
        }
    }

    fn reset(&mut self) {
        self.primal.reset();
        self.pivot_col.fill(0.);
        self.pivot_col_idx.clear();
        self.pivot_row_dense.fill(0.);
        self.pivot_row_idx.clear();
        self.flip_col.fill(0.);
        self.flip_rhs.fill(0.);
        self.flip_support.clear();
        self.flip_mark.fill(false);
        self.rhs.fill(0.);
        self.col_buf.fill(0.);
        self.c_b.fill(0.);
        self.ratio.alpha.fill(0.);
        self.ratio.alpha_valid = false;
        self.ratio.work_dual_valid = false;
        self.touched.clear();
        self.marked.fill(false);
        self.dense_price = false;
        self.sparse_col_idx.clear();
        self.sparse_col_val.clear();
    }

    /// Index only columns that can participate in pricing this solve.
    fn compact_rows(d: &SimplexData) -> Option<xepa_core::CsrMatrix> {
        let n = d.num_cols;
        if n < 1024 || d.nnz() > 2_000_000 {
            return None;
        }
        let movable = |j: usize| d.lower[j] != 0. || d.upper[j] != 0.;
        if (0..n).filter(|&j| !movable(j)).count() < n / 4 {
            return None;
        }
        let mut rows = xepa_core::CsrMatrix {
            nrows: d.num_rows,
            ncols: n,
            row_ptrs: Vec::with_capacity(d.num_rows + 1),
            col_indices: Vec::with_capacity(d.nnz()),
            values: Vec::with_capacity(d.nnz()),
        };
        rows.row_ptrs.push(0);
        for i in 0..d.num_rows {
            for (coordinate, coefficient) in d.row(i) {
                let j = coordinate;
                if movable(j) {
                    rows.col_indices.push(j);
                    rows.values.push(coefficient);
                }
            }
            rows.row_ptrs.push(rows.values.len());
        }
        Some(rows)
    }

    /// Squared length of e_p^T B^-1 [A I] on the fixed Devex
    /// reference set. Sparse pricing already gathered its support.
    fn devex_norm(&self, pricing: &DualPricing) -> f64 {
        let alpha = &self.ratio.alpha;
        let term = |j: usize| {
            if pricing.devex_index[j] != 0 {
                alpha[j] * alpha[j]
            } else {
                0.
            }
        };
        if alpha.len() < 256 || self.dense_price {
            (0..alpha.len()).map(term).sum()
        } else {
            self.touched.iter().copied().map(term).sum()
        }
    }

    fn reset_price(&mut self, n: usize) {
        let alpha = &mut self.ratio.alpha;
        // Clear dense supports sequentially. Sparse pivots only visit the
        // previous support, including columns that cancelled to zero.
        self.marked.resize(n, false);
        if self.dense_price || self.touched.len() * 5 > n {
            self.dense_price = false;
            alpha.fill(0.);
            self.marked.fill(false);
            self.touched.clear();
        } else {
            for j in self.touched.drain(..) {
                alpha[j] = 0.;
                self.marked[j] = false;
            }
        }
    }

    /// Gather every touched column, even if contributions cancel. Preserve
    /// nonbasic order for ties. Dense rows fall back to the full scan.
    fn price(&mut self, d: &SimplexData, nb: &NonbasicSet) -> bool {
        self.ratio.alpha_valid = true;
        let alpha = &mut self.ratio.alpha;
        if d.num_total < 256 {
            d.row_price(&self.pivot_row_dense, alpha);
            return false;
        }
        self.reset_price(d.num_total);
        // Dense BTRAN support can spend more time maintaining the
        // sparse index than pricing. Count row lengths without reading
        // any coefficients. Overlap can only cause a full scan; it
        // cannot drop a structural coefficient or a logical column.
        let support = &self.pivot_row_idx;
        if self.pricing_rows.is_none()
            && support.len() >= 4
            && support.len().saturating_mul(d.nnz()) >= d.num_rows.saturating_mul(nb.vars.len() / 4)
        {
            let mut entries = support.len();
            for &i in support {
                entries += d.row(i).len();
                if entries >= nb.vars.len() {
                    let alpha = &mut self.ratio.alpha;
                    self.dense_price = true;
                    for &r in support {
                        let pi = self.pivot_row_dense[r];
                        for (j, a) in d.row(r) {
                            alpha[j] += pi * a;
                        }
                        alpha[d.num_cols + r] = pi;
                    }
                    return false;
                }
            }
        }
        let alpha = &mut self.ratio.alpha;
        for &i in &self.pivot_row_idx {
            let pi = self.pivot_row_dense[i];
            let dense = self.touched.len() * 2 >= nb.vars.len();
            self.dense_price |= dense;
            let mut add = |j: usize, a: f64| {
                if !dense && !self.marked[j] {
                    self.touched.push(j);
                    self.marked[j] = true;
                }
                alpha[j] += pi * a;
            };
            if let Some(rows) = &self.pricing_rows {
                let (ids, values) = rows.row_slice(i);
                for (&j, &a) in ids.iter().zip(values) {
                    add(j, a);
                }
            } else {
                for (j, a) in d.row(i) {
                    add(j, a);
                }
            }
            let slack = d.num_cols + i;
            if !dense {
                self.touched.push(slack);
            }
            alpha[slack] = pi;
        }
        // Both ratio tests already exclude basic and fixed variables.
        // Reuse the support directly rather than gathering it through
        // a second random lookup into the nonbasic position map.
        self.touched.len() * 2 < nb.vars.len()
    }

    /// Recompute exact reduced costs dj = c_j - y^T a_j into ratio.work_dual.
    fn sync_work_dual(&mut self, d: &SimplexData, basis: &SimplexBasis, y: &[f64]) {
        self.primal.reset();
        self.ratio.init_alpha(d.num_total);
        let wd = &mut self.ratio.work_dual;
        for j in 0..d.num_total {
            wd[j] = if basis.var_status[j] == VarStatus::Basic {
                0.0
            } else {
                d.reduced_cost_from_dual(j, y)
            };
        }
        self.ratio.work_dual_valid = true;
    }

    /// Incrementally update work_dual after y += theta_dual * pivot_row_dense.
    /// Assumes self.price() was just called for the current pivot_row_dense.
    fn update_work_dual(
        &mut self,
        d: &SimplexData,
        theta_dual: f64,
        entering: usize,
        leaving: usize,
    ) {
        if !self.ratio.work_dual_valid {
            return;
        }
        let wd = &mut self.ratio.work_dual;
        let alpha = &self.ratio.alpha;
        if theta_dual != 0.0 {
            if d.num_total < 256 || self.dense_price || self.touched.len() * 5 > d.num_total {
                for (cost, &a) in wd.iter_mut().zip(alpha) {
                    *cost -= theta_dual * a;
                }
            } else {
                for &j in &self.touched {
                    wd[j] -= theta_dual * alpha[j];
                }
            }
        }
        wd[entering] = 0.0;
        wd[leaving] = -theta_dual;
    }

    fn new(m: usize) -> Self {
        Self {
            pivot_col: vec![0.0; m],
            pivot_col_idx: Vec::new(),
            pivot_row_dense: vec![0.0; m],
            pivot_row_idx: Vec::new(),
            col_buf: vec![0.0; m],
            flip_col: vec![0.0; m],
            flip_support: Vec::new(),
            flip_rhs: vec![0.; m],
            flip_mark: vec![false; m],
            rhs: vec![0.0; m],
            c_b: vec![0.0; m],
            ratio: ratiotest::RatioTestWorkspace::new(m),
            primal: PrimalIndex::default(),
            pricing_rows: None,
            pricing: None,
            matrix: Default::default(),
            omitted: Vec::new(),
            touched: Vec::new(),
            marked: Vec::new(),
            dense_price: false,
            hyper: HyperWorkspace::new(m),
            sparse_col_idx: Vec::new(),
            sparse_col_val: Vec::new(),
        }
    }
}

/// O(1) updatable set of nonbasic, non-fixed variables for ratio-test scans.
struct NonbasicSet {
    vars: Vec<usize>,
    pos: Vec<usize>,
}

impl NonbasicSet {
    fn new(num_total: usize) -> Self {
        Self {
            vars: Vec::new(),
            pos: vec![usize::MAX; num_total],
        }
    }

    fn rebuild(&mut self, basis: &SimplexBasis) {
        self.vars.clear();
        self.pos.fill(usize::MAX);
        for (j, status) in basis.var_status.iter().enumerate() {
            match status {
                VarStatus::Basic | VarStatus::Fixed => {}
                _ => {
                    self.pos[j] = self.vars.len();
                    self.vars.push(j);
                }
            }
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.vars
    }

    #[inline]
    fn remove(&mut self, var: usize) {
        let p = self.pos[var];
        if p == usize::MAX {
            return;
        }
        let last = self.vars.pop().unwrap();
        if p < self.vars.len() {
            self.vars[p] = last;
            self.pos[last] = p;
        }
        self.pos[var] = usize::MAX;
    }

    #[inline]
    fn add(&mut self, var: usize) {
        if self.pos[var] != usize::MAX {
            return;
        }
        self.pos[var] = self.vars.len();
        self.vars.push(var);
    }
}

// A stalled iteration or missing pivot only suggests infeasibility.
// For Ax+s=0, a multiplier y is a certificate if the minimum of
// y'(Ax+s) over the restored variable box is strictly positive.
// Enclose each coefficient and round the lower support outwards.
fn separates_box(data: &SimplexData, y: &[f64], sign: f64) -> bool {
    if y.len() != data.num_rows {
        return false;
    }
    let mut bound = 0.;
    let mut norm = 0.;
    for (i, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return false;
        }
        if v == 0. {
            continue;
        }
        let a = sign * v;
        let j = data.num_cols + i;
        let x = if a > 0. { data.lower[j] } else { data.upper[j] };
        if !x.is_finite() {
            return false;
        }
        bound = a.mul_add(x, bound).next_down();
        norm = (norm + v.abs()).next_up();
    }
    if norm == 0. || !norm.is_finite() {
        return false;
    }
    for j in 0..data.num_cols {
        let (mut lo, mut hi) = (0., 0.);
        for (coordinate, coefficient) in data.column(j) {
            let a = coefficient;
            let v = sign * y[coordinate];
            if v == 0. || a == 0. {
                continue;
            }
            // Exact unit products and exact opposites matter at free columns.
            if lo == hi && (a.abs() == 1. || v.abs() == 1.) && (lo == 0. || lo == -a * v) {
                lo += a * v;
                hi = lo;
            } else {
                lo = a.mul_add(v, lo).next_down();
                hi = a.mul_add(v, hi).next_up();
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            return false;
        }
        if lo == 0. && hi == 0. {
            continue;
        }
        let mut next = f64::INFINITY;
        for x in [data.lower[j], data.upper[j]] {
            let c = if x >= 0. { lo } else { hi };
            if x.is_finite() {
                next = next.min(c.mul_add(x, bound).next_down());
            } else if x.is_nan() || (x > 0. && c < 0.) || (x < 0. && c > 0.) {
                return false;
            }
        }
        bound = next;
        if !bound.is_finite() {
            return false;
        }
    }
    bound.is_finite() && bound > (norm * 1e-7).next_up()
}

impl DualSimplexSolver {
    /// Create a new solver with the given configuration.
    pub fn new(config: SimplexConfig) -> Self {
        Self { config }
    }

    /// Create a solver with default configuration.
    pub fn with_defaults() -> Self {
        Self {
            config: SimplexConfig::default(),
        }
    }

    /// Solve an LP problem with optional presolve.
    pub fn solve_lp(&self, problem: &LpProblem) -> SimplexResult {
        if problem.sense == xepa_core::ObjSense::Maximize {
            let mut min = problem.clone();
            min.sense = xepa_core::ObjSense::Minimize;
            min.offset = -min.offset;
            for c in &mut min.cost {
                *c = -*c;
            }
            let mut r = self.solve_lp(&min);
            r.objective = -r.objective;
            for d in &mut r.y {
                *d = -*d;
            }
            return r;
        }
        let mut result = if self.config.use_presolve {
            self.solve_lp_with_presolve(problem)
        } else {
            self.solve_lp_no_presolve(problem)
        };
        if result.status == SimplexStatus::Optimal {
            result.objective = problem.objective_at(&result.x);
            if !result.objective.is_finite() {
                result.status = SimplexStatus::NumericalError;
            }
        }
        if result.status == SimplexStatus::NumericalError && problem.fixed_row_conflict() {
            result.status = SimplexStatus::Infeasible;
            result.objective = f64::INFINITY;
        }
        result
    }

    /// Solve with presolve → simplex → postsolve pipeline.
    fn solve_lp_with_presolve(&self, problem: &LpProblem) -> SimplexResult {
        let start = Instant::now();
        let original = |iters| {
            let mut cfg = self.config.clone();
            cfg.time_limit = (cfg.time_limit - start.elapsed().as_secs_f64()).max(0.);
            cfg.max_iterations = cfg.max_iterations.saturating_sub(iters);
            cfg.use_presolve = false;
            let mut r = Self::new(cfg).solve_lp_no_presolve(problem);
            r.iterations += iters;
            r.solve_time = start.elapsed();
            r
        };
        // Simplex solves the continuous relaxation. Never round implied
        // bounds using integer markers on the original input.
        let mut relaxation;
        let lp = if problem.is_mip() {
            relaxation = problem.clone();
            relaxation
                .integrality
                .fill(xepa_core::Integrality::Continuous);
            &relaxation
        } else {
            problem
        };
        let deadline = Duration::try_from_secs_f64(self.config.time_limit)
            .ok()
            .and_then(|t| start.checked_add(t / 4));
        let Some(ps) = xepa_presolve::Presolver::default().presolve_until(lp, deadline) else {
            return original(0);
        };
        // Equality sparsification changes the matrix without changing
        // coordinates, so it need not emit a primal postsolve step.
        if ps.infeasible || ps.unbounded {
            return crate::terminal::verify(lp, ps.unbounded && !ps.infeasible, start, deadline)
                .unwrap_or_else(|| original(0));
        }
        // Empty improving columns are deliberately retained by presolve
        // until feasibility of the remaining constraints is established.
        if lp.a_matrix.col_ptrs.windows(2).enumerate().any(|(j, w)| {
            w[0] == w[1]
                && ((lp.cost[j] < 0. && !lp.col_upper[j].is_finite())
                    || (lp.cost[j] > 0. && !lp.col_lower[j].is_finite()))
        }) && let Some(r) = crate::terminal::verify(lp, true, start, deadline)
        {
            return r;
        }
        if ps.postsolve_stack.is_empty() && ps.stats.sparsified_nonzeros == 0 {
            return original(0);
        }

        // Debug: write reduced problem to MPS for external verification
        if std::env::var("XEPA_DUMP_REDUCED").is_ok() {
            let path = "/tmp/reduced_problem.mps";
            if let Err(e) = write_mps_free(&ps.reduced, path) {
                warn!("Failed to write reduced MPS: {e}");
            }
        }

        let mut cfg = self.config.clone();
        cfg.time_limit = (cfg.time_limit - start.elapsed().as_secs_f64()).max(0.) * 0.75;
        let mut result = Self::new(cfg).solve_lp_no_presolve(&ps.reduced);
        if self.recover_basis(problem, &ps, &mut result, start) {
            return result;
        }
        original(result.iterations)
    }

    /// Recover a reduced simplex or crossover optimum. Re-factor B on the
    /// original matrix, compute B^-T c_B and check the original KKT system.
    /// On failure the caller must discard the result and may retry cold.
    pub fn recover_basis(
        &self,
        problem: &LpProblem,
        ps: &xepa_presolve::PresolveResult,
        result: &mut SimplexResult,
        start: Instant,
    ) -> bool {
        let end = Duration::try_from_secs_f64(self.config.time_limit)
            .ok()
            .and_then(|limit| start.checked_add(limit))
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(60));
        let Some(lift) = crate::recover::lift(problem, ps, result, end) else {
            return false;
        };
        if crate::recover::chain::recover(problem, ps, result, &lift, &self.config, end).is_some() {
            result.solve_time = start.elapsed();
            return true;
        }
        let crate::recover::Lift {
            basis,
            x,
            activity,
            needs_rank,
            alternate,
        } = lift;
        let n = problem.num_cols;
        let m = problem.num_rows;
        let objective = result.objective;
        result.x.resize(n, 0.);
        result.y = vec![0.; m];
        result.basis = basis;
        result.status = SimplexStatus::NumericalError;
        let mut min;
        let normalized = if problem.sense == xepa_core::ObjSense::Maximize {
            min = problem.clone();
            min.sense = xepa_core::ObjSense::Minimize;
            min.offset = -min.offset;
            for c in &mut min.cost {
                *c = -*c;
            }
            &min
        } else {
            problem
        };
        // On degenerate faces, many bases reproduce x but only a few
        // reproduce valid prices. Try the unmodified lift briefly before
        // committing the remaining polish budget to reverse pricing.
        if let Some(alternate) = alternate {
            let mut short = self.config.clone();
            short.max_iterations = short
                .max_iterations
                .min(result.iterations.saturating_add(8));
            Self::new(short).polish(normalized, result, start);
            if result.status == SimplexStatus::NumericalError
                && !xepa_core::execution::cancelled()
                && Instant::now() < end
            {
                result.basis = alternate;
                self.polish(normalized, result, start);
            }
        } else {
            self.polish(normalized, result, start);
        }
        // A cardinality-correct lift can still be rank deficient. Rebuild
        // from the original primal vertex before considering a cold solve.
        if !needs_rank
            && result.status == SimplexStatus::NumericalError
            && !xepa_core::execution::cancelled()
            && start.elapsed().as_secs_f64() < self.config.time_limit
            && let Some(repaired) = crate::recover::active_basis(problem, &x, &activity, end)
        {
            result.basis = repaired;
            self.polish(normalized, result, start);
        }
        if problem.sense == xepa_core::ObjSense::Maximize {
            result.objective = -result.objective;
            for d in &mut result.y {
                *d = -*d;
            }
        }
        result.solve_time = start.elapsed();
        if result.status == SimplexStatus::Optimal
            && (result.objective - objective).abs() > 1e-7 * objective.abs().max(1.)
        {
            result.status = SimplexStatus::NumericalError;
        }
        result.status == SimplexStatus::Optimal
    }

    /// Solve without presolve (internal workhorse).
    fn solve_lp_no_presolve(&self, problem: &LpProblem) -> SimplexResult {
        let start = Instant::now();
        let mut data = SimplexData::from_lp(problem);

        // Apply simplex-specific equilibration scaling
        let sc = self.config.equilibrate.then(|| {
            let factors = scaling::scaling_for_model(&data, &problem.integrality);
            scaling::apply_scaling(&mut data, &factors);
            factors
        });

        let (basis, crash_row_map) = if self.config.use_crash {
            let cr = crash::triangular_crash(&data);
            (cr.basis, Some(cr.row_of_pos))
        } else {
            (crash::slack_basis(&data), None)
        };
        // The wide cost range of penalty models needs a tighter tolerance.
        // Perturbations can swamp the useful prices on these models.
        let mut config = self.config.clone();
        let wide = data.cost.iter().any(|c| c.abs() > 1e5);
        if wide {
            config.dual_tol = config.dual_tol.min(1e-9);
        }
        if sc.as_ref().is_some_and(|s| s.sensitive_prices()) {
            config.markowitz_threshold = config.markowitz_threshold.max(0.25);
        }
        if wide || problem.num_rows < 50 {
            config.use_perturbation = false;
        }
        // Matrix conversion, scaling and basis construction precede the
        // pivot loop but share its time limit.
        config.time_limit = (config.time_limit - start.elapsed().as_secs_f64()).max(0.);
        let local = Self::new(config);
        let mut result = local.solve_with_data(data, basis, crash_row_map);

        // Unscale the solution back to original space
        if let Some(sc) = sc {
            scaling::unscale_solution(&mut result.x, &mut result.y, &mut result.objective, &sc);
        }
        // Add objective offset (e.g. from MPS N-row RHS)
        result.objective += problem.offset;
        if result.status == SimplexStatus::Optimal
            && !crate::session::check_solution(problem, &result.x, &result.y)
                .is_some_and(|c| c.satisfies(&self.config))
        {
            result.status = SimplexStatus::NumericalError;
            // The original-space test rejects even small reduced costs
            // pointing at an infinite bound. Use the same accuracy for repair.
            let mut refine = local.config.clone();
            // polish measures from the original start.
            refine.time_limit = self.config.time_limit;
            refine.dual_tol = refine.dual_tol.min(1e-9);
            Self::new(refine).polish(problem, &mut result, start);
        }
        result.solve_time = start.elapsed();
        result
    }

    /// Refinement in original units. Scaling or a perturbed objective can hide
    /// a reduced-cost violation. Keep the basis and pivot on the original LP.
    fn polish(&self, p: &LpProblem, r: &mut SimplexResult, start: Instant) {
        let d = SimplexData::from_lp(p);
        let mut ws = SolveWorkspace::new(d.num_rows);
        let mut x = vec![0.; d.num_total];
        let mut xb = vec![0.; d.num_rows];
        for (j, v) in x.iter_mut().enumerate() {
            *v = match r.basis.var_status[j] {
                VarStatus::AtLower | VarStatus::Fixed => d.lower[j],
                VarStatus::AtUpper => d.upper[j],
                _ => 0.,
            };
            if !v.is_finite() {
                return;
            }
        }
        let Some(mut lu) = self.factorize_basis(&d, &r.basis) else {
            return;
        };
        let mut nonbasic = NonbasicSet::new(d.num_total);
        nonbasic.rebuild(&r.basis);
        let max_polish = self
            .config
            .max_iterations
            .saturating_sub(r.iterations)
            .min((d.num_rows / 2).clamp(1024, 8192));
        let mut need_full_check = true;
        let mut best_gap = f64::INFINITY;
        let mut stale_checks = 0usize;
        for k in 0..=max_polish {
            if xepa_core::execution::cancelled()
                || start.elapsed().as_secs_f64() >= self.config.time_limit
            {
                r.status = SimplexStatus::TimeLimit;
                return;
            }
            if need_full_check || k == max_polish {
                self.recompute_and_sync_basic_values(&d, &r.basis, &lu, &mut x, &mut xb, &mut ws);
                self.compute_duals(&d, &r.basis, &lu, &mut r.y, &mut ws.c_b);
                // Iteratively refine B' y = c_B before pivoting on noise.
                // This path runs only after an original-space rejection or lift.
                for _ in 0..3 {
                    let mut largest = 0_f64;
                    for (pos, &j) in r.basis.basic_vars.iter().enumerate() {
                        let residual = if j < p.num_cols {
                            crate::session::price(p, j, &r.y)
                        } else {
                            -r.y[j - p.num_cols]
                        };
                        ws.c_b[pos] = residual;
                        largest = largest.max(residual.abs());
                    }
                    if largest <= 1e-10 {
                        break;
                    }
                    lu.btran(&ws.c_b, &mut ws.pivot_row_dense);
                    for (yi, delta) in r.y.iter_mut().zip(&ws.pivot_row_dense) {
                        *yi += delta;
                    }
                }
                // A lifted basis can lose absolute feasibility when a long
                // equality is restored. Correct B x_B = -N x_N using the
                // existing factors, keeping every nonbasic variable fixed.
                if k == 0 || r.timing.minor_iterations > 0 {
                    for _ in 0..2 {
                        for (i, residual) in ws.rhs.iter_mut().enumerate() {
                            *residual =
                                crate::session::compensated_price(-x[d.num_cols + i], d.row(i), &x);
                        }
                        if ws.rhs.iter().all(|v| v.abs() <= 1e-12) {
                            break;
                        }
                        lu.ftran(&ws.rhs, &mut ws.pivot_col);
                        for (pos, &j) in r.basis.basic_vars.iter().enumerate() {
                            x[j] += ws.pivot_col[pos];
                            if !x[j].is_finite() {
                                return;
                            }
                            xb[pos] = x[j];
                        }
                    }
                }
                r.x.copy_from_slice(&x[..d.num_cols]);
                for (i, value) in ws.rhs.iter_mut().enumerate() {
                    *value = -crate::session::compensated_price(0., d.row(i), &x);
                }
                let Some(check) = crate::session::check_prices(p, &r.x, &r.y, &ws.rhs, |j| {
                    crate::session::price(p, j, &r.y)
                }) else {
                    return;
                };
                if self.config.verbose && k < 4 {
                    eprintln!("Refinement {k} {check:?}");
                }
                r.objective = check.objective;
                if check.satisfies(&self.config) {
                    r.status = SimplexStatus::Optimal;
                    return;
                }
                // Scaling can hide a small bound violation even when prices
                // are accurate. A primal pivot cannot restore feasibility here.
                // Repair in original units with the current factors. A failed
                // repair supplies neither a new basis nor a status certificate.
                if check.primal > self.config.primal_tol
                    && check.primal <= 1e-3
                    && check.dual <= self.config.dual_tol
                {
                    let left = self.config.max_iterations.saturating_sub(r.iterations);
                    let seconds = self.config.time_limit - start.elapsed().as_secs_f64();
                    if left == 0 || seconds <= 0. || xepa_core::execution::cancelled() {
                        return;
                    }
                    let repair = Self::new(SimplexConfig {
                        max_iterations: left.min(512),
                        time_limit: seconds,
                        primal_tol: self.config.primal_tol.min(1e-9),
                        use_perturbation: false,
                        dual_objective_limit: None,
                        ..self.config.clone()
                    });
                    let mut data = d;
                    let fix = repair.solve_with_factors(&mut data, r.basis.clone(), &mut Some(lu));
                    r.iterations += fix.iterations;
                    r.timing.accumulate(&fix.timing);
                    if fix.status == SimplexStatus::Optimal
                        && let Some(verified) = crate::session::check_solution(p, &fix.x, &fix.y)
                        && verified.satisfies(&self.config)
                    {
                        r.objective = verified.objective;
                        r.x = fix.x;
                        r.y = fix.y;
                        r.basis = fix.basis;
                        r.status = SimplexStatus::Optimal;
                    } else if fix.status == SimplexStatus::TimeLimit {
                        r.status = SimplexStatus::TimeLimit;
                    }
                    return;
                }
                if check.primal > 1e-6
                    || k >= max_polish
                    || r.iterations >= self.config.max_iterations
                {
                    return;
                }
                let metric = check.dual.max(check.infinite_bound_violation) + check.relative_gap;
                if metric < best_gap * (1. - 1e-6) {
                    best_gap = metric;
                    stale_checks = 0;
                } else {
                    stale_checks += 1;
                    if stale_checks >= 8 && k >= 512 {
                        return;
                    }
                }
                ws.sync_work_dual(&d, &r.basis, &r.y);
                ws.primal.reset();
                need_full_check = false;
            }
            r.iterations += 1;
            r.timing.cleanup_iterations += 1;
            match self.primal_pivot(
                &d,
                &mut r.basis,
                &lu,
                &mut x,
                &mut xb,
                &mut r.y,
                &mut ws,
                &mut r.timing,
            ) {
                PrimalPivotResult::BoundFlip => {}
                PrimalPivotResult::BasisExchange {
                    entering,
                    leaving,
                    leave_pos,
                    leave_status,
                    d_entering,
                    pivot_elem,
                } => {
                    lu.btran_indexed_clean(
                        &[leave_pos],
                        &[1.0],
                        &mut ws.pivot_row_dense,
                        &mut ws.hyper,
                        &mut ws.pivot_row_idx,
                    );
                    let theta_dual = d_entering / pivot_elem;
                    if theta_dual.abs() > SINGULAR_TOL {
                        for &i in &ws.pivot_row_idx {
                            r.y[i] += theta_dual * ws.pivot_row_dense[i];
                        }
                        let _ = ws.price(&d, &nonbasic);
                        ws.update_work_dual(&d, theta_dual, entering, leaving);
                        if ws.primal.valid {
                            if ws.dense_price {
                                ws.primal.reset();
                            } else {
                                for &j in &ws.touched {
                                    ws.primal.touch(j);
                                }
                            }
                        }
                    } else if ws.ratio.work_dual_valid {
                        ws.ratio.work_dual[entering] = 0.0;
                        ws.ratio.work_dual[leaving] = 0.0;
                    }
                    ws.primal.touch(entering);
                    ws.primal.touch(leaving);
                    nonbasic.remove(entering);
                    if leave_status == VarStatus::Fixed {
                        nonbasic.remove(leaving);
                    } else {
                        nonbasic.add(leaving);
                    }
                    if !lu.update_positions(
                        &ws.pivot_col,
                        leave_pos,
                        ws.pivot_col_idx.iter().copied(),
                    ) || lu.needs_refactorize(100)
                    {
                        let Some(f) = self.factorize_basis(&d, &r.basis) else {
                            return;
                        };
                        lu = f;
                        need_full_check = true;
                    }
                }
                PrimalPivotResult::Optimal => {
                    if !need_full_check {
                        need_full_check = true;
                    } else {
                        return;
                    }
                }
                _ => return,
            }
        }
    }

    /// Solve from raw CSC data (compatible with old simplex API).
    pub fn solve(
        &self,
        num_rows: usize,
        num_cols: usize,
        a_col_ptrs: &[usize],
        a_row_indices: &[usize],
        a_values: &[f64],
        cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
    ) -> SimplexResult {
        let data = SimplexData::from_raw(
            num_rows,
            num_cols,
            a_col_ptrs,
            a_row_indices,
            a_values,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
        );
        let (basis, crash_row_map) = if self.config.use_crash {
            let cr = crash::triangular_crash(&data);
            (cr.basis, Some(cr.row_of_pos))
        } else {
            (crash::slack_basis(&data), None)
        };
        self.solve_with_data(data, basis, crash_row_map)
    }

    /// Solve with warm start from a previous basis.
    pub fn solve_warm(
        &self,
        num_rows: usize,
        num_cols: usize,
        a_col_ptrs: &[usize],
        a_row_indices: &[usize],
        a_values: &[f64],
        cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
        warm_basis: &SimplexBasis,
    ) -> SimplexResult {
        let data = SimplexData::from_raw(
            num_rows,
            num_cols,
            a_col_ptrs,
            a_row_indices,
            a_values,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
        );
        let basis = self.validate_warm_basis(&data, warm_basis);
        self.solve_with_data(data, basis, None)
    }

    /// Validate and possibly repair a warm basis for changed bounds.
    pub(crate) fn validate_warm_basis(
        &self,
        data: &SimplexData,
        warm: &SimplexBasis,
    ) -> SimplexBasis {
        if warm.var_status.len() != data.num_total || warm.basic_vars.len() != data.num_rows {
            warn!("Warm basis dimensions mismatch, falling back to crash basis");
            return if self.config.use_crash {
                crash::triangular_crash(data).basis
            } else {
                crash::slack_basis(data)
            };
        }

        let mut basis = warm.clone();
        basis.rebuild_index();

        // Ensure nonbasic variables respect their bounds
        for j in 0..data.num_total {
            basis.var_status[j] = basis.var_status[j].with_bounds(data.lower[j], data.upper[j]);
        }

        basis
    }

    /// Core solve routine.
    pub(crate) fn solve_with_data(
        &self,
        mut data: SimplexData,
        basis: SimplexBasis,
        _crash_row_map: Option<Vec<usize>>,
    ) -> SimplexResult {
        self.solve_with_factors(&mut data, basis, &mut None)
    }

    /// Only sessions holding this exact unscaled matrix and basis may carry
    /// factors across solves. A failed or interrupted repair discards them.
    pub(crate) fn solve_with_factors(
        &self,
        data: &mut SimplexData,
        basis: SimplexBasis,
        factors: &mut Option<crate::lu::SparseLU>,
    ) -> SimplexResult {
        self.repair_with_factors(data, basis, factors, RepairStart::Dual)
    }

    /// A session may supply values for this exact basis after checking all
    /// bounds and row activities, including the logical columns.
    pub(crate) fn repair_with_factors(
        &self,
        data: &mut SimplexData,
        basis: SimplexBasis,
        factors: &mut Option<crate::lu::SparseLU>,
        seed: RepairStart,
    ) -> SimplexResult {
        self.repair_cached(data, basis, factors, seed, &mut None)
    }

    pub(crate) fn repair_cached(
        &self,
        data: &mut SimplexData,
        basis: SimplexBasis,
        factors: &mut Option<crate::lu::SparseLU>,
        seed: RepairStart,
        cache: &mut Option<Box<SolveWorkspace>>,
    ) -> SimplexResult {
        let deadline = Duration::try_from_secs_f64(self.config.time_limit)
            .ok()
            .and_then(|d| Instant::now().checked_add(d));
        let mut result = markowitz::with_deadline(deadline, || {
            self.repair_cached_inner(data, basis, factors, seed, cache)
        });
        if result.status == SimplexStatus::NumericalError
            && deadline.is_some_and(|t| Instant::now() >= t)
        {
            result.status = SimplexStatus::TimeLimit;
        }
        result
    }

    fn repair_cached_inner(
        &self,
        mut data: &mut SimplexData,
        mut basis: SimplexBasis,
        factors: &mut Option<crate::lu::SparseLU>,
        seed: RepairStart,
        cache: &mut Option<Box<SolveWorkspace>>,
    ) -> SimplexResult {
        let start = Instant::now();
        let m = data.num_rows;
        let n_total = data.num_total;
        let mut timing = SimplexTiming::default();
        if self.config.time_limit <= 0. || xepa_core::execution::cancelled() {
            return SimplexResult {
                x: vec![0.; data.num_cols],
                y: vec![0.; m],
                basis,
                iterations: 0,
                status: SimplexStatus::TimeLimit,
                objective: f64::NAN,
                solve_time: start.elapsed(),
                timing,
            };
        }
        let mut max_ft_updates = if m > LARGE_PROBLEM_ROWS {
            self.config.max_ft_updates.max(LARGE_PROBLEM_MIN_FT)
        } else if m <= SMALL_PROBLEM_ROWS {
            // Small problems: refactorize more often for better accuracy
            self.config.max_ft_updates.min(SMALL_PROBLEM_MAX_FT)
        } else {
            self.config.max_ft_updates
        };

        if m == 0 {
            let mut x = vec![0.; data.num_cols];
            let mut status = SimplexStatus::Optimal;
            for (j, v) in x.iter_mut().enumerate() {
                let (lo, hi, c) = (data.lower[j], data.upper[j], data.cost[j]);
                if lo > hi {
                    status = SimplexStatus::Infeasible;
                    break;
                }
                *v = if c > 0. {
                    lo
                } else if c < 0. {
                    hi
                } else {
                    0.0_f64.clamp(lo, hi)
                };
                if !v.is_finite() {
                    status = SimplexStatus::Unbounded;
                }
                basis.var_status[j] = if lo == hi {
                    VarStatus::Fixed
                } else if *v == lo {
                    VarStatus::AtLower
                } else if *v == hi {
                    VarStatus::AtUpper
                } else {
                    VarStatus::FreeNonbasic
                };
            }
            let objective = if status == SimplexStatus::Optimal {
                self.compute_objective(&data, &x)
            } else if status == SimplexStatus::Unbounded {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            return SimplexResult {
                x,
                y: vec![],
                objective,
                status,
                iterations: 0,
                basis,
                solve_time: start.elapsed(),
                timing,
            };
        }

        let mut ws = match cache.take() {
            Some(mut saved) if saved.rhs.len() == m && saved.ratio.alpha.len() == n_total => {
                saved.reset();
                *saved
            }
            _ => SolveWorkspace::new(m),
        };
        if factors.is_some() && self.config.pricing != PricingStrategy::Devex {
            ws.prepare_rows(data);
        } else {
            ws.pricing_rows = None;
        }
        ws.ratio.init_alpha(data.num_total);

        // Factorize the initial basis (with singularity repair for crash bases)
        let factor_t0 = Instant::now();
        let reused = factors.is_some();
        let mut lu = match factors
            .take()
            .or_else(|| self.factorize_basis_with_repair(&data, &mut basis))
        {
            Some(lu) => lu,
            None => {
                return SimplexResult {
                    x: vec![0.0; data.num_cols],
                    y: vec![0.0; m],
                    objective: 0.0,
                    status: SimplexStatus::NumericalError,
                    iterations: 0,
                    basis,
                    solve_time: start.elapsed(),
                    timing,
                };
            }
        };
        timing.factorization += factor_t0.elapsed();
        timing.refactorize_count += usize::from(!reused);
        let use_forrest = match std::env::var("XEPA_SIMPLEX_FT").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => m >= 2_000 && m <= 200_000 && lu.initial_nnz <= 10 * m,
        };
        if use_forrest {
            lu.enable_forrest();
        }

        // Large sparse models can retain steepest-edge pricing. Measure
        // actual cross terms and start a fresh Devex framework only on
        // sustained density. Keep an independent sparse RHS across pivots.
        let pricing_strategy = self.config.pricing;
        let track_edges =
            pricing_strategy == PricingStrategy::DualSteepestEdge && m > DSE_REFRESH_THRESHOLD;
        let mut density = pricing::EdgeDensity::default();
        let mut cross = if track_edges { vec![0.; m] } else { Vec::new() };
        let mut cross_idx = Vec::new();
        let use_bfrt = self.config.use_bfrt;
        let mut pricing = ws
            .pricing
            .take()
            .filter(|p| p.strategy == pricing_strategy)
            .unwrap_or_else(|| DualPricing::new(pricing_strategy, m));
        if pricing_strategy == PricingStrategy::DualSteepestEdge && lu.dse.len() == m {
            pricing.weights = std::mem::take(&mut lu.dse);
        } else {
            pricing.reset_weights(m);
        }
        if pricing_strategy == PricingStrategy::Devex {
            pricing.initialise_devex_framework(&basis, data.num_total);
        }

        // --- Dual feasibility initialization ---
        // Compute duals FIRST (they depend only on B and c_B, not nonbasic values).
        // Then choose each nonbasic variable's bound based on its reduced cost sign.
        // This is the standard approach: d_j >= 0 → AtLower, d_j < 0 → AtUpper.
        // Auxiliary intervals handle any residual sign violations.
        // A warm child normally needs just a few pivots. Perturb only
        // if those pivots fail to make progress on the true objective.
        let child = reused && matches!(&seed, RepairStart::Node(_));
        let mut delta = match &seed {
            RepairStart::Node(Some(point)) if reused && !self.config.use_perturbation => point
                .update(
                    data,
                    &basis,
                    &lu,
                    self.config.dual_tol,
                    &mut ws,
                    &mut timing,
                )
                .map(|x| (point.clone(), x)),
            _ => None,
        };
        let mut y = if let Some((point, _)) = &delta {
            point.y.clone()
        } else {
            let mut y = vec![0.; m];
            self.compute_duals(data, &basis, &lu, &mut y, &mut ws.c_b);
            y
        };

        let mut nonbasic = NonbasicSet::new(n_total);
        let mut x_b = vec![0.; m];
        // Switching a boxed nonbasic to its opposite bound to make the
        // price sign feasible can destroy a valid warm primal basis.
        // Start primal simplex directly if we still have that point.
        let mut feasibility_cost = None;
        let (mut x_values, mut unfixed) = if let Some((_, x)) = &mut delta {
            for (v, &j) in x_b.iter_mut().zip(&basis.basic_vars) {
                *v = x[j];
            }
            (std::mem::take(x), 0)
        } else if let RepairStart::Primal(x) = seed {
            debug_assert!(reused && !self.config.use_perturbation);
            debug_assert_eq!(x.len(), n_total);
            for (v, &j) in x_b.iter_mut().zip(&basis.basic_vars) {
                *v = x[j];
            }
            (x, 0)
        } else {
            let mut x = vec![0.; n_total];
            let unfixed = if matches!(seed, RepairStart::Crossover) {
                debug_assert!(reused && !self.config.use_perturbation);
                feasibility_cost = crate::phase1::project_costs(data, &basis, &y, &mut x);
                0
            } else {
                self.initialize_dual_feasibility(data, &mut basis, &y, &mut x, &mut ws.col_buf)
            };
            self.recompute_and_sync_basic_values(data, &basis, &lu, &mut x, &mut x_b, &mut ws);
            (x, unfixed)
        };
        nonbasic.rebuild(&basis);

        // Quality gate: if the crash basis produces extreme values, it is
        // ill-conditioned and will cause cycling.  Fall back to the all-slack
        // (identity) basis which always has perfect conditioning.
        let max_xb = x_b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_y = y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_xb > 1e12 || max_y > 1e12 {
            delta = None;
            debug!(
                max_xb,
                max_y, "Crash basis ill-conditioned; falling back to slack basis"
            );
            if let Some(cost) = feasibility_cost.take() {
                data.cost = cost;
            }
            basis = crate::crash::slack_basis(&data);
            lu = match self.factorize_basis_with_repair(&data, &mut basis) {
                Some(lu) => lu,
                None => {
                    return SimplexResult {
                        x: vec![0.0; data.num_cols],
                        y: vec![0.0; m],
                        objective: 0.0,
                        status: SimplexStatus::NumericalError,
                        iterations: 0,
                        basis,
                        solve_time: start.elapsed(),
                        timing,
                    };
                }
            };
            y.fill(0.0);
            self.compute_duals(&data, &basis, &lu, &mut y, &mut ws.c_b);
            x_values.fill(0.0);
            nonbasic = NonbasicSet::new(n_total);
            unfixed = self.initialize_dual_feasibility(
                &data,
                &mut basis,
                &y,
                &mut x_values,
                &mut ws.col_buf,
            );
            nonbasic.rebuild(&basis);
            self.recompute_and_sync_basic_values(
                &data,
                &basis,
                &lu,
                &mut x_values,
                &mut x_b,
                &mut ws,
            );
        }

        // Keep an exact copy for session reuse. Subtracting a rounded
        // perturbation cannot in general recover the original coefficients.
        let mut original_cost = self.config.use_perturbation.then(|| data.cost.clone());
        let mut phase_one = (unfixed > 0).then(|| crate::phase1::OriginalBounds::install(data));
        let mut phase_repairs = 0;
        if phase_one.is_some() {
            // Phase I changes the domains of logical columns too.
            ws.pricing_rows = None;
            self.initialize_dual_feasibility(data, &mut basis, &y, &mut x_values, &mut ws.col_buf);
            nonbasic.rebuild(&basis);
            self.recompute_and_sync_basic_values(
                data,
                &basis,
                &lu,
                &mut x_values,
                &mut x_b,
                &mut ws,
            );
        }
        let mut perturbation_vec = (self.config.use_perturbation && phase_one.is_none())
            .then(|| perturbation::apply_directed_perturbation(data, &basis, PERTURBATION_SCALE));
        pricing.rebuild_infeasible_list(data, &basis, &x_b, self.config.primal_tol);

        // Synchronize reduced costs
        if let Some((point, _)) = delta {
            ws.ratio.work_dual.clone_from(&point.reduced);
            for &j in &basis.basic_vars {
                ws.ratio.work_dual[j] = 0.;
            }
            ws.ratio.work_dual_valid = true;
        } else {
            ws.sync_work_dual(data, &basis, &y);
        }

        // EXPAND anti-degeneracy: per-variable cost shifts applied on degenerate
        // dual pivots (theta_dual ≈ 0). Matches HiGHS shiftCost/shiftBack.
        // cost_shift[j] tracks shift added to data.cost[j] so we can remove it.
        let mut cost_shift = vec![0.0_f64; n_total];

        let mut status = SimplexStatus::IterationLimit;
        let mut iterations = 0;
        let mut infeasible_retry_count = 0usize;
        let mut infeasible_cert_attempts = 0usize;
        let mut stall_streak = 0usize;
        let mut dual_stall_streak = 0usize;
        let mut successful_pivots = 0usize;
        let mut no_entering_retries = 0usize;
        let mut tiny_pivot_retries = 0usize;
        let mut cleanup_reperturb_count = 0usize;
        let mut cleanup_start = None;
        let mut anti_cycle_mode = false;
        let mut anti_cycle_remaining = 0usize;
        let mut basis_seen: HashMap<u64, usize> = HashMap::new();
        let stall_limit = if child {
            32
        } else if m > 100_000 {
            96usize
        } else {
            64usize
        };
        let cycle_check_period = 64usize;
        let cycle_trigger_min_gap = 2usize;
        let anti_cycle_window = if m <= 2000 { 20_000usize } else { 5_000usize };
        let degenerate_theta_tol =
            (self.config.primal_tol * DEGENERATE_THETA_MULTIPLIER).max(DEGENERATE_THETA_FLOOR);
        let progress_window = if m > 3000 {
            usize::MAX
        } else if m > 1200 {
            6000usize
        } else if m > 500 {
            2500usize
        } else {
            usize::MAX
        };
        let mut best_leave_infeas = f64::INFINITY;
        let mut no_progress_iters = 0usize;
        // Infeasibility stagnation detector: after refactorization gives exact
        // x_b, track whether total primal infeasibility is decreasing.
        let infeas_stagnation_limit = (3 * m).max(500).min(50_000);
        let mut best_sum_infeas = f64::INFINITY;
        let mut infeas_stagnation_iters = 0usize;
        let mut life =
            refactor::Lifetime::new(max_ft_updates, (!reused).then_some(timing.factorization));
        let mut batch = pami::Batch::new(data);
        let mut last_dse_recompute_iter = 0usize;

        // Main dual simplex loop
        for iter in 0..self.config.max_iterations {
            iterations = iter + 1;

            // A single dense refactor can cost hundreds of milliseconds.
            // Keep batched clock reads only for small, cheap pivots.
            if (iter & 31 == 0 && xepa_core::execution::cancelled())
                || self.config.time_limit.is_finite()
                    && (m >= 1024 || (iter & 31) == 0 || lu.needs_refactorize(max_ft_updates))
                    && start.elapsed().as_secs_f64() >= self.config.time_limit
            {
                status = SimplexStatus::TimeLimit;
                break;
            }

            // A heavily restricted child can cross its cutoff well
            // before the next refactorization. The caller must verify
            // returned prices against the original node bounds.
            if iter % 16 == 15
                && ws.pricing_rows.is_some()
                && let Some(limit) = self.config.dual_objective_limit
                && phase_one.is_none()
                && feasibility_cost.is_none()
                && perturbation_vec.is_none()
                && self.compute_objective(&data, &x_values) > limit
                && cost_shift.iter().all(|&s| s == 0.)
                && pricing::check_dual_feasibility_with_buffer(
                    &data,
                    &basis,
                    &y,
                    self.config.dual_tol,
                    &mut ws.col_buf,
                )
            {
                status = SimplexStatus::DualObjectiveLimit;
                break;
            }

            if iter % cycle_check_period == 0 {
                let sig = Self::basis_signature(&basis);
                if let Some(prev_iter) = basis_seen.insert(sig, iter) {
                    let gap = iter.saturating_sub(prev_iter);
                    if gap >= cycle_trigger_min_gap && !anti_cycle_mode {
                        anti_cycle_mode = true;
                        anti_cycle_remaining = anti_cycle_window;
                        lu.ft_update_count = max_ft_updates;
                        timing.anti_cycle_count += 1;
                        pricing.reset_weights(m);
                        warn!(
                            iter,
                            gap, "Detected repeated basis signature; enabling anti-cycle fallback"
                        );
                    }
                }
            }

            if anti_cycle_mode {
                if anti_cycle_remaining == 0 {
                    anti_cycle_mode = false;
                    basis_seen.clear();
                } else {
                    anti_cycle_remaining -= 1;
                }
            }

            // Check if refactorization is needed
            if lu.needs_refactorize(max_ft_updates) {
                if let Some(b) = &mut batch {
                    b.clear();
                }
                if lu.excess_fill() {
                    timing.fill_refactors += 1;
                }
                let factor_t0 = Instant::now();
                match self
                    .factorize_basis_with_history(&data, &basis, Some(&lu.pivot_history))
                    .or_else(|| self.factorize_basis_with_repair(&data, &mut basis))
                {
                    Some(mut new_lu) => {
                        new_lu.recycle_from(&mut lu);
                        if use_forrest {
                            new_lu.enable_forrest();
                        }
                        let t_fact_done = Instant::now();
                        lu = new_lu;
                        // Recompute x_B and duals after refactorization
                        self.recompute_and_sync_basic_values(
                            &data,
                            &basis,
                            &lu,
                            &mut x_values,
                            &mut x_b,
                            &mut ws,
                        );
                        self.compute_duals(&data, &basis, &lu, &mut y, &mut ws.c_b);
                        ws.sync_work_dual(&data, &basis, &y);
                        if let Some(limit) = self.config.dual_objective_limit {
                            if phase_one.is_none()
                                && feasibility_cost.is_none()
                                && perturbation_vec.is_none()
                                && cost_shift.iter().all(|&s| s == 0.0)
                            {
                                let cur_obj = self.compute_objective(&data, &x_values);
                                if cur_obj > limit
                                    && pricing::check_dual_feasibility_with_buffer(
                                        &data,
                                        &basis,
                                        &y,
                                        self.config.dual_tol,
                                        &mut ws.col_buf,
                                    )
                                {
                                    status = SimplexStatus::DualObjectiveLimit;
                                    break;
                                }
                            }
                        }
                        let t_xb_done = Instant::now();
                        // Recompute exact DSE weights only if enough iterations have
                        // passed since the last recomputation. This avoids the O(m²)
                        // cost on forced refactorizations (which happen frequently
                        // during numerical recovery) while maintaining weight accuracy
                        // at regular intervals.
                        if m <= DSE_REFRESH_THRESHOLD
                            && iter.saturating_sub(last_dse_recompute_iter) >= 20 * max_ft_updates
                        {
                            pricing.compute_exact_weights(m, |rhs, result| {
                                lu.btran(rhs, result);
                            });
                            last_dse_recompute_iter = iter;
                        }
                        let t_dse_done = Instant::now();
                        timing.dse_recompute += t_dse_done.duration_since(t_xb_done);
                        if let Some(stats) = &mut life {
                            max_ft_updates = stats.restart(t_xb_done.duration_since(factor_t0));
                        }
                        timing.pure_factorize += t_fact_done.duration_since(factor_t0);
                        timing.post_factorize += t_xb_done.duration_since(t_fact_done);
                        pricing.rebuild_infeasible_list(
                            &data,
                            &basis,
                            &x_b,
                            self.config.primal_tol,
                        );
                        nonbasic.rebuild(&basis);

                        // Infeasibility stagnation check (exact x_b from refactorization)
                        let sum_infeas = Self::sum_primal_infeasibility(&data, &basis, &x_b);
                        if sum_infeas < best_sum_infeas * INFEAS_PROGRESS_RATIO {
                            best_sum_infeas = sum_infeas;
                            infeas_stagnation_iters = 0;
                        } else {
                            infeas_stagnation_iters += max_ft_updates;
                            if sum_infeas > 1e-10
                                && infeas_stagnation_iters >= infeas_stagnation_limit
                            {
                                let dual_ok = pricing::check_dual_feasibility_with_buffer(
                                    &data,
                                    &basis,
                                    &y,
                                    self.config.dual_tol,
                                    &mut ws.col_buf,
                                );
                                // Stop on stagnation. A separate box check below must
                                // validate infeasibility after restoring artificial bounds.
                                let stalled = dual_ok && sum_infeas < 1.0;
                                if stalled || infeas_stagnation_iters >= 3 * infeas_stagnation_limit
                                {
                                    status = SimplexStatus::Infeasible;
                                    debug!(
                                        iter,
                                        sum_infeas,
                                        dual_ok,
                                        "Infeasibility stagnation, checking certificate"
                                    );
                                    break;
                                } else {
                                    // Not dual feasible — reinitialize and keep trying.
                                    // Keep infeas_stagnation_iters growing to eventually
                                    // declare infeasible even without dual_ok.
                                    self.initialize_dual_feasibility(
                                        &data,
                                        &mut basis,
                                        &y,
                                        &mut x_values,
                                        &mut ws.col_buf,
                                    );
                                    nonbasic.rebuild(&basis);
                                    self.recompute_and_sync_basic_values(
                                        &data,
                                        &basis,
                                        &lu,
                                        &mut x_values,
                                        &mut x_b,
                                        &mut ws,
                                    );
                                    pricing.rebuild_infeasible_list(
                                        &data,
                                        &basis,
                                        &x_b,
                                        self.config.primal_tol,
                                    );
                                    best_sum_infeas =
                                        Self::sum_primal_infeasibility(&data, &basis, &x_b);
                                    // Do NOT reset infeas_stagnation_iters — if we've been
                                    // stagnating for a long time without dual feasibility,
                                    // we should eventually give up
                                }
                            }
                        }
                    }
                    None => {
                        status = SimplexStatus::NumericalError;
                        warn!(iter, "Refactorization failed: singular basis");
                        break;
                    }
                }
                timing.factorization += factor_t0.elapsed();
                timing.refactorize_count += 1;

                // Positive edge: recompute compatible set after refactorization if due
                if pricing.pe_needs_recompute() {
                    pricing.recompute_compatible_rows(
                        &data,
                        &basis,
                        &y,
                        self.config.dual_tol,
                        |rhs, result| lu.ftran(rhs, result),
                    );
                }
            }

            // === Step 1: PRICING — Find leaving variable ===
            let pricing_t0 = Instant::now();
            let mut leaving_info = if anti_cycle_mode {
                Self::find_leaving_bland(&data, &basis, &x_b, self.config.primal_tol)
            } else {
                pricing.find_leaving(&data, &basis, &x_b, self.config.primal_tol)
            };
            if let Some(b) = &mut batch {
                if let Some((first, _, _)) = leaving_info
                    && !anti_cycle_mode
                    && pricing.strategy == PricingStrategy::DualSteepestEdge
                    && ws.ratio.work_dual_valid
                    && b.active(pricing_t0)
                {
                    if let Some(selected) = b.choose(
                        first,
                        pami::Major {
                            d: data,
                            b: &basis,
                            lu: &lu,
                            nb: &nonbasic,
                            y: &y,
                            xb: &x_b,
                            config: &self.config,
                            dual: &ws.ratio.work_dual,
                            pricing: &pricing,
                        },
                    ) {
                        leaving_info = Some(selected);
                        timing.major_iterations += usize::from(b.first());
                    }
                } else {
                    b.clear();
                }
            }
            timing.pricing += pricing_t0.elapsed();

            if leaving_info.is_none() {
                // A Harris pivot may leave a small sign error. Reprice
                // the artificial intervals before interpreting the result.
                if phase_one.is_some() {
                    self.compute_duals(data, &basis, &lu, &mut y, &mut ws.c_b);
                    if !pricing::check_dual_feasibility_with_buffer(
                        data,
                        &basis,
                        &y,
                        self.config.dual_tol,
                        &mut ws.col_buf,
                    ) && phase_repairs < 8
                    {
                        phase_repairs += 1;
                        self.initialize_dual_feasibility(
                            data,
                            &mut basis,
                            &y,
                            &mut x_values,
                            &mut ws.col_buf,
                        );
                        nonbasic.rebuild(&basis);
                        self.recompute_and_sync_basic_values(
                            data,
                            &basis,
                            &lu,
                            &mut x_values,
                            &mut x_b,
                            &mut ws,
                        );
                        ws.sync_work_dual(data, &basis, &y);
                        pricing.rebuild_infeasible_list(data, &basis, &x_b, self.config.primal_tol);
                        continue;
                    }
                }
                if let Some(bounds) = phase_one.take() {
                    bounds.restore(data);
                    timing.phase_one_iterations = iterations;
                    cost_shift.fill(0.);
                    if let Some(c) = &original_cost {
                        data.cost.copy_from_slice(c);
                    }
                    perturbation_vec = None;
                    self.compute_duals(data, &basis, &lu, &mut y, &mut ws.c_b);
                    let violations = self.initialize_dual_feasibility(
                        data,
                        &mut basis,
                        &y,
                        &mut x_values,
                        &mut ws.col_buf,
                    );
                    if self.config.verbose {
                        eprintln!(
                            "Dual phase I ended after {iterations} iterations with {violations} sign violations and {phase_repairs} repairs"
                        );
                    }
                    if violations > 0 {
                        // A recession direction alone does not distinguish
                        // infeasibility from unboundedness. Establish a primal
                        // feasible basis with a zero objective first.
                        feasibility_cost =
                            Some(std::mem::replace(&mut data.cost, vec![0.; n_total]));
                        y.fill(0.);
                    } else if self.config.use_perturbation {
                        perturbation_vec = Some(perturbation::apply_directed_perturbation(
                            data,
                            &basis,
                            PERTURBATION_SCALE,
                        ));
                    }
                    nonbasic.rebuild(&basis);
                    self.recompute_and_sync_basic_values(
                        data,
                        &basis,
                        &lu,
                        &mut x_values,
                        &mut x_b,
                        &mut ws,
                    );
                    ws.sync_work_dual(data, &basis, &y);
                    pricing.rebuild_infeasible_list(data, &basis, &x_b, self.config.primal_tol);
                    basis_seen.clear();
                    infeasible_cert_attempts = 0;
                    continue;
                }
                if let Some(cost) = feasibility_cost.take() {
                    data.cost = cost;
                    cost_shift.fill(0.);
                    perturbation_vec = None;
                    self.compute_duals(data, &basis, &lu, &mut y, &mut ws.c_b);
                    ws.sync_work_dual(data, &basis, &y);
                    // Keep the feasible primal point for primal simplex.
                    cleanup_reperturb_count = 1;
                }

                // Check dual feasibility
                let pricing_t0 = Instant::now();
                // A current violation proves infeasibility of these prices.
                // Always scan the full model before declaring feasibility.
                // The best two candidates can belong to the same pivot
                // row. Recheck a column outside the changed blocks instead.
                let known_violation = ws.primal.valid
                    && ws
                        .primal
                        .blocks
                        .iter()
                        .filter(|b| !b.dirty)
                        .filter_map(|b| b.best.ranked().first())
                        .any(|&(j, _)| {
                            let dj = data.reduced_cost_from_dual(j, &y);
                            match basis.var_status[j] {
                                VarStatus::AtLower => dj < -self.config.dual_tol,
                                VarStatus::AtUpper => dj > self.config.dual_tol,
                                VarStatus::FreeNonbasic => dj.abs() > self.config.dual_tol,
                                _ => false,
                            }
                        });
                let dual_feasible = !known_violation
                    && pricing::check_dual_feasibility_with_buffer(
                        &data,
                        &basis,
                        &y,
                        self.config.dual_tol,
                        &mut ws.col_buf,
                    );
                timing.pricing += pricing_t0.elapsed();
                if dual_feasible && perturbation_vec.is_none() {
                    status = SimplexStatus::Optimal;
                    debug!(iter, "Dual simplex converged to optimal");
                    break;
                }

                // Perturbation cleanup: strip perturbation and EXPAND shifts,
                // recompute duals, reinitialize dual feasibility, and continue
                // dual simplex. Reinitializing places nonbasics at correct bounds
                // for unperturbed costs, which may introduce primal infeasibilities
                // that the dual simplex resolves efficiently (much faster than
                // doing thousands of individual primal pivots).
                if perturbation_vec.is_some() {
                    // Strip EXPAND shifts alongside perturbation
                    for j in 0..n_total {
                        if cost_shift[j].abs() > 0.0 {
                            data.cost[j] -= cost_shift[j];
                            cost_shift[j] = 0.0;
                        }
                    }
                    cleanup_start.get_or_insert(iterations);
                    perturbation_vec = None;
                    data.cost.copy_from_slice(original_cost.as_ref().unwrap());
                    debug!(
                        iter,
                        "Perturbation cleanup: stripping perturbation at primal feasibility"
                    );

                    // Refactorize + recompute duals with unperturbed costs
                    let factor_t0 = Instant::now();
                    if let Some(new_lu) = self.factorize_basis_with_repair(&data, &mut basis) {
                        lu = new_lu;
                    }
                    timing.factorization += factor_t0.elapsed();
                    timing.refactorize_count += 1;
                    self.compute_duals(&data, &basis, &lu, &mut y, &mut ws.c_b);
                    ws.sync_work_dual(&data, &basis, &y);
                    self.recompute_and_sync_basic_values(
                        data,
                        &basis,
                        &lu,
                        &mut x_values,
                        &mut x_b,
                        &mut ws,
                    );
                    pricing.rebuild_infeasible_list(data, &basis, &x_b, self.config.primal_tol);
                    if pricing
                        .find_leaving(data, &basis, &x_b, self.config.primal_tol)
                        .is_some()
                    {
                        continue;
                    }

                    // Check if now optimal with unperturbed costs
                    let dual_ok_now = pricing::check_dual_feasibility_with_buffer(
                        &data,
                        &basis,
                        &y,
                        self.config.dual_tol,
                        &mut ws.col_buf,
                    );
                    if dual_ok_now {
                        status = SimplexStatus::Optimal;
                        debug!(iter, "Optimal after perturbation cleanup");
                        break;
                    }

                    // Reinitialize dual feasibility with unperturbed costs.
                    // This moves nonbasics to correct bounds, creating primal
                    // infeasibilities that dual simplex resolves efficiently.
                    self.initialize_dual_feasibility(
                        &data,
                        &mut basis,
                        &y,
                        &mut x_values,
                        &mut ws.col_buf,
                    );
                    nonbasic.rebuild(&basis);
                    self.recompute_and_sync_basic_values(
                        &data,
                        &basis,
                        &lu,
                        &mut x_values,
                        &mut x_b,
                        &mut ws,
                    );
                    pricing.rebuild_infeasible_list(&data, &basis, &x_b, self.config.primal_tol);
                    continue;
                }

                // Primal feasible but dual infeasible with no perturbation.
                // Re-apply a smaller perturbation to let dual simplex break
                // the degeneracy. Only do this once; after the second cleanup
                // strip we fall through to primal pivots.
                if self.config.use_perturbation && cleanup_reperturb_count < 1 {
                    cleanup_reperturb_count += 1;
                    perturbation_vec = Some(perturbation::apply_directed_perturbation(
                        &mut data,
                        &basis,
                        PERTURBATION_RE_SCALE,
                    ));
                    // Reinitialize for the new perturbation
                    self.initialize_dual_feasibility(
                        &data,
                        &mut basis,
                        &y,
                        &mut x_values,
                        &mut ws.col_buf,
                    );
                    nonbasic.rebuild(&basis);
                    self.recompute_and_sync_basic_values(
                        &data,
                        &basis,
                        &lu,
                        &mut x_values,
                        &mut x_b,
                        &mut ws,
                    );
                    ws.sync_work_dual(&data, &basis, &y);
                    pricing.rebuild_infeasible_list(&data, &basis, &x_b, self.config.primal_tol);
                    debug!(iter, "Re-applying smaller perturbation for cleanup");
                    continue;
                }

                // Primal feasible but dual infeasible — need primal pivots
                // Do one primal simplex iteration
                match self.primal_pivot(
                    &data,
                    &mut basis,
                    &lu,
                    &mut x_values,
                    &mut x_b,
                    &mut y,
                    &mut ws,
                    &mut timing,
                ) {
                    PrimalPivotResult::BoundFlip => {
                        timing.no_entering_count += 1;
                        pricing.refresh_rows(
                            &data,
                            &basis,
                            &x_b,
                            self.config.primal_tol,
                            ws.pivot_col_idx.iter().copied(),
                        );
                        continue;
                    }
                    PrimalPivotResult::BasisExchange {
                        entering,
                        leaving,
                        leave_pos,
                        leave_status,
                        d_entering,
                        pivot_elem,
                    } => {
                        // Basis exchange: rank-1 hyper-sparse dual + work_dual update + FT update.
                        timing.no_entering_count += 1;
                        let update_t0 = Instant::now();
                        // Compute pivot row B_old^{-T} e_{leave_pos} BEFORE updating LU
                        lu.btran_indexed_clean(
                            &[leave_pos],
                            &[1.0],
                            &mut ws.pivot_row_dense,
                            &mut ws.hyper,
                            &mut ws.pivot_row_idx,
                        );
                        let theta_dual = d_entering / pivot_elem;
                        if theta_dual.abs() > SINGULAR_TOL {
                            for &i in &ws.pivot_row_idx {
                                y[i] += theta_dual * ws.pivot_row_dense[i];
                            }
                            let _ = ws.price(&data, &nonbasic);
                            ws.update_work_dual(&data, theta_dual, entering, leaving);
                            if ws.primal.valid {
                                if ws.dense_price {
                                    ws.primal.reset();
                                } else {
                                    for &j in &ws.touched {
                                        ws.primal.touch(j);
                                    }
                                }
                            }
                        } else if ws.ratio.work_dual_valid {
                            ws.ratio.work_dual[entering] = 0.0;
                            ws.ratio.work_dual[leaving] = 0.0;
                        }
                        ws.primal.touch(entering);
                        ws.primal.touch(leaving);
                        if !lu.update_entering(
                            &data,
                            entering,
                            leave_pos,
                            &ws.pivot_col,
                            &ws.pivot_col_idx,
                        ) {
                            lu.ft_update_count = max_ft_updates;
                        }
                        nonbasic.remove(entering);
                        if leave_status == VarStatus::Fixed {
                            nonbasic.remove(leaving);
                        } else {
                            nonbasic.add(leaving);
                        }
                        pricing.refresh_rows(
                            &data,
                            &basis,
                            &x_b,
                            self.config.primal_tol,
                            ws.pivot_col_idx.iter().copied(),
                        );
                        timing.update += update_t0.elapsed();
                        continue;
                    }
                    PrimalPivotResult::Optimal => {
                        status = SimplexStatus::Optimal;
                        break;
                    }
                    PrimalPivotResult::Unbounded => {
                        // All primal pivot candidates appeared unbounded.
                        // Before declaring the LP unbounded, try recovery:
                        // refactorize and reinitialize dual feasibility.
                        // This handles cases where LU drift or degenerate
                        // basis makes directions appear unbounded.
                        no_entering_retries += 1;
                        if no_entering_retries > 5 {
                            status = SimplexStatus::Unbounded;
                            break;
                        }
                        let factor_t0 = Instant::now();
                        match self.factorize_basis_with_repair(&data, &mut basis) {
                            Some(new_lu) => {
                                lu = new_lu;
                                self.recompute_and_sync_basic_values(
                                    &data,
                                    &basis,
                                    &lu,
                                    &mut x_values,
                                    &mut x_b,
                                    &mut ws,
                                );
                                self.compute_duals(&data, &basis, &lu, &mut y, &mut ws.c_b);
                                self.initialize_dual_feasibility(
                                    &data,
                                    &mut basis,
                                    &y,
                                    &mut x_values,
                                    &mut ws.col_buf,
                                );
                                nonbasic.rebuild(&basis);
                                self.recompute_and_sync_basic_values(
                                    &data,
                                    &basis,
                                    &lu,
                                    &mut x_values,
                                    &mut x_b,
                                    &mut ws,
                                );
                                // Both the factorization and the nonbasic sides changed.
                                ws.sync_work_dual(data, &basis, &y);
                                pricing.rebuild_infeasible_list(
                                    &data,
                                    &basis,
                                    &x_b,
                                    self.config.primal_tol,
                                );
                                pricing.reset_weights(m);
                            }
                            None => {
                                status = SimplexStatus::NumericalError;
                                break;
                            }
                        }
                        timing.factorization += factor_t0.elapsed();
                        timing.refactorize_count += 1;
                        continue;
                    }
                }
            }

            ws.primal.reset();
            let (leave_pos, leave_val, mut leave_to_lower) = leaving_info.unwrap();
            let leaving = basis.basic_vars[leave_pos];
            let leave_infeas = (leave_val - data.lower[leaving])
                .abs()
                .min((leave_val - data.upper[leaving]).abs());

            if self.config.verbose && iter % VERBOSE_LOG_INTERVAL == 0 {
                let obj = self.compute_objective(&data, &x_values);
                eprintln!(
                    "Iter {:6}: obj={:+.8e}  infeas={:.2e}  leaving={}  pivots={}  retry_no_enter={}  retry_tiny_pivot={}",
                    iter,
                    obj,
                    leave_infeas,
                    leaving,
                    successful_pivots,
                    no_entering_retries,
                    tiny_pivot_retries
                );
            }

            if leave_infeas < best_leave_infeas * LEAVE_PROGRESS_RATIO {
                best_leave_infeas = leave_infeas;
                no_progress_iters = 0;
            } else {
                no_progress_iters = no_progress_iters.saturating_add(1);
                if progress_window != usize::MAX
                    && no_progress_iters >= progress_window
                    && !anti_cycle_mode
                {
                    warn!(
                        iter,
                        infeas = leave_infeas,
                        "Progress stall detected; forcing global-pricing recovery"
                    );
                    no_progress_iters = 0;
                    anti_cycle_mode = true;
                    anti_cycle_remaining = anti_cycle_window.min(3000);
                    lu.ft_update_count = max_ft_updates;
                    timing.progress_stall_count += 1;
                    pricing.reset_weights(m);
                }
            }
            trace!(iter, leaving, leave_to_lower, "Dual simplex iteration");

            // === Step 2: BTRAN — Compute pivot row (hyper-sparse) ===
            let before = timing.btran + timing.ftran;
            let btran_t0 = Instant::now();
            let minor = batch.as_mut().is_some_and(|b| b.install(&mut ws));
            if minor {
                timing.minor_iterations += 1;
            } else {
                lu.btran_indexed_clean(
                    &[leave_pos],
                    &[1.0],
                    &mut ws.pivot_row_dense,
                    &mut ws.hyper,
                    &mut ws.pivot_row_idx,
                );
            }
            timing.btran += btran_t0.elapsed();

            // === Step 2.5: DSE weight validation ===
            // The BTRAN result gives us the exact DSE weight for free:
            //   computed_weight = ||B^{-T} e_p||^2 = ||pivot_row_dense||^2
            // If the incrementally updated weight is too small (< DSE_WEIGHT_VALIDATION_RATIO x computed),
            // the row looked more attractive than it really is. Correct the weight
            // and re-select the leaving variable. (HiGHS: acceptDualSteepestEdgeWeight)
            let row_norm_sq = if pricing.strategy == PricingStrategy::DualSteepestEdge {
                ws.pivot_row_idx
                    .iter()
                    .map(|&i| {
                        let v = ws.pivot_row_dense[i];
                        v * v
                    })
                    .sum::<f64>()
            } else {
                0.
            };
            if pricing.strategy == PricingStrategy::DualSteepestEdge && !anti_cycle_mode {
                let computed_weight = row_norm_sq.max(WEIGHT_MIN);
                let updated_weight = pricing.weights[leave_pos];
                if updated_weight < DSE_WEIGHT_VALIDATION_RATIO * computed_weight {
                    // Weight was underestimated — row was artificially attractive.
                    // Correct the weight and try again with a different row.
                    pricing.weights[leave_pos] = computed_weight;
                    timing.dse_reject_count += 1;
                    continue;
                }
                // Always correct the weight to the exact value since we computed it
                pricing.weights[leave_pos] = computed_weight;
            }

            // === Step 3: RATIO TEST — Find entering variable ===
            let ratio_t0 = Instant::now();
            // Compute delta_primal for BFRT grouping
            let leave_target_for_ratio = if leave_to_lower {
                data.lower[leaving]
            } else {
                data.upper[leaving]
            };
            let delta_primal = leave_val - leave_target_for_ratio;

            // Single-row pivots on wide models need no dense alpha vector.
            // Only stream in CSR order when the ordinary sparse test would
            // visit that same order. Retry through the general path if empty.
            let direct = if !minor
                && let [i] = ws.pivot_row_idx[..]
                && !use_bfrt
                && pricing.strategy != PricingStrategy::Devex
                && ws.ratio.work_dual_valid
                && data.row(i).len() >= 256
                && (data.row(i).len() + 1) * 2 < nonbasic.vars.len()
                && data.row(i).map(|(j, _)| j).is_sorted()
            {
                ratiotest::single_row_test(
                    &data,
                    &basis,
                    i,
                    ws.pivot_row_dense[i],
                    leave_to_lower,
                    self.config.pivot_tol,
                    self.config.dual_tol,
                    lu.ft_update_count,
                    &ws.ratio,
                )
                .map(|r| (i, r))
            } else {
                None
            };
            let direct_row = direct.as_ref().map(|(i, _)| *i);
            let ratio_result = if let Some((_, result)) = direct {
                Some(result)
            } else {
                let sparse = if minor {
                    // Keep the same Harris tie order as the full scan. A different
                    // entering column can invalidate the paired forward prediction.
                    if !ws.dense_price && ws.touched.len() * 8 < nonbasic.as_slice().len() {
                        ws.touched.sort_unstable_by_key(|&j| nonbasic.pos[j]);
                        true
                    } else {
                        false
                    }
                } else {
                    ws.price(&data, &nonbasic)
                };
                let candidate_vars = if sparse {
                    &ws.touched[..]
                } else {
                    nonbasic.as_slice()
                };

                Self::run_ratio_test(
                    &data,
                    &basis,
                    candidate_vars,
                    &y,
                    &ws.pivot_row_dense,
                    leave_to_lower,
                    self.config.pivot_tol,
                    self.config.dual_tol,
                    use_bfrt,
                    anti_cycle_mode,
                    lu.ft_update_count,
                    delta_primal,
                    &mut ws.ratio,
                )
            };
            let ratio_result = match ratio_result {
                Some(r) => r,
                None => {
                    // No entering variable with this leaving direction.
                    // A failed ratio test can expose a Farkas ray. Check
                    // the interval enclosure on the unchanged box before
                    // retrying with new factors. The sign returned to the
                    // tree is for rows lower <= A x <= upper, not slacks.
                    if reused && phase_one.is_none() && infeasible_retry_count == 0 {
                        let sign = if leave_to_lower { 1. } else { -1. };
                        if separates_box(data, &ws.pivot_row_dense, sign) {
                            for (yi, &v) in y.iter_mut().zip(&ws.pivot_row_dense) {
                                *yi = -sign * v;
                            }
                            status = SimplexStatus::Infeasible;
                            break;
                        }
                    }
                    // For equality variables (lo == hi), the target bound is the same
                    // regardless of direction, but the dual step direction differs.
                    // Try the opposite direction before declaring infeasible.
                    let can_flip =
                        (data.lower[leaving] - data.upper[leaving]).abs() < FIXED_BOUND_TOL;
                    let retry = if can_flip {
                        let opp = !leave_to_lower;
                        Self::run_ratio_test(
                            &data,
                            &basis,
                            nonbasic.as_slice(),
                            &y,
                            &ws.pivot_row_dense,
                            opp,
                            self.config.pivot_tol,
                            self.config.dual_tol,
                            use_bfrt,
                            anti_cycle_mode,
                            lu.ft_update_count,
                            delta_primal,
                            &mut ws.ratio,
                        )
                    } else {
                        None
                    };
                    match retry {
                        Some(r) => {
                            leave_to_lower = !leave_to_lower;
                            r
                        }
                        None => {
                            if infeasible_retry_count < 3 {
                                infeasible_retry_count += 1;
                                no_entering_retries += 1;
                                warn!(
                                    iter,
                                    retries = infeasible_retry_count,
                                    "No entering variable; forcing refactorization retry"
                                );
                                lu.ft_update_count = max_ft_updates;
                                timing.no_entering_count += 1;
                                anti_cycle_mode = true;
                                anti_cycle_remaining = anti_cycle_window;
                                continue;
                            } else {
                                // Only certify infeasibility if dual feasibility still holds.
                                // Otherwise treat this as numerical stalling and keep recovering.
                                let dual_feasible_now = pricing::check_dual_feasibility_with_buffer(
                                    &data,
                                    &basis,
                                    &y,
                                    self.config.dual_tol,
                                    &mut ws.col_buf,
                                );
                                if dual_feasible_now {
                                    if phase_one.is_some() {
                                        // The homogeneous system always contains zero.
                                        status = SimplexStatus::NumericalError;
                                        break;
                                    }
                                    if infeasible_cert_attempts >= 2 {
                                        status = SimplexStatus::Infeasible;
                                        debug!(iter, "No entering variable, checking certificate");
                                        break;
                                    }
                                    infeasible_cert_attempts += 1;
                                    // Reset retry count to force fresh refactorization
                                    // retries before next cert check
                                    infeasible_retry_count = 0;
                                    self.initialize_dual_feasibility(
                                        &data,
                                        &mut basis,
                                        &y,
                                        &mut x_values,
                                        &mut ws.col_buf,
                                    );
                                    nonbasic.rebuild(&basis);
                                    self.recompute_and_sync_basic_values(
                                        &data,
                                        &basis,
                                        &lu,
                                        &mut x_values,
                                        &mut x_b,
                                        &mut ws,
                                    );
                                    lu.ft_update_count = max_ft_updates;
                                    anti_cycle_mode = true;
                                    anti_cycle_remaining = anti_cycle_window;
                                    pricing.reset_weights(m);
                                    continue;
                                } else {
                                    // Recovery: reinitialize nonbasic statuses from reduced-cost
                                    // signs on the current basis, then recompute x_B exactly.
                                    self.initialize_dual_feasibility(
                                        &data,
                                        &mut basis,
                                        &y,
                                        &mut x_values,
                                        &mut ws.col_buf,
                                    );
                                    nonbasic.rebuild(&basis);
                                    self.recompute_and_sync_basic_values(
                                        &data,
                                        &basis,
                                        &lu,
                                        &mut x_values,
                                        &mut x_b,
                                        &mut ws,
                                    );
                                    no_entering_retries += 1;
                                    warn!(
                                        iter,
                                        "No entering variable but dual infeasible; continuing recovery instead of certifying infeasible"
                                    );
                                    lu.ft_update_count = max_ft_updates;
                                    anti_cycle_mode = true;
                                    anti_cycle_remaining = anti_cycle_window;
                                    pricing.reset_weights(m);
                                    continue;
                                }
                            }
                        }
                    }
                }
            };
            timing.ratio_test += ratio_t0.elapsed();
            infeasible_retry_count = 0;
            // Do NOT reset infeasible_cert_attempts — let it accumulate
            // across successful pivots so infeasible problems converge faster.

            let entering = ratio_result.entering;

            // === Step 4: FTRAN — Compute entering column (hyper-sparse indexed) ===
            let ftran_t0 = Instant::now();
            data.column_sparse(entering, &mut ws.sparse_col_idx, &mut ws.sparse_col_val);
            // Single-iteration parallelism. For a dense BTRAN row the
            // DSE solve already uses the full RHS. Both forward solves
            // read the same old factors and use disjoint workspaces.
            let predicted = minor && batch.as_ref().unwrap().forward(entering, &mut ws);
            let concurrent_dse = !minor
                && pricing.strategy == PricingStrategy::DualSteepestEdge
                && m >= 4096
                && ws.pivot_row_idx.len() * 10 > m
                && lu.l_values.len() + lu.u_values.len() >= 80_000
                && !xepa_core::execution::in_worker()
                && rayon::current_num_threads() > 1;
            let prepared = !predicted
                && !concurrent_dse
                && lu.prepare_spike(
                    &ws.sparse_col_idx,
                    &ws.sparse_col_val,
                    &mut ws.pivot_col,
                    &mut ws.pivot_col_idx,
                );
            let mut pivot = || {
                lu.ftran_indexed(
                    &ws.sparse_col_idx,
                    &ws.sparse_col_val,
                    &mut ws.pivot_col,
                    &mut ws.hyper,
                    &mut ws.pivot_col_idx,
                )
            };
            if predicted {
                timing.parallel_columns += 1;
            } else if concurrent_dse {
                rayon::join(pivot, || {
                    ws.col_buf[..m].fill(0.);
                    for &i in &ws.pivot_row_idx {
                        ws.col_buf[i] = ws.pivot_row_dense[i];
                    }
                    lu.ftran(&ws.col_buf[..m], &mut ws.rhs);
                });
            } else {
                if !prepared {
                    pivot();
                }
            }
            timing.ftran += ftran_t0.elapsed();

            let pivot_element = ws.pivot_col[leave_pos];

            // === Alpha cross-check (numerical verification) ===
            // Compare column-wise alpha (FTRAN) vs row-wise alpha (ratio test/BTRAN).
            // Large discrepancy indicates numerical drift — skip this pivot and refactorize.
            let alpha_col = pivot_element;
            let alpha_row = ratio_result.alpha;
            let alpha_max = alpha_col.abs().max(alpha_row.abs());
            if alpha_max > SINGULAR_TOL {
                let alpha_error = (alpha_col - alpha_row).abs() / alpha_max;
                if alpha_error > 1e-7 {
                    trace!(
                        iter,
                        alpha_col,
                        alpha_row,
                        alpha_error,
                        "Alpha cross-check failed; forcing refactorization"
                    );
                    lu.ft_update_count = max_ft_updates;
                    timing.alpha_fail_count += 1;
                    continue;
                }
            }

            if pivot_element.abs() < self.config.pivot_tol {
                tiny_pivot_retries += 1;
                warn!(
                    iter,
                    pivot_element, "Near-zero pivot, forcing refactorization"
                );
                lu.ft_update_count = max_ft_updates; // Force refactorize
                timing.tiny_pivot_count += 1;
                continue;
            }

            // === Step 5: UPDATE — Perform basis change ===
            let leave_target = if leave_to_lower {
                data.lower[leaving]
            } else {
                data.upper[leaving]
            };

            let update_t0 = Instant::now();

            // Apply all BFRT flips via one batched FTRAN update.
            Self::apply_bfrt_flips(
                &data,
                &lu,
                &mut basis,
                &mut x_values,
                &mut x_b,
                &ratio_result.flipped,
                &mut ws,
                &mut timing,
            );

            // Flips move x_B. Only the residual violation is left for the pivot.
            let theta = (x_b[leave_pos] - leave_target) / pivot_element;
            // Reuse exact sparse support tracked by ftran_indexed (O(nnz) instead of O(m))
            for &k in &ws.pivot_col_idx {
                if k != leave_pos {
                    x_b[k] -= theta * ws.pivot_col[k];
                    x_values[basis.basic_vars[k]] = x_b[k];
                }
            }

            // Set leaving variable to its bound.
            // If the variable has lower == upper (e.g. slack for equality constraint),
            // mark it Fixed so it's excluded from future ratio tests.
            let leave_status =
                if (data.lower[leaving] - data.upper[leaving]).abs() < FIXED_BOUND_TOL {
                    VarStatus::Fixed
                } else if leave_to_lower {
                    VarStatus::AtLower
                } else {
                    VarStatus::AtUpper
                };
            x_values[leaving] = leave_target;

            // Set entering variable value
            let entering_old = x_values[entering];
            x_values[entering] = entering_old + theta;
            x_b[leave_pos] = x_values[entering];

            // Update duals and work_dual using theta_dual from ratio test
            let theta_dual = ratio_result.theta_dual;
            let mut applied_theta_dual = 0.0;
            if theta_dual.abs() > self.config.dual_tol {
                applied_theta_dual = theta_dual;
                for &i in &ws.pivot_row_idx {
                    y[i] += theta_dual * ws.pivot_row_dense[i];
                }
            } else {
                // Decoupled EXPAND: shift the entering variable's cost to exact
                // dual feasibility on degenerate pivots even when perturbation is
                // inactive (Phase I, warm MIP nodes, crossover cleanup).
                if theta_dual.abs() > SINGULAR_TOL {
                    applied_theta_dual = theta_dual;
                    for &i in &ws.pivot_row_idx {
                        y[i] += theta_dual * ws.pivot_row_dense[i];
                    }
                }
                if phase_one.is_none() {
                    let dj_entering = data.reduced_cost_from_dual(entering, &y);
                    if dj_entering.abs() > 1e-15
                        && dj_entering.abs() <= 1e-4 * data.cost[entering].abs().max(1.0)
                    {
                        let shift = -dj_entering;
                        cost_shift[entering] += shift;
                        data.cost[entering] += shift;
                        timing.expand_shift_count += 1;
                    }
                }
            }
            if let Some(i) = direct_row {
                let pi = ws.pivot_row_dense[i];
                let wd = &mut ws.ratio.work_dual;
                if applied_theta_dual != 0. {
                    for (j, v) in data.row(i) {
                        wd[j] -= applied_theta_dual * (pi * v);
                    }
                    wd[data.num_cols + i] -= applied_theta_dual * pi;
                }
                wd[entering] = 0.;
                wd[leaving] = -applied_theta_dual;
            } else {
                ws.update_work_dual(&data, applied_theta_dual, entering, leaving);
            }

            // shiftBack: remove EXPAND shift from leaving variable.
            // The leaving variable exits the basis and becomes nonbasic.
            // Clearing its shift restores the original cost for future pivots.
            if cost_shift[leaving].abs() > 0.0 {
                let old_shift = cost_shift[leaving];
                data.cost[leaving] -= old_shift;
                cost_shift[leaving] = 0.0;
                if ws.ratio.work_dual_valid {
                    ws.ratio.work_dual[leaving] -= old_shift;
                }
            }

            // Update DSE/Devex weights before pivot (needs old pivot_col)
            let mut edge_nnz = 0;
            let mut edge: &[f64] = &ws.rhs;
            if pricing.strategy == PricingStrategy::DualSteepestEdge && ws.pivot_col_idx.len() > 1 {
                if minor {
                    edge = batch.as_ref().unwrap().edge();
                    if track_edges {
                        edge_nnz = edge.iter().filter(|&&v| v != 0.).count();
                    }
                } else if concurrent_dse {
                    if track_edges {
                        edge_nnz = ws.rhs[..m].iter().filter(|&&v| v != 0.).count();
                    }
                } else {
                    ws.sparse_col_val.clear();
                    ws.sparse_col_val
                        .extend(ws.pivot_row_idx.iter().map(|&i| ws.pivot_row_dense[i]));
                    if track_edges {
                        lu.ftran_indexed(
                            &ws.pivot_row_idx,
                            &ws.sparse_col_val,
                            &mut cross,
                            &mut ws.hyper,
                            &mut cross_idx,
                        );
                        edge = &cross;
                        edge_nnz = cross_idx.len();
                    } else {
                        lu.ftran_selected(
                            &ws.pivot_row_idx,
                            &ws.sparse_col_val,
                            &mut ws.rhs,
                            &mut ws.hyper,
                            &ws.pivot_col_idx,
                        );
                        edge = &ws.rhs;
                    }
                }
            }
            let (dvx_updated, dvx_computed) =
                if pricing.strategy == PricingStrategy::DualSteepestEdge {
                    pricing.dse_rows(
                        edge,
                        leave_pos,
                        row_norm_sq,
                        &ws.pivot_col,
                        pivot_element,
                        ws.pivot_col_idx.iter().copied(),
                    );
                    (0., 0.)
                } else if pricing.strategy == PricingStrategy::Devex {
                    pricing.devex_rows(
                        leave_pos,
                        &ws.pivot_col,
                        pivot_element,
                        ws.devex_norm(&pricing),
                        ws.pivot_col_idx.iter().copied(),
                    )
                } else {
                    pricing.update_weights(
                        &ws.rhs,
                        leave_pos,
                        &ws.pivot_row_dense,
                        &ws.pivot_col,
                        pivot_element,
                    )
                };

            basis.pivot(entering, leave_pos, leave_status);
            if track_edges
                && pricing.strategy == PricingStrategy::DualSteepestEdge
                && density.observe(edge_nnz, m)
            {
                pricing.strategy = PricingStrategy::Devex;
                pricing.initialise_devex_framework(&basis, data.num_total);
            } else if pricing.needs_devex_refresh(m, dvx_updated, dvx_computed) {
                pricing.initialise_devex_framework(&basis, data.num_total);
            }
            nonbasic.remove(entering);
            if leave_status == VarStatus::Fixed {
                nonbasic.remove(leaving);
            } else {
                nonbasic.add(leaving);
            }
            successful_pivots += 1;

            // Update infeasible list after pivot
            pricing.refresh_rows(
                &data,
                &basis,
                &x_b,
                self.config.primal_tol,
                ws.pivot_col_idx.iter().chain(&ws.flip_support).copied(),
            );
            // Positive edge: conservatively update compatible set
            pricing.update_compatible_after_pivot(&data, entering);

            if minor {
                batch.as_mut().unwrap().advance(leave_pos, entering, &ws);
            }
            if let Some(stats) = &mut life {
                max_ft_updates = stats.sample(timing.btran + timing.ftran - before);
            }
            // Update the current basis factors.
            let updated = if prepared {
                lu.commit_spike(leave_pos, ws.pivot_col[leave_pos])
            } else {
                lu.update_entering(&data, entering, leave_pos, &ws.pivot_col, &ws.pivot_col_idx)
            };
            if !updated {
                // FT update failed — force refactorization next iteration
                timing.ft_fail_count += 1;
                lu.ft_update_count = max_ft_updates;
            }
            timing.update += update_t0.elapsed();

            // Track degenerate pivots and BFRT flips
            timing.total_bfrt_flips += ratio_result.flipped.len();
            if theta_dual.abs() < self.config.dual_tol {
                timing.degenerate_dual_count += 1;
                dual_stall_streak += 1;
                if child
                    && dual_stall_streak >= 64
                    && perturbation_vec.is_none()
                    && original_cost.is_none()
                    && phase_one.is_none()
                    && feasibility_cost.is_none()
                    && cleanup_start.is_none()
                {
                    // Delayed cost perturbation for degenerate warm node solves:
                    // fast 1..63-pivot warm starts stay unperturbed, while heavily
                    // degenerate binary/network nodes break out of zero-dual-step stalls.
                    original_cost = Some(
                        data.cost
                            .iter()
                            .zip(&cost_shift)
                            .map(|(&c, &s)| c - s)
                            .collect(),
                    );
                    let kick =
                        perturbation::apply_directed_perturbation(data, &basis, PERTURBATION_SCALE);
                    perturbation_vec = Some(kick);
                    ws.sync_work_dual(data, &basis, &y);
                    dual_stall_streak = 0;
                }
            } else {
                dual_stall_streak = 0;
            }
            let degenerate_step =
                theta.abs() <= degenerate_theta_tol && ratio_result.flipped.is_empty();
            if degenerate_step {
                timing.degenerate_primal_count += 1;
                stall_streak += 1;
                if stall_streak >= stall_limit {
                    warn!(
                        iter,
                        streak = stall_streak,
                        "Degenerate stalling detected; applying recovery kick"
                    );
                    lu.ft_update_count = max_ft_updates;
                    timing.degenerate_stall_count += 1;
                    pricing.reset_weights(m);
                    if (self.config.use_perturbation || (child && original_cost.is_none()))
                        && phase_one.is_none()
                        && feasibility_cost.is_none()
                        && cleanup_start.is_none()
                    {
                        // Before the first kick there cannot be any EXPAND
                        // shifts. Preserve the exact costs for cleanup and
                        // all early exits, including interrupted probes.
                        original_cost.get_or_insert_with(|| data.cost.clone());
                        // A stall can follow a sequence of box flips. Use
                        // the current side, even when it opposes the cost.
                        let kick = perturbation::apply_directed_perturbation(
                            data,
                            &basis,
                            PERTURBATION_KICK_SCALE,
                        );
                        match perturbation_vec.as_mut() {
                            Some(base) => {
                                for (b, k) in base.iter_mut().zip(kick.iter()) {
                                    *b += *k;
                                }
                            }
                            None => perturbation_vec = Some(kick),
                        }
                    }
                    stall_streak = 0;
                }
            } else {
                stall_streak = 0;
            }
        }

        // Restore exact input costs and domains even on early termination.
        if let Some(bounds) = phase_one {
            bounds.restore(data);
            // Do not export a point, prices or a basis for the auxiliary LP.
            if !matches!(
                status,
                SimplexStatus::TimeLimit | SimplexStatus::IterationLimit
            ) {
                status = SimplexStatus::NumericalError;
            }
            x_values.fill(0.);
            y.fill(0.);
            basis = crate::crash::slack_basis(data);
        }
        if let Some(cost) = original_cost.or(feasibility_cost) {
            data.cost = cost;
        }

        if self.config.verbose && batch.is_some() {
            eprintln!(
                "major={} minor={} parallel={}",
                timing.major_iterations, timing.minor_iterations, timing.parallel_columns
            );
        }
        timing.cleanup_iterations = iterations - cleanup_start.unwrap_or(iterations);
        // Never certify on temporary phase-I bounds. Check both signs
        // of the last pivot row and of the current dual prices.
        if status == SimplexStatus::Infeasible
            && ![&ws.pivot_row_dense, &y]
                .iter()
                .any(|v| separates_box(&data, v, 1.) || separates_box(&data, v, -1.))
        {
            status = SimplexStatus::NumericalError;
        }

        let objective = self.compute_objective(&data, &x_values);
        // An objective cutoff or a verified separating ray may end
        // a repair without changing the current factorized basis.
        if status == SimplexStatus::Optimal
            || (reused
                && matches!(
                    status,
                    SimplexStatus::Infeasible | SimplexStatus::DualObjectiveLimit
                ))
        {
            if pricing.strategy == PricingStrategy::DualSteepestEdge {
                lu.dse = std::mem::take(&mut pricing.weights);
            }
            *factors = Some(lu);
        }

        if reused {
            if !pricing.pe_enabled {
                ws.pricing = Some(pricing);
            }
            *cache = Some(Box::new(ws));
        }
        SimplexResult {
            x: x_values[..data.num_cols].to_vec(),
            y,
            objective,
            status,
            iterations,
            basis,
            solve_time: start.elapsed(),
            timing,
        }
    }

    /// Initialize nonbasic variable bounds for dual feasibility.
    ///
    /// For each nonbasic variable, choose the bound (lower or upper) that
    /// makes its reduced cost have the correct sign:
    ///   - d_j >= 0 → AtLower (reduced cost is non-negative, correct for lower bound)
    ///   - d_j < 0  → AtUpper (reduced cost is non-positive, correct for upper bound)
    ///
    /// This is the standard dual simplex initialization. It ensures both AtLower
    /// and AtUpper nonbasics exist, so the ratio test always has eligible candidates
    /// in both directions. Only variables where bound choice can't fix the sign
    /// (free variables, single-bounded with wrong sign) need Phase I.
    ///
    /// Returns the number of variables that couldn't be fixed by bound choice.
    fn initialize_dual_feasibility(
        &self,
        data: &SimplexData,
        basis: &mut SimplexBasis,
        y: &[f64],
        x_values: &mut [f64],
        _col_buf: &mut [f64],
    ) -> usize {
        let mut unfixed = 0;

        for j in 0..data.num_total {
            if basis.var_status[j] == VarStatus::Basic {
                continue; // value computed later via FTRAN
            }

            let lo = data.lower[j];
            let hi = data.upper[j];

            if (lo - hi).abs() < FIXED_BOUND_TOL {
                // Fixed variable
                basis.var_status[j] = VarStatus::Fixed;
                x_values[j] = lo;
                continue;
            }

            let dj = data.reduced_cost_from_dual(j, y);

            let lo_finite = lo.is_finite();
            let hi_finite = hi.is_finite();

            // A warm-start upper bound remains dual feasible at zero reduced
            // cost. Resetting it to the lower bound destroys primal feasibility
            // on degenerate dispatch bases.
            if !self.config.use_perturbation
                && basis.var_status[j] == VarStatus::AtUpper
                && hi_finite
                && dj.abs() <= self.config.dual_tol
            {
                x_values[j] = hi;
                continue;
            }
            if dj >= -self.config.dual_tol {
                // d_j >= 0: AtLower is the correct status (need d_j >= 0)
                if lo_finite {
                    basis.var_status[j] = VarStatus::AtLower;
                    x_values[j] = lo;
                } else if hi_finite {
                    // No lower bound — must use upper; d_j >= 0 violates AtUpper requirement
                    basis.var_status[j] = VarStatus::AtUpper;
                    x_values[j] = hi;
                    if dj > self.config.dual_tol {
                        unfixed += 1;
                    }
                } else {
                    basis.var_status[j] = VarStatus::FreeNonbasic;
                    x_values[j] = 0.0;
                    if dj.abs() > self.config.dual_tol {
                        unfixed += 1;
                    }
                }
            } else {
                // d_j < 0: AtUpper is the correct status (need d_j <= 0)
                if hi_finite {
                    basis.var_status[j] = VarStatus::AtUpper;
                    x_values[j] = hi;
                } else if lo_finite {
                    // No upper bound — stuck at lower; d_j < 0 violates AtLower requirement
                    basis.var_status[j] = VarStatus::AtLower;
                    x_values[j] = lo;
                    unfixed += 1;
                } else {
                    basis.var_status[j] = VarStatus::FreeNonbasic;
                    x_values[j] = 0.0;
                    unfixed += 1;
                }
            }
        }

        unfixed
    }

    /// Factorize the initial basis with singularity repair.
    ///
    /// Uses factorize_or_repair which detects singular columns during
    /// factorization and replaces them with identity columns. The basis
    /// is then updated to swap those columns for slack variables.
    /// This is a single-pass factorization (no redundant retries).
    pub(crate) fn factorize_basis_with_repair(
        &self,
        data: &SimplexData,
        basis: &mut SimplexBasis,
    ) -> Option<crate::lu::SparseLU> {
        let m = data.num_rows;
        let n = data.num_cols;

        // Build basis matrix in CSC format
        let mut col_ptrs = Vec::with_capacity(m + 1);
        let mut row_indices = Vec::new();
        let mut values = Vec::new();
        col_ptrs.push(0);

        let mut indices_buf = Vec::new();
        let mut values_buf = Vec::new();

        for &bvar in &basis.basic_vars {
            data.column_sparse(bvar, &mut indices_buf, &mut values_buf);
            for (&r, &v) in indices_buf.iter().zip(values_buf.iter()) {
                row_indices.push(r);
                values.push(v);
            }
            col_ptrs.push(row_indices.len());
        }

        let (lu, singular_cols) = markowitz::factorize_or_repair(
            m,
            &col_ptrs,
            &row_indices,
            &values,
            self.config.markowitz_threshold,
        )?;

        if singular_cols.is_empty() {
            return Some(lu);
        }

        // For each singular basis column, replace the structural variable
        // with the slack for the row that factorize_or_repair chose.
        for &(col_k, pivot_row) in &singular_cols {
            let struct_var = basis.basic_vars[col_k];
            let slack_var = n + pivot_row;

            let actual_slack = if basis.var_status[slack_var] != VarStatus::Basic {
                slack_var
            } else {
                match (0..m)
                    .map(|r| n + r)
                    .find(|&sv| basis.var_status[sv] != VarStatus::Basic)
                {
                    Some(sv) => sv,
                    None => return None,
                }
            };

            basis.var_status[struct_var] =
                if (data.lower[struct_var] - data.upper[struct_var]).abs() < FIXED_BOUND_TOL {
                    VarStatus::Fixed
                } else if data.lower[struct_var].is_finite() {
                    VarStatus::AtLower
                } else if data.upper[struct_var].is_finite() {
                    VarStatus::AtUpper
                } else {
                    VarStatus::FreeNonbasic
                };
            basis.var_status[actual_slack] = VarStatus::Basic;
            basis.basic_vars[col_k] = actual_slack;
        }
        basis.rebuild_index();

        // If all repaired columns matched their target slack, the LU is valid
        if singular_cols
            .iter()
            .all(|&(k, row)| basis.basic_vars[k] == n + row)
        {
            Some(lu)
        } else {
            // Fallback slacks were used, need to re-factorize
            self.factorize_basis(data, basis)
        }
    }

    /// Factorize the current basis matrix.
    pub(crate) fn factorize_basis(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
    ) -> Option<crate::lu::SparseLU> {
        self.factorize_basis_with_history(data, basis, None)
    }

    /// Factorize the current basis matrix, optionally using a recorded pivot
    /// sequence to skip the Markowitz pivot search.
    ///
    /// Resume Markowitz search at the first rejected historical pivot.
    fn factorize_basis_with_history(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
        pivot_history: Option<&[(usize, usize)]>,
    ) -> Option<crate::lu::SparseLU> {
        let m = data.num_rows;

        // Every basic logical column is an exact unit pivot. Factor only
        // the remaining structural block, regardless of aspect ratio.
        if basis.basic_vars.iter().any(|&j| j >= data.num_cols)
            && let Some(lu) = crate::lu::slack::factor(data, basis, self.config.markowitz_threshold)
        {
            return Some(lu);
        }

        // Build the basis matrix in CSC format
        let mut col_ptrs = Vec::with_capacity(m + 1);
        let mut row_indices = Vec::new();
        let mut values = Vec::new();
        col_ptrs.push(0);

        let mut indices_buf = Vec::new();
        let mut values_buf = Vec::new();

        for &bvar in &basis.basic_vars {
            data.column_sparse(bvar, &mut indices_buf, &mut values_buf);
            for (&r, &v) in indices_buf.iter().zip(values_buf.iter()) {
                row_indices.push(r);
                values.push(v);
            }
            col_ptrs.push(row_indices.len());
        }

        markowitz::factorize_with_prefix(
            m,
            &col_ptrs,
            &row_indices,
            &values,
            self.config.markowitz_threshold,
            pivot_history.filter(|_| m >= 512).unwrap_or_default(),
        )
    }

    /// Compute basic variable values: x_B = B^{-1} * (-N * x_N).
    pub(crate) fn compute_basic_values(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
        lu: &crate::lu::SparseLU,
        x_values: &[f64],
        x_b: &mut [f64],
        rhs: &mut [f64],
        _col_buf: &mut [f64],
    ) {
        let m = data.num_rows;
        debug_assert_eq!(rhs.len(), m);
        rhs.fill(0.0);

        for j in 0..data.num_total {
            if basis.var_status[j] == VarStatus::Basic {
                continue;
            }
            let xj = x_values[j];
            if xj == 0.0 {
                continue;
            }
            if j < data.num_cols {
                for (coordinate, coefficient) in data.column(j) {
                    rhs[coordinate] -= coefficient * xj;
                }
            } else {
                rhs[j - data.num_cols] -= xj;
            }
        }

        lu.ftran(rhs, x_b);
    }

    /// Compute basic variable values and sync them into x_values.
    ///
    /// This is the common pattern: compute x_B = B^{-1}(b - N*x_N),
    /// then write each basic variable's value into x_values.
    fn recompute_and_sync_basic_values(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
        lu: &crate::lu::SparseLU,
        x_values: &mut [f64],
        x_b: &mut [f64],
        ws: &mut SolveWorkspace,
    ) {
        self.compute_basic_values(data, basis, lu, x_values, x_b, &mut ws.rhs, &mut ws.col_buf);
        for (k, &bvar) in basis.basic_vars.iter().enumerate() {
            x_values[bvar] = x_b[k];
        }
    }

    /// Compute dual variables: y = B^{-T} * c_B.
    pub(crate) fn compute_duals(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
        lu: &crate::lu::SparseLU,
        y: &mut [f64],
        c_b: &mut [f64],
    ) {
        let m = data.num_rows;
        debug_assert_eq!(c_b.len(), m);
        for (k, &bvar) in basis.basic_vars.iter().enumerate() {
            c_b[k] = data.cost[bvar];
        }
        lu.btran(c_b, y);
    }

    /// Run one dual ratio-test pass for the given candidate set.
    #[inline]
    fn run_ratio_test(
        data: &SimplexData,
        basis: &SimplexBasis,
        candidate_vars: &[usize],
        y: &[f64],
        pivot_row: &[f64],
        leave_to_lower: bool,
        pivot_tol: f64,
        dual_tol: f64,
        use_bfrt: bool,
        anti_cycle_mode: bool,
        update_count: usize,
        delta_primal: f64,
        ratio_ws: &mut ratiotest::RatioTestWorkspace,
    ) -> Option<ratiotest::RatioTestResult> {
        if use_bfrt && !anti_cycle_mode {
            ratiotest::harris_ratio_test_bfrt_with_workspace(
                data,
                basis,
                candidate_vars,
                y,
                pivot_row,
                leave_to_lower,
                pivot_tol,
                dual_tol,
                update_count,
                delta_primal,
                ratio_ws,
            )
        } else {
            ratiotest::simple_ratio_test_with_workspace(
                data,
                basis,
                candidate_vars,
                y,
                pivot_row,
                leave_to_lower,
                pivot_tol,
                dual_tol,
                update_count,
                ratio_ws,
            )
            .map(|(var, alpha, dj)| ratiotest::RatioTestResult {
                entering: var,
                alpha,
                flipped: vec![],
                flip_delta: 0.0,
                theta_dual: if alpha.abs() > SINGULAR_TOL {
                    dj / alpha
                } else {
                    0.0
                },
            })
        }
    }

    /// Apply BFRT flips by batching all flipped columns into one RHS,
    /// performing a single FTRAN, and one x_b update.
    ///
    /// This is O(1) FTRANs instead of O(k) for k flips, and avoids
    /// accumulating numerical error from sequential FTRAN calls.
    fn apply_bfrt_flips(
        data: &SimplexData,
        lu: &crate::lu::SparseLU,
        basis: &mut SimplexBasis,
        x_values: &mut [f64],
        x_b: &mut [f64],
        flips: &[(usize, VarStatus)],
        ws: &mut SolveWorkspace,
        timing: &mut SimplexTiming,
    ) {
        for i in ws.flip_support.drain(..) {
            ws.flip_col[i] = 0.;
        }
        if flips.is_empty() {
            return;
        }

        // Track indices independently of the partial sums. A row may
        // cancel to zero and be touched again by another flipped column.
        ws.sparse_col_idx.clear();
        let mut accumulate = |i: usize, v: f64| {
            if !ws.flip_mark[i] {
                ws.flip_mark[i] = true;
                ws.sparse_col_idx.push(i);
            }
            ws.flip_rhs[i] += v;
        };
        for &(var, new_status) in flips {
            let old_val = x_values[var];
            let new_val = match new_status {
                VarStatus::AtLower => data.lower[var],
                VarStatus::AtUpper => data.upper[var],
                _ => old_val,
            };
            let delta = new_val - old_val;

            // Update nonbasic value and status
            x_values[var] = new_val;
            basis.var_status[var] = new_status;

            if delta.abs() > SINGULAR_TOL {
                // Accumulate delta * column_j into the RHS
                if var < data.num_cols {
                    for (coordinate, coefficient) in data.column(var) {
                        accumulate(coordinate, delta * coefficient);
                    }
                } else {
                    // Slack column: identity
                    accumulate(var - data.num_cols, delta);
                }
            }
        }

        ws.sparse_col_val.clear();
        for &i in &ws.sparse_col_idx {
            ws.sparse_col_val.push(std::mem::take(&mut ws.flip_rhs[i]));
            ws.flip_mark[i] = false;
        }
        let ftran_t0 = Instant::now();
        lu.ftran_indexed(
            &ws.sparse_col_idx,
            &ws.sparse_col_val,
            &mut ws.flip_col,
            &mut ws.hyper,
            &mut ws.flip_support,
        );
        timing.ftran += ftran_t0.elapsed();
        for &k in &ws.flip_support {
            x_b[k] -= ws.flip_col[k];
            x_values[basis.basic_vars[k]] = x_b[k];
        }
    }

    /// Sum of primal infeasibility across all basic variables.
    fn sum_primal_infeasibility(data: &SimplexData, basis: &SimplexBasis, x_b: &[f64]) -> f64 {
        let mut total = 0.0_f64;
        for (k, &bvar) in basis.basic_vars.iter().enumerate() {
            let val = x_b[k];
            let lo = data.lower[bvar];
            let hi = data.upper[bvar];
            if val < lo {
                total += lo - val;
            } else if val > hi {
                total += val - hi;
            }
        }
        total
    }

    /// Compute objective value.
    fn compute_objective(&self, data: &SimplexData, x_values: &[f64]) -> f64 {
        let mut obj = 0.0;
        for j in 0..data.num_cols {
            obj += data.cost[j] * x_values[j];
        }
        obj
    }

    /// Build a stable signature for basis-cycle detection.
    fn basis_signature(basis: &SimplexBasis) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        basis.basic_vars.hash(&mut hasher);
        // Hash the complete status sequence in blocks instead of feeding
        // one machine-word discriminant per variable into SipHash.
        let mut bytes = [0u8; 128];
        for chunk in basis.var_status.chunks(bytes.len()) {
            for (byte, status) in bytes.iter_mut().zip(chunk) {
                *byte = *status as u8;
            }
            hasher.write(&bytes[..chunk.len()]);
        }
        hasher.finish()
    }

    /// Bland-style leaving selection used as anti-cycling fallback.
    fn find_leaving_bland(
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
    ) -> Option<(usize, f64, bool)> {
        let mut best: Option<(usize, usize, f64, bool)> = None;
        for k in 0..data.num_rows {
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let hi = data.upper[bvar];
            let dir = if val < lo - primal_tol {
                Some(true)
            } else if val > hi + primal_tol {
                Some(false)
            } else {
                None
            };

            if let Some(leave_to_lower) = dir {
                match best {
                    Some((_, best_var, _, _)) if bvar >= best_var => {}
                    _ => best = Some((k, bvar, val, leave_to_lower)),
                }
            }
        }
        best.map(|(k, _bvar, val, leave_to_lower)| (k, val, leave_to_lower))
    }

    /// Perform one primal simplex pivot (when primal feasible but dual infeasible).
    ///
    /// Collects up to ten dual-infeasible nonbasic variables sorted
    /// by |dj| descending. For each candidate: FTRAN → ratio test → bound flip
    /// check. Returns `Pivoted` on first success, `Unbounded` only after ALL
    /// candidates fail to find a blocking constraint.
    fn primal_pivot(
        &self,
        data: &SimplexData,
        basis: &mut SimplexBasis,
        lu: &crate::lu::SparseLU,
        x_values: &mut [f64],
        x_b: &mut [f64],
        y: &mut [f64],
        ws: &mut SolveWorkspace,
        timing: &mut SimplexTiming,
    ) -> PrimalPivotResult {
        let m = data.num_rows;

        // Collect dual-infeasible nonbasic variables sorted by merit descending
        let pricing_t0 = Instant::now();
        let use_wd = ws.ratio.work_dual_valid && ws.ratio.work_dual.len() >= data.num_total;

        let merit = |j: usize| {
            match basis.var_status[j] {
                VarStatus::Basic | VarStatus::Fixed => return None,
                _ => {}
            }

            let dj = if use_wd {
                ws.ratio.work_dual[j]
            } else {
                data.reduced_cost_from_dual(j, y)
            };

            let improvement = match basis.var_status[j] {
                VarStatus::AtLower => {
                    if dj < -self.config.dual_tol {
                        -dj
                    } else {
                        0.0
                    }
                }
                VarStatus::AtUpper => {
                    if dj > self.config.dual_tol {
                        dj
                    } else {
                        0.0
                    }
                }
                VarStatus::FreeNonbasic => {
                    if dj.abs() > self.config.dual_tol {
                        dj.abs()
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };

            if improvement > 0.0 {
                let merit = if data.num_cols > 3 * m && m > 128 {
                    let norm = if j < data.num_cols {
                        1. + data.column(j).map(|(_, a)| a.abs()).sum::<f64>()
                    } else {
                        2.
                    };
                    improvement / norm.sqrt()
                } else {
                    improvement
                };
                return Some(merit);
            }
            None
        };
        let candidates = if use_wd && data.num_total >= 32768 {
            ws.primal.best(data.num_total, merit)
        } else {
            ws.primal.reset();
            let mut best = PrimalCandidates::default();
            for j in 0..data.num_total {
                if let Some(score) = merit(j) {
                    best.offer(j, score);
                }
            }
            best
        };
        timing.pricing += pricing_t0.elapsed();
        if candidates.ranked().is_empty() {
            return PrimalPivotResult::Optimal;
        }

        let tie_eps = 1e-14;

        for &(entering, _dj_abs) in candidates.ranked() {
            let ftran_t0 = Instant::now();
            data.column_sparse(entering, &mut ws.sparse_col_idx, &mut ws.sparse_col_val);
            lu.ftran_indexed(
                &ws.sparse_col_idx,
                &ws.sparse_col_val,
                &mut ws.pivot_col,
                &mut ws.hyper,
                &mut ws.pivot_col_idx,
            );
            timing.ftran += ftran_t0.elapsed();

            let d_entering = data.reduced_cost_from_dual(entering, y);

            let moving_up = match basis.var_status[entering] {
                VarStatus::AtLower => true,
                VarStatus::AtUpper => false,
                VarStatus::FreeNonbasic => d_entering < 0.0,
                _ => true,
            };

            // Sparse ratio test over ws.pivot_col_idx (O(nnz) instead of O(m))
            let ratio_t0 = Instant::now();
            let mut best_ratio = f64::INFINITY;
            let mut leave_k: Option<usize> = None;

            for &k in &ws.pivot_col_idx {
                let bvar = basis.basic_vars[k];
                let val = x_b[k];
                let lo = data.lower[bvar];
                let hi = data.upper[bvar];
                let p = ws.pivot_col[k];

                if moving_up {
                    if p > self.config.pivot_tol && lo.is_finite() {
                        let ratio = (val - lo) / p;
                        if ratio < best_ratio {
                            best_ratio = ratio;
                            leave_k = Some(k);
                        } else if (ratio - best_ratio).abs() <= tie_eps {
                            if let Some(prev_k) = leave_k {
                                if bvar < basis.basic_vars[prev_k] {
                                    leave_k = Some(k);
                                }
                            }
                        }
                    } else if p < -self.config.pivot_tol && hi.is_finite() {
                        let ratio = (hi - val) / (-p);
                        if ratio < best_ratio {
                            best_ratio = ratio;
                            leave_k = Some(k);
                        } else if (ratio - best_ratio).abs() <= tie_eps {
                            if let Some(prev_k) = leave_k {
                                if bvar < basis.basic_vars[prev_k] {
                                    leave_k = Some(k);
                                }
                            }
                        }
                    }
                } else {
                    if p < -self.config.pivot_tol && lo.is_finite() {
                        let ratio = (val - lo) / (-p);
                        if ratio < best_ratio {
                            best_ratio = ratio;
                            leave_k = Some(k);
                        } else if (ratio - best_ratio).abs() <= tie_eps {
                            if let Some(prev_k) = leave_k {
                                if bvar < basis.basic_vars[prev_k] {
                                    leave_k = Some(k);
                                }
                            }
                        }
                    } else if p > self.config.pivot_tol && hi.is_finite() {
                        let ratio = (hi - val) / p;
                        if ratio < best_ratio {
                            best_ratio = ratio;
                            leave_k = Some(k);
                        } else if (ratio - best_ratio).abs() <= tie_eps {
                            if let Some(prev_k) = leave_k {
                                if bvar < basis.basic_vars[prev_k] {
                                    leave_k = Some(k);
                                }
                            }
                        }
                    }
                }
            }

            // Harris second pass over sparse ws.pivot_col_idx
            if m >= 128
                && let Some(prev) = leave_k
            {
                let mut big = ws.pivot_col[prev].abs();
                let mut limit = f64::INFINITY;
                let distance = |k: usize| {
                    let a = if moving_up {
                        ws.pivot_col[k]
                    } else {
                        -ws.pivot_col[k]
                    };
                    let j = basis.basic_vars[k];
                    let gap = if a > 0. {
                        x_b[k] - data.lower[j]
                    } else {
                        data.upper[j] - x_b[k]
                    };
                    (a.abs(), gap)
                };
                for &k in &ws.pivot_col_idx {
                    let (a, gap) = distance(k);
                    if a > self.config.pivot_tol {
                        limit = limit.min((gap.max(0.) + self.config.primal_tol * 0.2) / a);
                    }
                }
                for &k in &ws.pivot_col_idx {
                    let (a, gap) = distance(k);
                    if a > big && gap.max(0.) <= limit * a {
                        big = a;
                        leave_k = Some(k);
                        best_ratio = gap / a;
                    }
                }
                best_ratio = best_ratio.max(0.);
            }
            timing.ratio_test += ratio_t0.elapsed();

            let entering_range = data.upper[entering] - data.lower[entering];
            if entering_range.is_finite() && entering_range < best_ratio {
                let update_t0 = Instant::now();
                let step = if moving_up {
                    entering_range
                } else {
                    -entering_range
                };
                for &k in &ws.pivot_col_idx {
                    x_b[k] -= step * ws.pivot_col[k];
                    x_values[basis.basic_vars[k]] = x_b[k];
                }
                if moving_up {
                    x_values[entering] = data.upper[entering];
                    basis.var_status[entering] = VarStatus::AtUpper;
                } else {
                    x_values[entering] = data.lower[entering];
                    basis.var_status[entering] = VarStatus::AtLower;
                }
                timing.update += update_t0.elapsed();
                ws.primal.touch(entering);
                return PrimalPivotResult::BoundFlip;
            }

            if let Some(leave_k) = leave_k {
                let leaving = basis.basic_vars[leave_k];
                let pivot_elem = ws.pivot_col[leave_k];
                let step = if moving_up { best_ratio } else { -best_ratio };
                let update_t0 = Instant::now();

                for &k in &ws.pivot_col_idx {
                    x_b[k] -= step * ws.pivot_col[k];
                    x_values[basis.basic_vars[k]] = x_b[k];
                }

                let leave_val = x_b[leave_k];
                let leave_lo = data.lower[leaving];
                let leave_hi = data.upper[leaving];
                // An equality slack has no feasible entering direction.
                // Marking it AtUpper lets a zero-width flip cycle forever.
                let leave_status = if leave_lo == leave_hi {
                    VarStatus::Fixed
                } else if (leave_val - leave_lo).abs() < (leave_val - leave_hi).abs() {
                    VarStatus::AtLower
                } else {
                    VarStatus::AtUpper
                };

                let entering_old = x_values[entering];
                x_values[entering] = entering_old + step;
                x_b[leave_k] = x_values[entering];

                x_values[leaving] = if leave_status == VarStatus::AtLower {
                    leave_lo
                } else {
                    leave_hi
                };

                basis.pivot(entering, leave_k, leave_status);
                timing.update += update_t0.elapsed();
                return PrimalPivotResult::BasisExchange {
                    entering,
                    leaving,
                    leave_pos: leave_k,
                    leave_status,
                    d_entering,
                    pivot_elem,
                };
            }
        }

        PrimalPivotResult::Unbounded
    }
}

enum PrimalPivotResult {
    /// Entering variable flipped bounds — no basis change, no LU update needed.
    BoundFlip,
    /// Basis exchange: entering replaced leaving at leave_pos.
    BasisExchange {
        entering: usize,
        leaving: usize,
        leave_pos: usize,
        leave_status: VarStatus,
        d_entering: f64,
        pivot_elem: f64,
    },
    Optimal,
    Unbounded,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn overlapping_dense_prices_retain_cancellations_and_reset_support() {
        let mut text =
            String::from("NAME t\nROWS\n N obj\n G a\n G b\n G c\n G d\n G e\nCOLUMNS\n");
        for j in 0..160 {
            text.push_str(&format!(" x{j} a 1 b 1\n x{j} c -1 d 1\n"));
        }
        for j in 160..400 {
            text.push_str(&format!(" x{j} e 1\n"));
        }
        text.push_str("RHS\n rhs a 1 b 2\nENDATA\n");
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(&text).unwrap());
        let d = SimplexData::from_lp(&p);
        let mut ws = SolveWorkspace::new(5);
        ws.ratio.init_alpha(d.num_total);
        let mut nb = NonbasicSet::new(d.num_total);
        nb.rebuild(&crash::slack_basis(&d));
        ws.pivot_row_idx = vec![0, 1, 2, 3];
        ws.pivot_row_dense = vec![1., 2., 4., 1., 0.];
        assert!(!ws.price(&d, &nb));
        assert!(ws.dense_price && ws.touched.is_empty());
        let mut reference = vec![0.; d.num_total];
        d.row_price(&ws.pivot_row_dense, &mut reference);
        assert_eq!(ws.ratio.alpha, reference);
        ws.pivot_row_idx = vec![2];
        ws.pivot_row_dense = vec![0., 0., -2., 0., 0.];
        assert!(ws.price(&d, &nb));
        d.row_price(&ws.pivot_row_dense, &mut reference);
        assert_eq!(ws.ratio.alpha, reference);
    }

    #[test]
    fn dense_pricing_clears_unmarked_entries_on_next_sparse_row() {
        let mut text = String::from("NAME t\nROWS\n N obj\n G a\n G b\n G c\nCOLUMNS\n");
        for j in 0..300 {
            let row = if j < 160 { "a" } else { "b" };
            text.push_str(&format!(" x{j} {row} 1\n"));
        }
        text.push_str(" x300 c 1\nRHS\n rhs a 1 b 2\nENDATA\n");
        let lp = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(&text).unwrap());
        let d = SimplexData::from_lp(&lp);
        let mut ws = SolveWorkspace::new(3);
        ws.ratio.init_alpha(d.num_total);
        ws.ratio.work_dual_valid = true;
        let mut nb = NonbasicSet::new(d.num_total);
        nb.rebuild(&crash::slack_basis(&d));
        ws.pivot_row_idx = vec![0, 1];
        ws.pivot_row_dense = vec![2., 3., 0.];
        assert!(!ws.price(&d, &nb));
        assert!(ws.dense_price);
        ws.update_work_dual(&d, 2., 0, 301);
        assert_eq!(ws.ratio.work_dual[299], -6.);
        ws.pivot_row_idx = vec![2];
        ws.pivot_row_dense = vec![0., 0., -4.];
        assert!(ws.price(&d, &nb));
        assert!(!ws.dense_price);
        assert!(ws.ratio.alpha[..300].iter().all(|&v| v == 0.));
        assert_eq!(ws.ratio.alpha[300], -4.);
    }

    #[test]
    fn warm_child_delays_perturbation_and_restores_costs_on_interrupt() {
        let m = 40;
        for limit in [31, 32, 100] {
            let mut d = SimplexData::from_raw(
                m,
                m,
                &(0..=m).collect::<Vec<_>>(),
                &(0..m).collect::<Vec<_>>(),
                &vec![1.; m],
                &vec![1.; m],
                &vec![0.; m],
                &vec![1.; m],
                &vec![5e-7; m],
                &vec![1.; m],
            );
            let solver = DualSimplexSolver::new(SimplexConfig {
                max_iterations: limit,
                primal_tol: 1e-7,
                use_perturbation: false,
                ..Default::default()
            });
            let basis = crate::crash::slack_basis(&d);
            let mut factors = solver.factorize_basis(&d, &basis);
            let cost = d.cost.clone();
            let r =
                solver.repair_with_factors(&mut d, basis, &mut factors, RepairStart::Node(None));
            assert_eq!(r.timing.degenerate_stall_count, usize::from(limit >= 32));
            assert_eq!(d.cost, cost);
            if limit == 100 {
                assert_eq!(r.status, SimplexStatus::Optimal);
                assert!((r.objective - 5e-7 * m as f64).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn compact_pricing_restores_released_columns() {
        let n = 1024;
        let mut d = SimplexData::from_raw(
            1,
            n,
            &(0..=n).collect::<Vec<_>>(),
            &vec![0; n],
            &vec![1.; n],
            &vec![1.; n],
            &vec![0.; n],
            &vec![1.; n],
            &[1.],
            &[1.],
        );
        assert!(SolveWorkspace::compact_rows(&d).is_none());
        d.upper[..512].fill(0.);
        let mut ws = SolveWorkspace::new(1);
        ws.prepare_rows(&d);
        let rows = ws.pricing_rows.as_ref().unwrap();
        assert_eq!(rows.row_ptrs, [0, 512]);
        assert_eq!(rows.col_indices[0], 512);
        let first = rows.values.as_ptr();
        d.upper[512] = 0.;
        ws.prepare_rows(&d);
        assert_eq!(ws.pricing_rows.as_ref().unwrap().values.as_ptr(), first);
        d.upper[512] = 1.;
        d.upper[0] = 1.;
        ws.prepare_rows(&d);
        let released = ws.pricing_rows.as_ref().unwrap();
        assert_eq!(released.col_indices[0], 0);
        assert_eq!(released.values.len(), 513);
        assert_eq!(d.nnz(), n);
    }

    #[test]
    fn flip_moves_the_basic_point_before_the_entering_step() {
        // Demand 1.5. Flip the cheap bounded column, then only 0.5
        // units of the unbounded column are needed.
        for sign in [-1., 1.] {
            let solver = DualSimplexSolver::new(SimplexConfig {
                use_bfrt: true,
                use_perturbation: false,
                ..Default::default()
            });
            let r = solver.solve(
                1,
                2,
                &[0, 1, 2],
                &[0, 0],
                &[sign, sign],
                &[1., 2.],
                &[0., 0.],
                &[1., f64::INFINITY],
                &[1.5 * sign],
                &[1.5 * sign],
            );
            assert_eq!(r.status, SimplexStatus::Optimal);
            assert_eq!(r.timing.total_bfrt_flips, 1);
            assert_eq!(r.x, vec![1., 0.5]);
            assert_eq!(r.objective, 2.);
        }
    }

    fn simple_lp() -> (
        usize,
        usize,
        Vec<usize>,
        Vec<usize>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        // min x + 2y s.t. x+y<=10, x>=1, y>=2, x,y>=0
        // Optimal: x=1, y=2, obj=5
        let num_rows = 3;
        let num_cols = 2;
        let col_ptrs = vec![0, 2, 4];
        let row_indices = vec![0, 1, 0, 2];
        let values = vec![1.0, 1.0, 1.0, 1.0];
        let cost = vec![1.0, 2.0];
        let col_lower = vec![0.0, 0.0];
        let col_upper = vec![f64::INFINITY, f64::INFINITY];
        let row_lower = vec![f64::NEG_INFINITY, 1.0, 2.0];
        let row_upper = vec![10.0, f64::INFINITY, f64::INFINITY];
        (
            num_rows,
            num_cols,
            col_ptrs,
            row_indices,
            values,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
        )
    }

    #[test]
    fn test_solve_small_lp() {
        let (nr, nc, cp, ri, v, c, cl, cu, rl, ru) = simple_lp();
        let solver = DualSimplexSolver::new(SimplexConfig {
            verbose: true,
            use_perturbation: false,
            ..Default::default()
        });
        let result = solver.solve(nr, nc, &cp, &ri, &v, &c, &cl, &cu, &rl, &ru);

        eprintln!("Status: {}", result.status);
        eprintln!(
            "Obj: {}, x={}, y={}",
            result.objective, result.x[0], result.x[1]
        );
        eprintln!("Iterations: {}", result.iterations);

        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 5.0).abs() < 1e-6,
            "obj={}",
            result.objective
        );
        assert!((result.x[0] - 1.0).abs() < 1e-6, "x={}", result.x[0]);
        assert!((result.x[1] - 2.0).abs() < 1e-6, "y={}", result.x[1]);
    }

    #[test]
    fn test_warm_start() {
        let (nr, nc, cp, ri, v, c, cl, cu, rl, ru) = simple_lp();
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: false,
            ..Default::default()
        });

        let result1 = solver.solve(nr, nc, &cp, &ri, &v, &c, &cl, &cu, &rl, &ru);
        assert_eq!(result1.status, SimplexStatus::Optimal);

        // Warm start on same problem
        let result2 =
            solver.solve_warm(nr, nc, &cp, &ri, &v, &c, &cl, &cu, &rl, &ru, &result1.basis);
        assert_eq!(result2.status, SimplexStatus::Optimal);
        assert!((result2.objective - 5.0).abs() < 1e-6);
        assert!(
            result2.iterations <= 2,
            "warm should be fast, got {} iters",
            result2.iterations
        );
    }

    #[test]
    fn test_feasible_stress_does_not_report_infeasible() {
        let (nr, nc, cp, ri, v, c, cl, cu, rl, ru) = simple_lp();
        let solver = DualSimplexSolver::new(SimplexConfig {
            // Stress numerics/update churn so this exercises fallback paths.
            max_ft_updates: 1,
            pivot_tol: 1e-6,
            markowitz_threshold: 0.2,
            use_perturbation: true,
            time_limit: 0.25,
            ..Default::default()
        });

        let result = solver.solve(nr, nc, &cp, &ri, &v, &c, &cl, &cu, &rl, &ru);
        assert_ne!(
            result.status,
            SimplexStatus::Infeasible,
            "feasible LP must not be certified infeasible under numerical stress"
        );
    }

    #[test]
    #[ignore = "heavy regression; run manually when debugging false infeasible/simplex robustness"]
    fn test_regression_nug08_does_not_report_infeasible_or_numerical_error() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join("../../benchmarks/mittelmann/instances/nug08-3rd.mps.gz");
        if !inst.exists() {
            // Keep CI-friendly if benchmark corpus is not present.
            return;
        }

        let parsed = xepa_core::mps::parse_mps_file(&inst).expect("parse nug08-3rd");
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        let solver = DualSimplexSolver::new(SimplexConfig {
            time_limit: 60.0,
            use_perturbation: true,
            ..Default::default()
        });
        let result = solver.solve_lp(&lp);

        assert_ne!(
            result.status,
            SimplexStatus::Infeasible,
            "known-feasible Mittelmann LP must never be declared infeasible"
        );
        assert_ne!(
            result.status,
            SimplexStatus::NumericalError,
            "regression guard: avoid early NumericalError termination on nug08-3rd"
        );
    }

    #[test]
    fn test_regression_afiro_solves_optimally() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join("../../vendor/highs/check/instances/afiro.mps");
        if !inst.exists() {
            return;
        }

        let parsed = xepa_core::mps::parse_mps_file(&inst).expect("parse afiro");
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        let solver = DualSimplexSolver::new(SimplexConfig {
            time_limit: 2.0,
            ..Default::default()
        });
        let result = solver.solve_lp(&lp);

        assert_eq!(
            result.status,
            SimplexStatus::Optimal,
            "afiro should terminate optimal, got {:?}",
            result.status
        );
        assert!(
            (result.objective - (-4.6475314286e2)).abs() < 1e-3,
            "afiro objective mismatch: {}",
            result.objective
        );
    }

    #[test]
    fn test_regression_adlittle_solves_optimally() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join("../../vendor/highs/check/instances/adlittle.mps");
        if !inst.exists() {
            return;
        }

        let parsed = xepa_core::mps::parse_mps_file(&inst).expect("parse adlittle");
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        let solver = DualSimplexSolver::new(SimplexConfig {
            time_limit: 5.0,
            ..Default::default()
        });
        let result = solver.solve_lp(&lp);

        assert_eq!(
            result.status,
            SimplexStatus::Optimal,
            "adlittle should terminate optimal, got {:?}",
            result.status
        );
        assert!(
            (result.objective - 2.2549496316e5).abs() < 5e-2,
            "adlittle objective mismatch: {}",
            result.objective
        );
    }

    #[test]
    fn test_regression_25fv47_does_not_false_infeasible() {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join("../../vendor/highs/check/instances/25fv47.mps");
        if !inst.exists() {
            return;
        }

        let parsed = xepa_core::mps::parse_mps_file(&inst).expect("parse 25fv47");
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        let solver = DualSimplexSolver::new(SimplexConfig {
            time_limit: 120.0, // debug mode is ~5-10x slower than release
            ..Default::default()
        });
        let result = solver.solve_lp(&lp);

        eprintln!(
            "25fv47: {} obj={:.6e} iters={} time={:.3}s",
            result.status,
            result.objective,
            result.iterations,
            result.solve_time.as_secs_f64()
        );
        // 25fv47 is known-feasible: must never be declared infeasible or NumericalError
        assert_ne!(
            result.status,
            SimplexStatus::Infeasible,
            "known-feasible 25fv47 must not be declared infeasible"
        );
        assert_ne!(
            result.status,
            SimplexStatus::NumericalError,
            "25fv47 must not hit NumericalError"
        );
        // Verify correct objective (HiGHS optimal: 5.5018458883e+03)
        assert_eq!(
            result.status,
            SimplexStatus::Optimal,
            "25fv47 should reach Optimal"
        );
        let expected_obj = 5.5018458883e+03;
        let rel_error = (result.objective - expected_obj).abs() / expected_obj.abs().max(1.0);
        assert!(
            rel_error < 1e-6,
            "25fv47 objective {:.10e} too far from expected {:.10e} (rel error {:.2e})",
            result.objective,
            expected_obj,
            rel_error
        );
    }

    #[test]
    fn test_bound_change_warm() {
        let (nr, nc, cp, ri, v, c, cl, cu, rl, ru) = simple_lp();
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: false,
            ..Default::default()
        });

        let result1 = solver.solve(nr, nc, &cp, &ri, &v, &c, &cl, &cu, &rl, &ru);
        assert_eq!(result1.status, SimplexStatus::Optimal);

        // Tighten x >= 3
        let new_cl = vec![3.0, 0.0];
        let result2 = solver.solve_warm(
            nr,
            nc,
            &cp,
            &ri,
            &v,
            &c,
            &new_cl,
            &cu,
            &rl,
            &ru,
            &result1.basis,
        );

        eprintln!(
            "After bound change: {} obj={} x={} y={}",
            result2.status, result2.objective, result2.x[0], result2.x[1]
        );

        assert_eq!(result2.status, SimplexStatus::Optimal);
        assert!(
            (result2.objective - 7.0).abs() < 1e-6,
            "obj={}",
            result2.objective
        );
        assert!((result2.x[0] - 3.0).abs() < 1e-6, "x={}", result2.x[0]);
        assert!((result2.x[1] - 2.0).abs() < 1e-6, "y={}", result2.x[1]);
    }

    #[test]
    fn dual_repair_after_unscaling_preserves_offset_and_limits() {
        // The old optimum of min x with x >= 0 has the slack basic.
        // Raising demand by 3e-6 preserves prices but requires a pivot.
        let mut p = LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str("NAME  repair\nROWS\n N obj\n G demand\nCOLUMNS\n x obj 1 demand 1\nRHS\n rhs demand 0\nENDATA\n").unwrap()
        );
        p.offset = 7.;
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_crash: false,
            use_presolve: false,
            ..Default::default()
        });
        let mut r = solver.solve_lp(&p);
        assert_eq!(r.basis.basic_vars, vec![1]);
        p.row_lower[0] = 3e-6;
        r.status = SimplexStatus::NumericalError;
        r.iterations = 7;
        r.timing.dual_pushes = 13;
        let limited = DualSimplexSolver::new(SimplexConfig {
            max_iterations: 7,
            ..Default::default()
        });
        limited.polish(&p, &mut r, Instant::now());
        assert_eq!(r.status, SimplexStatus::NumericalError);
        assert_eq!(r.iterations, 7);
        solver.polish(&p, &mut r, Instant::now());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert_eq!(r.timing.dual_pushes, 13);
        assert_eq!(r.basis.basic_vars, vec![0]);
        assert_eq!(r.iterations, 9); // Exchange and final optimality check.
        assert_eq!(r.objective, 7. + 3e-6);
        assert!(
            crate::session::check_solution(&p, &r.x, &r.y)
                .unwrap()
                .acceptable(1e-10)
        );

        p.col_upper[0] = 0.;
        r.status = SimplexStatus::NumericalError;
        solver.polish(&p, &mut r, Instant::now());
        assert_eq!(r.status, SimplexStatus::NumericalError);
    }

    #[test]
    fn polish_refines_a_basic_value_lost_to_cancellation() {
        let p = LpProblem {
            name: String::new(),
            num_cols: 4,
            num_rows: 1,
            a_matrix: xepa_core::CscMatrix::from_coo(
                &[0; 4],
                &[0, 1, 2, 3],
                &[1e12, 1e-5, -1e12, -1.],
                1,
                4,
            ),
            col_lower: vec![1., 1., 1., 0.],
            col_upper: vec![1., 1., 1., 1.],
            row_lower: vec![0.],
            row_upper: vec![0.],
            cost: vec![0., 0., 0., 1.],
            sense: xepa_core::ObjSense::Minimize,
            offset: 0.,
            integrality: vec![xepa_core::Integrality::Continuous; 4],
            row_names: vec![],
            col_names: vec![],
        };
        let mut basis = SimplexBasis::new(5, 1);
        basis.var_status.fill(VarStatus::Fixed);
        basis.var_status[3] = VarStatus::Basic;
        basis.basic_vars.push(3);
        basis.rebuild_index();
        let mut result = SimplexResult {
            x: vec![0.; 4],
            y: vec![0.],
            status: SimplexStatus::NumericalError,
            objective: 0.,
            iterations: 0,
            solve_time: Default::default(),
            timing: Default::default(),
            basis,
        };
        DualSimplexSolver::with_defaults().polish(&p, &mut result, Instant::now());
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert_eq!(result.basis.basic_vars, vec![3]);
        assert_eq!(result.x, vec![1., 1., 1., 1e-5]);
    }

    #[test]
    fn test_equality_constraint() {
        // min 3x + 2y, s.t. x+y=5, x,y>=0
        // Optimal: x=0, y=5, obj=10
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: false,
            ..Default::default()
        });
        let result = solver.solve(
            1,
            2,
            &[0, 1, 2],
            &[0, 0],
            &[1.0, 1.0],
            &[3.0, 2.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[5.0],
            &[5.0],
        );

        eprintln!(
            "Equality: {} obj={} x={} y={}",
            result.status, result.objective, result.x[0], result.x[1]
        );
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 10.0).abs() < 1e-6,
            "obj={}",
            result.objective
        );
    }

    #[test]
    fn separating_ray_requires_strictly_positive_support() {
        let mut d = SimplexData::from_raw(
            2,
            1,
            &[0, 2],
            &[0, 1],
            &[1., 1.],
            &[17.],
            &[f64::NEG_INFINITY],
            &[f64::INFINITY],
            &[f64::NEG_INFINITY, 2.],
            &[1., f64::INFINITY],
        );
        assert!(separates_box(&d, &[1., -1.], 1.));
        assert!(separates_box(&d, &[-1., 1.], -1.));
        assert!(!separates_box(&d, &[1., -0.99999], 1.));
        assert!(!separates_box(&d, &[f64::NAN, -1.], 1.));
        d.lower[1] = -2.;
        assert!(!separates_box(&d, &[1., -1.], 1.));
        // Every choice of prices must fail on a feasible model.
        for a in -8..=8 {
            for b in -8..=8 {
                assert!(!separates_box(&d, &[a as f64, b as f64], 1.));
            }
        }
    }

    #[test]
    fn test_infeasible_problem() {
        // x+y<=1 and x+y>=5 with x,y>=0
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: false,
            ..Default::default()
        });
        let result = solver.solve(
            2,
            2,
            &[0, 2, 4],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[f64::NEG_INFINITY, 5.0],
            &[1.0, f64::INFINITY],
        );

        assert_ne!(result.status, SimplexStatus::Optimal);
    }

    #[test]
    fn test_upper_bounded() {
        // min -x-y, x<=3, y<=4, x+y<=6, x,y>=0
        // Optimal: obj=-6 at some vertex
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: false,
            ..Default::default()
        });
        let result = solver.solve(
            3,
            2,
            &[0, 2, 4],
            &[0, 2, 1, 2],
            &[1.0, 1.0, 1.0, 1.0],
            &[-1.0, -1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[f64::NEG_INFINITY; 3],
            &[3.0, 4.0, 6.0],
        );

        eprintln!("Upper bounded: {} obj={}", result.status, result.objective);
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - (-6.0)).abs() < 1e-6,
            "obj={}",
            result.objective
        );
    }

    #[test]
    fn test_solve_with_perturbation() {
        let (nr, nc, cp, ri, v, c, cl, cu, rl, ru) = simple_lp();
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: true,
            ..Default::default()
        });
        let result = solver.solve(nr, nc, &cp, &ri, &v, &c, &cl, &cu, &rl, &ru);
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 5.0).abs() < 1e-5,
            "obj={}",
            result.objective
        );
    }

    #[test]
    fn test_all_equality_constraints() {
        // min x + y s.t. x + y = 10, x - y = 2, x,y >= 0
        // Solution: x = 6, y = 4, obj = 10
        let solver = DualSimplexSolver::new(SimplexConfig {
            verbose: true,
            ..Default::default()
        });
        let result = solver.solve(
            2,
            2,
            &[0, 2, 4],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, -1.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[10.0, 2.0],
            &[10.0, 2.0], // row_lower == row_upper (equalities)
        );

        eprintln!(
            "All-eq: {} obj={} x={} y={}",
            result.status, result.objective, result.x[0], result.x[1]
        );
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 10.0).abs() < 1e-6,
            "obj={}",
            result.objective
        );
        assert!((result.x[0] - 6.0).abs() < 1e-6, "x={}", result.x[0]);
        assert!((result.x[1] - 4.0).abs() < 1e-6, "y={}", result.x[1]);
    }

    #[test]
    fn test_mixed_equality_inequality() {
        // min x + y s.t. x + y = 5, x >= 1, y >= 0
        // Row 0: x + y (equality = 5)
        // Row 1: x (>= 1)
        // CSC: col 0 (x): rows [0,1], vals [1,1]
        //      col 1 (y): rows [0], vals [1]
        // Solution: x = 1, y = 4, obj = 5
        let solver = DualSimplexSolver::new(SimplexConfig {
            verbose: true,
            ..Default::default()
        });
        let result = solver.solve(
            2,
            2,
            &[0, 2, 3],
            &[0, 1, 0],
            &[1.0, 1.0, 1.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[5.0, 1.0],
            &[5.0, f64::INFINITY],
        );

        eprintln!(
            "Mixed: {} obj={} x={} y={}",
            result.status, result.objective, result.x[0], result.x[1]
        );
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 5.0).abs() < 1e-6,
            "obj={}",
            result.objective
        );
    }

    #[test]
    fn test_all_equality_with_perturbation() {
        // Same as test_all_equality_constraints but with perturbation enabled
        // to verify big-M + perturbation interaction works correctly
        let solver = DualSimplexSolver::new(SimplexConfig {
            verbose: true,
            use_perturbation: true,
            ..Default::default()
        });
        let result = solver.solve(
            2,
            2,
            &[0, 2, 4],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, -1.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[10.0, 2.0],
            &[10.0, 2.0],
        );

        eprintln!(
            "All-eq+perturb: {} obj={} x={} y={}",
            result.status, result.objective, result.x[0], result.x[1]
        );
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 10.0).abs() < 1e-5,
            "obj={}",
            result.objective
        );
        assert!((result.x[0] - 6.0).abs() < 1e-5, "x={}", result.x[0]);
        assert!((result.x[1] - 4.0).abs() < 1e-5, "y={}", result.x[1]);
    }

    #[test]
    fn test_assignment_like_all_equalities() {
        // Mini assignment problem: 3 agents, 3 tasks
        // min c^T x  s.t. sum_j x_{ij} = 1 for each agent i
        //                  sum_i x_{ij} = 1 for each task j
        //                  0 <= x_{ij} <= 1
        // This mimics nug08-like structure (all equalities, binary variables)
        // Cost matrix: [[5,4,7],[6,7,3],[8,11,2]]
        // Variables: x00,x01,x02,x10,x11,x12,x20,x21,x22 (9 variables)
        // Constraints: 6 equalities (3 agent + 3 task)

        // CSC for the 9 columns:
        // x00: rows 0,3  x01: rows 0,4  x02: rows 0,5
        // x10: rows 1,3  x11: rows 1,4  x12: rows 1,5
        // x20: rows 2,3  x21: rows 2,4  x22: rows 2,5
        let col_ptrs = vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 18];
        let row_indices = vec![
            0, 3, // x00
            0, 4, // x01
            0, 5, // x02
            1, 3, // x10
            1, 4, // x11
            1, 5, // x12
            2, 3, // x20
            2, 4, // x21
            2, 5, // x22
        ];
        let values = vec![1.0; 18];
        let cost = vec![5.0, 4.0, 7.0, 6.0, 7.0, 3.0, 8.0, 11.0, 2.0];
        let col_lower = vec![0.0; 9];
        let col_upper = vec![1.0; 9];
        // All equalities: row_lower == row_upper == 1
        let row_lower = vec![1.0; 6];
        let row_upper = vec![1.0; 6];

        let solver = DualSimplexSolver::new(SimplexConfig {
            verbose: true,
            ..Default::default()
        });
        let result = solver.solve(
            6,
            9,
            &col_ptrs,
            &row_indices,
            &values,
            &cost,
            &col_lower,
            &col_upper,
            &row_lower,
            &row_upper,
        );

        eprintln!(
            "Assignment: {} obj={} iters={}",
            result.status, result.objective, result.iterations
        );
        for (i, &v) in result.x.iter().enumerate() {
            if v > 0.5 {
                eprintln!("  x[{}] = {}", i, v);
            }
        }

        assert_eq!(result.status, SimplexStatus::Optimal);
        // Optimal assignment: (0→1)=4, (1→2)=3, (2→0)... wait, let me check
        // Agent 0→Task 1 (cost 4), Agent 1→Task 2 (cost 3), Agent 2→Task 0 (cost 8) = 15
        // Agent 0→Task 0 (5), Agent 1→Task 2 (3), Agent 2→Task 1 (11) = 19
        // Agent 0→Task 1 (4), Agent 1→Task 0 (6), Agent 2→Task 2 (2) = 12  ← optimal
        assert!(
            (result.objective - 12.0).abs() < 1e-5,
            "obj={}",
            result.objective
        );
    }

    #[test]
    fn test_ge_constraints_with_equality() {
        // min 2x + y s.t. x+y=5, x>=2, y>=1, x,y>=0
        // CSC: col 0 (x) in rows [0,1], col 1 (y) in rows [0,2]
        // Optimal: x=2, y=3, obj=7
        let solver = DualSimplexSolver::new(SimplexConfig {
            verbose: true,
            ..Default::default()
        });
        let result = solver.solve(
            3,
            2,
            &[0, 2, 4],
            &[0, 1, 0, 2],
            &[1.0, 1.0, 1.0, 1.0],
            &[2.0, 1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[5.0, 2.0, 1.0],
            &[5.0, f64::INFINITY, f64::INFINITY],
        );

        eprintln!(
            "GE+eq: {} obj={} x={} y={} iters={}",
            result.status, result.objective, result.x[0], result.x[1], result.iterations
        );
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!(
            (result.objective - 7.0).abs() < 1e-5,
            "obj={}",
            result.objective
        );
    }

    #[test]
    fn test_bfrt_flip_update_matches_identity_basis_math() {
        // 2x2 LP with slack basis => B = I, so flip updates map directly to x_B.
        let num_rows = 2usize;
        let num_cols = 2usize;
        // A = [1 2; 3 4] in CSC
        let col_ptrs = vec![0, 2, 4];
        let row_indices = vec![0, 1, 0, 1];
        let values = vec![1.0, 3.0, 2.0, 4.0];
        let cost = vec![0.0, 0.0];
        let col_lower = vec![0.0, 0.0];
        let col_upper = vec![10.0, 5.0];
        let row_lower = vec![0.0, 0.0];
        let row_upper = vec![0.0, 0.0];

        let data = SimplexData::from_raw(
            num_rows,
            num_cols,
            &col_ptrs,
            &row_indices,
            &values,
            &cost,
            &col_lower,
            &col_upper,
            &row_lower,
            &row_upper,
        );
        let solver = DualSimplexSolver::with_defaults();
        let mut basis = crash::slack_basis(&data);
        let lu = solver
            .factorize_basis(&data, &basis)
            .expect("slack basis should factorize");

        // Nonbasics at lower, basics (slacks) at zero.
        basis.var_status[0] = VarStatus::AtLower;
        basis.var_status[1] = VarStatus::AtLower;
        let mut x_values = vec![0.0; data.num_total];
        let mut x_b = vec![0.0; data.num_rows];
        for (k, &bvar) in basis.basic_vars.iter().enumerate() {
            x_values[bvar] = x_b[k];
        }

        let flips = vec![(0usize, VarStatus::AtUpper), (1usize, VarStatus::AtUpper)];
        let mut ws = SolveWorkspace::new(data.num_rows);
        let mut timing = SimplexTiming::default();
        DualSimplexSolver::apply_bfrt_flips(
            &data,
            &lu,
            &mut basis,
            &mut x_values,
            &mut x_b,
            &flips,
            &mut ws,
            &mut timing,
        );

        // RHS change = -10*a0 - 5*a1 = [-20, -50], and B=I.
        assert!((x_b[0] - (-20.0)).abs() < 1e-10, "x_b[0]={}", x_b[0]);
        assert!((x_b[1] - (-50.0)).abs() < 1e-10, "x_b[1]={}", x_b[1]);
        assert_eq!(basis.var_status[0], VarStatus::AtUpper);
        assert_eq!(basis.var_status[1], VarStatus::AtUpper);
    }

    // ===================================================================
    // HiGHS test instance regression suite
    //
    // Expected values come from HiGHS v1.13.1 simplex on the same .mps
    // files. Time limits are generous for debug mode (5-10x slower than
    // release). When fixing the solver, ALL of these must pass before
    // moving on to Mittelmann benchmarks.
    //
    // To run: cargo test -p xepa-simplex -- highs_instance
    // Release: cargo test -p xepa-simplex --release -- highs_instance
    // ===================================================================

    /// Helper: load an MPS file from vendor/highs/check/instances/ and
    /// solve with the dual simplex. Returns None if file doesn't exist
    /// (keeps CI friendly when vendored HiGHS is absent).
    fn solve_highs_instance(name: &str, time_limit: f64) -> Option<SimplexResult> {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join(format!("../../vendor/highs/check/instances/{name}.mps"));
        if !inst.exists() {
            return None;
        }
        let parsed =
            xepa_core::mps::parse_mps_file(&inst).unwrap_or_else(|e| panic!("parse {name}: {e}"));
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        let solver = DualSimplexSolver::new(SimplexConfig {
            time_limit,
            ..Default::default()
        });
        Some(solver.solve_lp(&lp))
    }

    fn assert_optimal_obj(result: &SimplexResult, name: &str, expected: f64, rel_tol: f64) {
        let t = &result.timing;
        eprintln!(
            "{name}: {} obj={:.10e} iters={} time={:.3}s [fact={:.3}(n={} fill={} cycle={} stall={} degen={} noent={}) price={:.3} ratio={:.3} btran={:.3} ftran={:.3} update={:.3} degen_d={} degen_p={} flips={} cleanup={} expand={} dse_rej={}]",
            result.status,
            result.objective,
            result.iterations,
            result.solve_time.as_secs_f64(),
            t.factorization.as_secs_f64(),
            t.refactorize_count,
            t.ft_fail_count,
            t.anti_cycle_count,
            t.progress_stall_count,
            t.degenerate_stall_count,
            t.no_entering_count,
            t.pricing.as_secs_f64(),
            t.ratio_test.as_secs_f64(),
            t.btran.as_secs_f64(),
            t.ftran.as_secs_f64(),
            t.update.as_secs_f64(),
            t.degenerate_dual_count,
            t.degenerate_primal_count,
            t.total_bfrt_flips,
            t.cleanup_iterations,
            t.expand_shift_count,
            t.dse_reject_count,
        );
        assert_eq!(
            result.status,
            SimplexStatus::Optimal,
            "{name}: expected Optimal, got {:?}",
            result.status
        );
        let rel_err = (result.objective - expected).abs() / expected.abs().max(1.0);
        assert!(
            rel_err < rel_tol,
            "{name}: obj {:.10e} vs expected {:.10e} (rel error {:.2e} > {:.0e})",
            result.objective,
            expected,
            rel_err,
            rel_tol
        );
    }

    fn assert_infeasible(result: &SimplexResult, name: &str) {
        eprintln!(
            "{name}: {} obj={:.6e} iters={} time={:.3}s",
            result.status,
            result.objective,
            result.iterations,
            result.solve_time.as_secs_f64()
        );
        assert!(
            result.status == SimplexStatus::Infeasible,
            "{name}: expected Infeasible, got {:?}",
            result.status
        );
    }

    // --- Optimal instances (HiGHS objective as ground truth) ---

    #[test]
    fn highs_instance_afiro() {
        // 27 rows, 32 cols — tiny
        // HiGHS: Optimal, obj=-4.6475314286e+02, 6 iters, 0.00s
        let r = solve_highs_instance("afiro", 5.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "afiro", -4.6475314286e+02, 1e-6);
        }
    }

    #[test]
    fn highs_instance_adlittle() {
        // 56 rows, 97 cols — small
        // HiGHS: Optimal, obj=2.2549496316e+05, 87 iters, 0.00s
        let r = solve_highs_instance("adlittle", 5.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "adlittle", 2.2549496316e+05, 1e-6);
        }
    }

    #[test]
    fn highs_instance_blending() {
        // 74 rows, 83 cols — small
        // HiGHS: Optimal, obj=-3.2000000000e+03, 3 iters, 0.00s
        let r = solve_highs_instance("blending", 5.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "blending", -3.2e+03, 1e-6);
        }
    }

    #[test]
    fn highs_instance_avgas() {
        // 8 rows, 8 cols — tiny
        // HiGHS: Optimal, obj=-7.7500000000e+00, 6 iters, 0.00s
        let r = solve_highs_instance("avgas", 5.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "avgas", -7.75e+00, 1e-6);
        }
    }

    #[test]
    fn highs_instance_israel() {
        // 174 rows, 142 cols — small
        // HiGHS: Optimal, obj=-8.9664482186e+05, 133 iters, 0.00s
        let r = solve_highs_instance("israel", 10.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "israel", -8.9664482186e+05, 1e-6);
        }
    }

    #[test]
    fn highs_instance_e226() {
        // 223 rows, 282 cols — small-medium
        // HiGHS: Optimal, obj=-1.1638929066e+01, 335 iters, 0.00s
        let r = solve_highs_instance("e226", 30.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "e226", -1.1638929066e+01, 1e-4);
        }
    }

    #[test]
    fn highs_instance_scrs8() {
        // 490 rows, 1169 cols — medium
        // HiGHS: Optimal, obj=9.0429695380e+02, 361 iters, 0.00s
        let r = solve_highs_instance("scrs8", 30.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "scrs8", 9.0429695380e+02, 1e-4);
        }
    }

    #[test]
    fn highs_instance_standata() {
        // 359 rows, 1075 cols — medium
        // HiGHS: Optimal, obj=1.2576995000e+03, 37 iters, 0.00s
        let r = solve_highs_instance("standata", 10.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "standata", 1.2576995e+03, 1e-6);
        }
    }

    #[test]
    fn highs_instance_standmps() {
        // 467 rows, 1075 cols — medium
        // HiGHS: Optimal, obj=1.4060175000e+03, 163 iters, 0.00s
        let r = solve_highs_instance("standmps", 30.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "standmps", 1.4060175e+03, 1e-6);
        }
    }

    #[test]
    fn highs_instance_etamacro() {
        // 400 rows, 688 cols — medium
        // HiGHS: Optimal, obj=-7.5571523330e+02, 419 iters, 0.00s
        let r = solve_highs_instance("etamacro", 30.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "etamacro", -7.5571523330e+02, 1e-4);
        }
    }

    #[test]
    fn highs_instance_shell() {
        // 536 rows, 1775 cols — medium
        // HiGHS: Optimal, obj=1.2088253460e+09, 325 iters, 0.01s
        let r = solve_highs_instance("shell", 30.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "shell", 1.2088253460e+09, 1e-4);
        }
    }

    #[test]
    fn highs_instance_stair() {
        // 356 rows, 467 cols — medium (LP relaxation of MIP)
        // HiGHS: Optimal, obj=-2.5126695119e+02, 291 iters, 0.01s
        let r = solve_highs_instance("stair", 30.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "stair", -2.5126695119e+02, 1e-4);
        }
    }

    #[test]
    fn highs_instance_25fv47() {
        // 821 rows, 1571 cols — medium-large
        // HiGHS: Optimal, obj=5.5018458883e+03, 2583 iters, 0.06s
        let r = solve_highs_instance("25fv47", 120.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "25fv47", 5.5018458883e+03, 1e-4);
        }
    }

    #[test]
    fn highs_instance_80bau3b() {
        // 2262 rows, 9799 cols — large
        // HiGHS: Optimal, obj=9.8722419241e+05, 3097 iters, 0.05s
        let r = solve_highs_instance("80bau3b", 120.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "80bau3b", 9.8722419241e+05, 1e-4);
        }
    }

    #[test]
    fn highs_instance_greenbea() {
        // 2392 rows, 5405 cols — large
        // HiGHS: Optimal, obj=-7.2555248130e+07, 2524 iters, 0.09s
        // DEFERRED: requires AMD/COLAMD fill-reducing ordering in Markowitz LU.
        // Without it, LU fill-in causes FTRAN garbage → basis corruption → cycling.
        let r = solve_highs_instance("greenbea", 120.0);
        if let Some(r) = r {
            assert_optimal_obj(&r, "greenbea", -7.2555248130e+07, 1e-4);
        }
    }

    // primal1 is a QP (has QUADOBJ section), not an LP — removed from LP test suite.

    // --- Infeasible instances ---

    #[test]
    fn highs_instance_galenet() {
        // 8 rows, 14 cols — tiny, infeasible
        // HiGHS: Infeasible, 0 iters, 0.00s
        let r = solve_highs_instance("galenet", 30.0);
        if let Some(r) = r {
            assert_infeasible(&r, "galenet");
        }
    }

    #[test]
    fn highs_instance_bgetam() {
        // 400 rows, 2322 cols — medium, infeasible
        // HiGHS: Infeasible, 9 iters, 0.00s
        let r = solve_highs_instance("bgetam", 60.0);
        if let Some(r) = r {
            assert_infeasible(&r, "bgetam");
        }
    }

    #[test]
    fn highs_instance_gams10am() {
        // 114 rows, 171 cols — small, infeasible
        // HiGHS: Infeasible, 0 iters (presolved), 0.00s
        let r = solve_highs_instance("gams10am", 10.0);
        if let Some(r) = r {
            assert_infeasible(&r, "gams10am");
        }
    }

    #[test]
    fn highs_instance_refinery() {
        // 323 rows, 464 cols — medium, infeasible
        // HiGHS: Infeasible, 227 iters, 0.00s
        let r = solve_highs_instance("refinery", 30.0);
        if let Some(r) = r {
            assert_infeasible(&r, "refinery");
        }
    }

    /// Regression test: MPS objective offset (N-row RHS) must be included in
    /// the final objective value. Without this, e226 reports obj=-18.75 instead
    /// of the correct -11.64 (difference = 7.113 = the N-row RHS offset).
    #[test]
    fn test_regression_obj_offset_from_mps() {
        // Simple LP:  min x1 + 4*x2 + offset
        //   s.t. 2*x1 + x2 <= 10
        //        x1 in [0,5], x2 in [0,inf)
        // Without offset: optimal at x1=0, x2=0, obj=0.0
        // With offset of 42.5 (from N-row RHS = -42.5): obj should be 42.5
        let mps_str = "\
NAME  offset_regression
ROWS
 N  obj
 L  c1
COLUMNS
    x1  obj  1.0  c1  2.0
    x2  obj  4.0  c1  1.0
RHS
    rhs  obj  -42.5  c1  10.0
BOUNDS
 UP  bnd  x1  5.0
ENDATA
";
        let parsed = xepa_core::mps::parse_mps_str(mps_str).unwrap();
        assert!(
            (parsed.obj_offset - 42.5).abs() < 1e-12,
            "parsed obj_offset should be 42.5, got {}",
            parsed.obj_offset,
        );

        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        assert!(
            (lp.offset - 42.5).abs() < 1e-12,
            "LpProblem offset should be 42.5, got {}",
            lp.offset,
        );

        let solver = DualSimplexSolver::new(SimplexConfig {
            use_perturbation: false,
            ..Default::default()
        });
        let result = solver.solve_lp(&lp);
        assert_eq!(result.status, SimplexStatus::Optimal);
        // Optimal is x1=0, x2=0, obj = 0 + 42.5 = 42.5
        assert!(
            (result.objective - 42.5).abs() < 1e-6,
            "objective should include offset: expected 42.5, got {}",
            result.objective,
        );
    }

    // ===================================================================
    // Mittelmann LP benchmark test suite
    //
    // 47 instances from Hans Mittelmann's LP benchmark at plato.asu.edu.
    // Files are in benchmarks/mittelmann/instances/{name}.mps.gz.
    //
    // 32 instances use standard MPS format (parseable now).
    // Convert encoded instances to standard MPS before testing.
    //
    // Reference objectives from HiGHS v1.13.1 on the same hardware.
    // All tests are #[ignore] until our simplex can solve them.
    // As the solver improves, un-ignore tests one by one.
    //
    // To run all (including ignored): cargo test -p xepa-simplex --release -- mittelmann --ignored
    // To run only currently-passing: cargo test -p xepa-simplex --release -- mittelmann
    // ===================================================================

    /// Helper: load an MPS file from benchmarks/mittelmann/instances/ and
    /// solve with the dual simplex. Returns None if file doesn't exist.
    fn solve_mittelmann_instance(name: &str, time_limit: f64) -> Option<SimplexResult> {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join(format!(
            "../../benchmarks/mittelmann/instances/{name}.mps.gz"
        ));
        if !inst.exists() {
            eprintln!("{name}: instance file not found, skipping");
            return None;
        }
        let parsed = match xepa_core::mps::parse_mps_file(&inst) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{name}: parse error (may be EMPS format): {e}");
                return None;
            }
        };
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        let solver = DualSimplexSolver::new(SimplexConfig {
            time_limit,
            ..Default::default()
        });
        Some(solver.solve_lp(&lp))
    }

    fn assert_mittelmann_result(
        result: &SimplexResult,
        name: &str,
        expected_obj: f64,
        rel_tol: f64,
    ) {
        let t = &result.timing;
        eprintln!(
            "{name}: {} obj={:.10e} iters={} time={:.3}s [fact={:.3}(n={} fill={}) price={:.3} ratio={:.3} btran={:.3} ftran={:.3} update={:.3}]",
            result.status,
            result.objective,
            result.iterations,
            result.solve_time.as_secs_f64(),
            t.factorization.as_secs_f64(),
            t.refactorize_count,
            t.ft_fail_count,
            t.pricing.as_secs_f64(),
            t.ratio_test.as_secs_f64(),
            t.btran.as_secs_f64(),
            t.ftran.as_secs_f64(),
            t.update.as_secs_f64(),
        );
        assert_eq!(
            result.status,
            SimplexStatus::Optimal,
            "{name}: expected Optimal, got {:?}",
            result.status
        );
        let rel_err = (result.objective - expected_obj).abs() / expected_obj.abs().max(1.0);
        assert!(
            rel_err < rel_tol,
            "{name}: obj {:.10e} vs expected {:.10e} (rel error {:.2e} > {:.0e})",
            result.objective,
            expected_obj,
            rel_err,
            rel_tol
        );
    }

    // --- Standard MPS instances (32) — sorted by Mittelmann benchmark row count ---

    #[test]
    #[ignore] // Xepa simplex: TimeLimit at 120s
    fn mittelmann_qap15() {
        // 6331 rows, 22275 cols, 110700 nnz
        // HiGHS: 27s (Mittelmann HW) — our HiGHS v1.13.1 times out at 300s
        // Known optimal: 1.0409940410e+03
        let r = solve_mittelmann_instance("qap15", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "qap15", 1.0409940410e+03, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit at 120s
    fn mittelmann_scpm1() {
        // 5000 rows, 500000 cols, 6250000 nnz — wide problem
        // HiGHS: 106s (Mittelmann HW)
        // Known optimal: -2.1410000000e+01 (TBD verify)
        let r = solve_mittelmann_instance("scpm1", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "scpm1", -2.1410000000e+01, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit at 120s
    fn mittelmann_s250r10() {
        // 10963 rows, 273142 cols, 1572104 nnz
        // HiGHS: 27s (Mittelmann HW), our HiGHS: Optimal in ~27s
        // Reference obj from HiGHS: -1.7267704191e-01
        let r = solve_mittelmann_instance("s250r10", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "s250r10", -1.7267704191e-01, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: Infeasible at 71s (datt256 may have numerical issues)
    fn mittelmann_datt256() {
        // 11077 rows, 262144 cols, 1503732 nnz
        // HiGHS: 551s (Mittelmann HW)
        // Reference obj TBD
        let r = solve_mittelmann_instance("datt256", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "datt256", -6.8538199288e+04, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_s100() {
        // 14734 rows, 364417 cols, 2127672 nnz
        // HiGHS: 36s (Mittelmann HW)
        // Reference obj TBD
        let r = solve_mittelmann_instance("s100", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "s100", -2.1052000000e+00, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_a2864() {
        // 22117 rows, 200787 cols, 20078717 nnz — very dense
        // HiGHS: 4047s (Mittelmann HW) — extremely hard for simplex
        let r = solve_mittelmann_instance("a2864", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "a2864", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_neos5052403() {
        // 38269 rows, 32868 cols, 4898304 nnz
        // HiGHS: 24s (Mittelmann HW)
        let r = solve_mittelmann_instance("neos5052403", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "neos5052403", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_square41() {
        // 40161 rows, 62234 cols, 13628623 nnz — very dense
        // HiGHS: 37s (Mittelmann HW), our HiGHS: Optimal obj=8.8396124865e+00
        let r = solve_mittelmann_instance("square41", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "square41", 8.8396124865e+00, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_ex10() {
        // 69609 rows, 17680 cols, 1179680 nnz
        // HiGHS: 49s (Mittelmann HW), our HiGHS: Optimal obj=1.0000000000e+02
        let r = solve_mittelmann_instance("ex10", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "ex10", 1.0000000000e+02, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_s82() {
        // 87878 rows, 1690631 cols, 7022608 nnz — very wide
        // HiGHS: 354s (Mittelmann HW)
        let r = solve_mittelmann_instance("s82", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "s82", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_neos_3025225() {
        // 91572 rows, 69846 cols, 9357951 nnz
        // HiGHS: 102s (Mittelmann HW)
        let r = solve_mittelmann_instance("neos-3025225", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "neos-3025225", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_rail02() {
        // 95791 rows, 270869 cols, 756228 nnz
        // HiGHS: 58s (Mittelmann HW)
        let r = solve_mittelmann_instance("rail02", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "rail02", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_irish_e() {
        // 104260 rows, 61728 cols, 538809 nnz
        // HiGHS: Optimal obj=2.5462545633e+06, 86602 iters, 154s (our HW)
        let r = solve_mittelmann_instance("irish-e", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "irish-e", 2.5462545633e+06, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_shs1023() {
        // 133944 rows, 444625 cols, 1044725 nnz
        // HiGHS: 116s (Mittelmann HW)
        let r = solve_mittelmann_instance("shs1023", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "shs1023", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_psched3_3() {
        // 266228 rows, 79555 cols, 1062480 nnz
        // HiGHS: 105s (Mittelmann HW)
        let r = solve_mittelmann_instance("psched3-3", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "psched3-3", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_stp3d() {
        // 159488 rows, 204880 cols, 662128 nnz
        // HiGHS: 50s (Mittelmann HW)
        let r = solve_mittelmann_instance("stp3d", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "stp3d", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_support10() {
        // 165685 rows, 14770 cols, 551152 nnz
        // HiGHS: 52s (Mittelmann HW) — our HiGHS times out at 300s (simplex)
        let r = solve_mittelmann_instance("support10", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "support10", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_savsched1() {
        // 295990 rows, 328575 cols, 1846351 nnz
        // HiGHS: 91s (Mittelmann HW)
        let r = solve_mittelmann_instance("savsched1", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "savsched1", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_rmine15() {
        // 358395 rows, 42438 cols, 879732 nnz
        // HiGHS: 177s (Mittelmann HW)
        let r = solve_mittelmann_instance("rmine15", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "rmine15", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_graph40_40() {
        // 360900 rows, 102600 cols, 1260900 nnz
        // HiGHS: 814s (Mittelmann HW)
        let r = solve_mittelmann_instance("graph40-40", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "graph40-40", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_neos_5251015() {
        // 486531 rows, 136971 cols, 1955388 nnz
        // HiGHS: 574s (Mittelmann HW)
        let r = solve_mittelmann_instance("neos-5251015", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "neos-5251015", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_woodlands09() {
        // 194599 rows, 382147 cols, 2646003 nnz
        // HiGHS: 368s (Mittelmann HW), our HiGHS: Optimal obj=0.0
        let r = solve_mittelmann_instance("woodlands09", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "woodlands09", 0.0, 1e-4);
        }
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_fhnw_bin1() {
        // 772872 rows, 1141653 cols, 8611326 nnz — very large
        // HiGHS: 2912s (Mittelmann HW)
        let r = solve_mittelmann_instance("fhnw-bin1", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "fhnw-bin1", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_tpl_tub_ws16() {
        // 1154615 rows, 747691 cols, 4720567 nnz — very large
        // HiGHS: 400s (Mittelmann HW)
        let r = solve_mittelmann_instance("tpl-tub-ws16", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "tpl-tub-ws16", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_dlr1() {
        // 1735470 rows, 9121907 cols, 18365107 nnz — huge
        // HiGHS: 246s (Mittelmann HW)
        let r = solve_mittelmann_instance("dlr1", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "dlr1", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    #[allow(non_snake_case)]
    fn mittelmann_Primal2_1000() {
        // 1299380 rows, 2559380 cols, 5498140 nnz — huge
        // HiGHS: times out (Mittelmann HW)
        let r = solve_mittelmann_instance("Primal2_1000", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "Primal2_1000", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    #[allow(non_snake_case)]
    fn mittelmann_L2CTA3D() {
        // 210000 rows, 10000000 cols, 30000000 nnz — extremely wide
        // HiGHS: memory limit (Mittelmann HW)
        let r = solve_mittelmann_instance("L2CTA3D", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "L2CTA3D", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    #[allow(non_snake_case)]
    fn mittelmann_Dual2_5000() {
        // 30000600 rows, 33050602 cols, 93001800 nnz — largest instance
        // HiGHS: times out (Mittelmann HW)
        let r = solve_mittelmann_instance("Dual2_5000", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "Dual2_5000", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_thk_48() {
        // 6366377 rows, 8609262 cols, 27802878 nnz — huge
        // HiGHS: times out (Mittelmann HW), COPT: 4957s
        let r = solve_mittelmann_instance("thk_48", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "thk_48", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_thk_63() {
        // 5694387 rows, 7701112 cols, 21592414 nnz — huge
        // HiGHS: times out (Mittelmann HW), COPT: 213s
        let r = solve_mittelmann_instance("thk_63", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "thk_63", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit
    fn mittelmann_dlr2() {
        // 7132926 rows, 38868107 cols, 78091589 nnz — huge
        // HiGHS: 5023s (Mittelmann HW)
        let r = solve_mittelmann_instance("dlr2", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "dlr2", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore] // Xepa simplex: TimeLimit; set-cover uses Free MPS format
    fn mittelmann_set_cover() {
        // 10000 rows, 1102008 cols, 20442268 nnz — wide
        // HiGHS: 4798s (Mittelmann HW)
        let r = solve_mittelmann_instance("set-cover", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "set-cover", 0.0, 1e-4);
        } // obj TBD
    }

    // --- Encoded instances require conversion to standard MPS ---

    #[test]
    #[ignore]
    fn mittelmann_fome13() {
        // 48569 rows, 97840 cols, 334984 nnz
        // HiGHS: 19s (Mittelmann HW) — one of the easier instances
        let r = solve_mittelmann_instance("fome13", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "fome13", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_nug08_3rd() {
        // 19728 rows, 20448 cols, 139008 nnz
        // HiGHS: 345s (Mittelmann HW)
        let r = solve_mittelmann_instance("nug08-3rd", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "nug08-3rd", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_cont1() {
        // 160793 rows, 250998 cols, 399991 nnz
        // HiGHS: 421s (Mittelmann HW)
        let r = solve_mittelmann_instance("cont1", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "cont1", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_cont11() {
        // 160793 rows, 80396 cols, 439989 nnz
        // HiGHS: 528s (Mittelmann HW)
        let r = solve_mittelmann_instance("cont11", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "cont11", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    #[allow(non_snake_case)]
    fn mittelmann_Linf_520c() {
        // 93326 rows, 69004 cols, 566193 nnz
        // HiGHS: times out (Mittelmann HW)
        let r = solve_mittelmann_instance("Linf_520c", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "Linf_520c", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_bdry2() {
        // 376500 rows, 250998 cols, 1500003 nnz
        // HiGHS: times out (Mittelmann HW)
        let r = solve_mittelmann_instance("bdry2", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "bdry2", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_neos3() {
        // 512209 rows, 6624 cols, 1542816 nnz
        // HiGHS: 361s (Mittelmann HW)
        let r = solve_mittelmann_instance("neos3", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "neos3", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_neos() {
        // 479120 rows, 36786 cols, 1084461 nnz
        // HiGHS: 196s (Mittelmann HW)
        let r = solve_mittelmann_instance("neos", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "neos", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_ns1687037() {
        // 50622 rows, 43749 cols, 1406739 nnz
        // HiGHS: 313s (Mittelmann HW)
        let r = solve_mittelmann_instance("ns1687037", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "ns1687037", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_ns1688926() {
        // 32768 rows, 16587 cols, 1712128 nnz
        // HiGHS: times out (Mittelmann HW)
        let r = solve_mittelmann_instance("ns1688926", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "ns1688926", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_pds_100() {
        // 156244 rows, 505360 cols, 1390539 nnz
        // HiGHS: 84s (Mittelmann HW)
        let r = solve_mittelmann_instance("pds-100", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "pds-100", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    fn mittelmann_rail4284() {
        // 4284 rows, 1092610 cols, 12372358 nnz — very wide
        // HiGHS: 151s (Mittelmann HW)
        let r = solve_mittelmann_instance("rail4284", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "rail4284", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    #[allow(non_snake_case)]
    fn mittelmann_stormG2_1000() {
        // 528186 rows, 1259121 cols, 4228817 nnz — very large
        // HiGHS: 147s (Mittelmann HW)
        let r = solve_mittelmann_instance("stormG2_1000", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "stormG2_1000", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    #[allow(non_snake_case)]
    fn mittelmann_L1_sixm() {
        // 986069 rows, 428032 cols, 4280320 nnz — very large
        // HiGHS: 114s (Mittelmann HW, labeled L1_sixm250obs)
        let r = solve_mittelmann_instance("L1_sixm", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "L1_sixm", 0.0, 1e-4);
        } // obj TBD
    }

    #[test]
    #[ignore]
    #[allow(non_snake_case)]
    fn mittelmann_L1_sixm1000obs() {
        // 3082940 rows, 1426256 cols, 14262560 nnz — huge
        // HiGHS: memory limit (Mittelmann HW)
        let r = solve_mittelmann_instance("L1_sixm1000obs", 900.0);
        if let Some(r) = r {
            assert_mittelmann_result(&r, "L1_sixm1000obs", 0.0, 1e-4);
        } // obj TBD
    }
}
