//! Xepa Presolve -- advanced LP/MIP problem reduction engine.
//!
//! Implements a multi-pass presolve pipeline that reduces LP/MIP problems
//! by removing redundant rows/columns, tightening bounds, and substituting
//! variables. All reductions are recorded in a postsolve stack so that
//! solutions to the reduced problem can be lifted back to the original space.
//!
//! # Architecture
//!
//! The presolver operates on an internal [`PresolveProblem`] representation
//! that maintains both row-oriented and column-oriented views of the constraint
//! matrix for efficient scanning. Deleted rows and columns are tracked via
//! boolean masks. Live degrees are maintained along incident entries.
//!
//! Each pass applies a series of reduction rules until convergence (no changes
//! in a full pass) or a maximum pass count is reached.

pub mod aggregation;
pub mod bound_tightening;
pub mod box_optimum;
mod clique;
mod dominance;
mod dual_infer;
mod equality;
mod exact;
pub mod factor_sums;
pub mod handoff;
pub mod implications;
mod parallel;
mod parallel_cols;
pub mod probing;
mod recovery;
mod residues;
mod sparsify;
mod unit;
mod worklist;

pub use handoff::{PresolveHandoff, VarBound};
pub use recovery::RecoveredBasis;

use xepa_core::{CscMatrix, Integrality, LpProblem, ObjSense};

// ---------------------------------------------------------------------------
// Numerical tolerances
// ---------------------------------------------------------------------------

/// Numerical tolerance for feasibility and pivot checks. A nonzero matrix
/// coefficient may have a large effect even below this tolerance.
pub const FEAS_TOL: f64 = 1e-10;

/// Bound comparison tolerance: bounds closer than this are considered equal.
pub const BOUND_TOL: f64 = 1e-8;

/// Maximum number of presolve passes before giving up.
pub const MAX_PASSES: usize = 50;

/// Infinity threshold: values with magnitude above this are treated as infinite.
pub const INF_BOUND: f64 = 1e20;

// ---------------------------------------------------------------------------
// Presolve statistics
// ---------------------------------------------------------------------------

/// Presolve statistics tracking what reductions were performed.
#[derive(Debug, Default, Clone)]
pub struct PresolveStats {
    pub rows_removed: usize,
    pub cols_removed: usize,
    pub nonzeros_removed: usize,
    pub nonzeros_added: usize,
    /// Stopped at a safe boundary between complete transformations.
    pub interrupted: bool,
    pub bounds_tightened: usize,
    /// Continuous sides independently proved redundant after propagation.
    pub redundant_faces: usize,
    pub passes: usize,
    pub variables_fixed: usize,
    pub singleton_rows: usize,
    pub doubleton_equations: usize,
    pub empty_rows: usize,
    pub parallel_rows: usize,
    pub dominated_cols: usize,
    pub free_col_singletons: usize,
    pub redundant_rows: usize,
    pub singleton_cols: usize,
    pub implied_free_cols: usize,
    pub forcing_rows: usize,
    pub aggregations: usize,
    pub implied_integer_bounds: usize,
    pub parity_bounds: usize,
    pub clique_fixings: usize,
    pub clique_rows_removed: usize,
    pub strengthened_rows: usize,
    pub lattice_rows: usize,
    pub integer_pivots: usize,
    pub sparsified_nonzeros: usize,
    pub parallel_columns: usize,
    pub merged_columns: usize,
    pub binary_substitutions: usize,
    pub price_fixings: usize,
}

// ---------------------------------------------------------------------------
// Internal problem representation
// ---------------------------------------------------------------------------

/// A single nonzero entry in the constraint matrix.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    pub row: usize,
    pub col: usize,
    pub val: f64,
}

#[derive(Debug, Clone)]
struct DirtyRows {
    // Propagation can consume its queue before the next integer pass.
    // Keep independent flags so those reductions see every domain edit.
    integer: Vec<bool>,
    queued: Vec<bool>,
    rows: Vec<usize>,
}

impl DirtyRows {
    fn push(&mut self, i: usize) {
        if let Some(flag) = self.integer.get_mut(i) {
            *flag = true;
        }
        if !std::mem::replace(&mut self.queued[i], true) {
            self.rows.push(i);
        }
    }
}

/// Internal mutable problem representation for presolve.
///
/// Maintains linked-list-style row and column views via index vectors.
/// Deletions are tracked by boolean masks so physical compaction only
/// happens once at the end.
#[derive(Debug, Clone)]
pub struct PresolveProblem {
    /// Optional wall deadline for long scans within a single reduction.
    pub deadline: Option<std::time::Instant>,
    /// Original number of rows.
    pub nrows: usize,
    /// Original number of columns.
    pub ncols: usize,

    /// All nonzero entries (some may be invalidated via row/col deletion).
    pub entries: Vec<Entry>,
    // Cumulative gross and positive net fill, never reset at a pass boundary.
    fill_left: usize,
    growth_left: usize,
    // Only the multi-pass driver maintains the propagation queue.
    dirty: Option<DirtyRows>,
    // Filled lazily in the driver. Avoid caching on the low-level API
    // where callers may edit bound vectors directly between reductions.
    activities: Vec<(f64, f64)>,
    workers: usize,
    row_degree: worklist::Degrees<3>,
    col_degree: worklist::Degrees<2>,
    changed_bounds: Option<worklist::IndexSet>,

    /// For each row, the list of indices into `entries`.
    pub row_entries: Vec<Vec<usize>>,
    /// For each column, the list of indices into `entries`.
    pub col_entries: Vec<Vec<usize>>,

    /// Whether row i has been deleted.
    pub row_deleted: Vec<bool>,
    /// Whether column j has been deleted.
    pub col_deleted: Vec<bool>,

    /// Objective coefficients (length ncols).
    pub cost: Vec<f64>,

    /// Variable lower bounds (length ncols).
    pub col_lower: Vec<f64>,
    /// Variable upper bounds (length ncols).
    pub col_upper: Vec<f64>,

    /// Constraint lower bounds (length nrows).
    pub row_lower: Vec<f64>,
    /// Constraint upper bounds (length nrows).
    pub row_upper: Vec<f64>,

    /// Integrality type for each variable.
    pub integrality: Vec<Integrality>,

    /// Optimization direction.
    pub obj_sense: ObjSense,
    /// Constant offset added to objective.
    pub obj_offset: f64,

    /// Column names (may be empty).
    pub col_names: Vec<String>,
    /// Row names (may be empty).
    pub row_names: Vec<String>,

    /// Problem name.
    pub name: String,
}

impl PresolveProblem {
    #[inline]
    fn check_time(&self, index: usize) -> Result<(), PresolveError> {
        if index % 1024 == 0
            && (xepa_core::execution::cancelled()
                || self
                    .deadline
                    .is_some_and(|t| std::time::Instant::now() >= t))
        {
            return Err(PresolveError::TimeLimit);
        }
        Ok(())
    }

    /// Build an internal representation from an [`LpProblem`].
    pub fn from_lp(lp: &LpProblem) -> Self {
        let nrows = lp.num_rows;
        let ncols = lp.num_cols;

        let mut entries = Vec::with_capacity(lp.a_matrix.nnz());
        let mut row_entries: Vec<Vec<usize>> = vec![Vec::new(); nrows];
        let mut col_entries: Vec<Vec<usize>> = vec![Vec::new(); ncols];

        let mut row_degree = vec![0; nrows];
        let mut col_degree = vec![0; ncols];
        // Walk the CSC matrix and build the entry list.
        for j in 0..ncols {
            let (rows, vals) = lp.a_matrix.col_slice(j);
            col_entries[j].reserve_exact(rows.len());
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                if v != 0. {
                    row_degree[r] += 1;
                    col_degree[j] += 1;
                }
                let idx = entries.len();
                entries.push(Entry {
                    row: r,
                    col: j,
                    val: v,
                });
                row_entries[r].push(idx);
                col_entries[j].push(idx);
            }
        }

        PresolveProblem {
            deadline: None,
            dirty: None,
            activities: Vec::new(),
            workers: 1,
            row_degree: worklist::Degrees::new(row_degree),
            col_degree: worklist::Degrees::new(col_degree),
            changed_bounds: None,
            nrows,
            ncols,
            fill_left: entries.len() / 2,
            growth_left: entries.len() / 100,
            entries,
            row_entries,
            col_entries,
            row_deleted: vec![false; nrows],
            col_deleted: vec![false; ncols],
            cost: lp.cost.clone(),
            col_lower: lp.col_lower.clone(),
            col_upper: lp.col_upper.clone(),
            row_lower: lp.row_lower.clone(),
            row_upper: lp.row_upper.clone(),
            integrality: lp.integrality.clone(),
            obj_sense: lp.sense,
            obj_offset: lp.offset,
            col_names: lp.col_names.clone(),
            row_names: lp.row_names.clone(),
            name: lp.name.clone(),
        }
    }

    /// Number of active (non-deleted) nonzeros in a given row.
    pub fn row_nnz(&self, i: usize) -> usize {
        self.row_degree.counts[i]
    }

    pub fn col_nnz(&self, j: usize) -> usize {
        self.col_degree.counts[j]
    }

    fn bounds_changed(&mut self, j: usize) {
        if let Some(changed) = &mut self.changed_bounds {
            changed.set(j, true);
        }
        if self.activities.is_empty() && self.dirty.is_none() {
            return;
        }
        for &e in &self.col_entries[j] {
            let i = self.entries[e].row;
            if self.row_deleted[i] {
                continue;
            }
            if let Some(dirty) = &mut self.dirty {
                dirty.push(i);
            }
            if let Some(pair) = self.activities.get_mut(i) {
                pair.0 = f64::NAN;
            }
        }
    }

    /// Recompute only affected rows, in their original summation order.
    /// Repeated subtract/add updates would accumulate roundoff near a
    /// forcing or infeasibility threshold.
    fn activity(&mut self, i: usize) -> (f64, f64) {
        if let Some(&pair) = self.activities.get(i)
            && !pair.0.is_nan()
        {
            return pair;
        }
        let (min, max) = parallel::activity(self, i);
        if let Some(pair) = self.activities.get_mut(i) {
            *pair = (min, max);
        }
        (min, max)
    }

    fn col_iter(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.col_entries[j].iter().filter_map(move |&k| {
            let e = self.entries[k];
            (!self.row_deleted[e.row] && e.val != 0.).then_some((e.row, e.val))
        })
    }

    fn row_iter(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.row_entries[i].iter().filter_map(move |&k| {
            let e = self.entries[k];
            (!self.col_deleted[e.col] && e.val != 0.).then_some((e.col, e.val))
        })
    }

    pub fn active_row_entries(&self, i: usize) -> Vec<(usize, f64)> {
        if self.row_deleted[i] {
            return Vec::new();
        }
        self.row_iter(i).collect()
    }

    /// Get active entries for a column.
    pub fn active_col_entries(&self, j: usize) -> Vec<(usize, f64)> {
        if self.col_deleted[j] {
            return Vec::new();
        }
        self.col_iter(j).collect()
    }

    pub fn delete_row(&mut self, i: usize) {
        if std::mem::replace(&mut self.row_deleted[i], true) {
            return;
        }
        self.row_degree.update(i, None);
        for &k in &self.row_entries[i] {
            let e = self.entries[k];
            if !self.col_deleted[e.col] && e.val != 0. {
                self.col_degree.change(e.col, false);
            }
        }
    }

    pub fn delete_col(&mut self, j: usize) {
        if std::mem::replace(&mut self.col_deleted[j], true) {
            return;
        }
        self.col_degree.update(j, None);
        for &k in &self.col_entries[j] {
            let e = self.entries[k];
            if !self.row_deleted[e.row] && e.val != 0. {
                self.row_degree.change(e.row, false);
                if let Some(dirty) = &mut self.dirty {
                    dirty.push(e.row);
                }
                if let Some(pair) = self.activities.get_mut(e.row) {
                    pair.0 = f64::NAN;
                }
            }
        }
    }

    /// Remove a specific entry from both the row and column index lists.
    /// The entry is still present in `entries` but won't be found via
    /// `active_row_entries`/`active_col_entries` once its row or column
    /// is deleted.
    pub fn remove_entry_from_indices(&mut self, eidx: usize) {
        let e = self.entries[eidx];
        self.update_entry_val(eidx, 0.);
        self.row_entries[e.row].retain(|&x| x != eidx);
        self.col_entries[e.col].retain(|&x| x != eidx);
    }

    /// Update the value of an entry in the matrix.
    pub fn update_entry_val(&mut self, eidx: usize, new_val: f64) {
        let e = self.entries[eidx];
        self.entries[eidx].val = new_val;
        if self.row_deleted[e.row] || self.col_deleted[e.col] {
            return;
        }
        if let Some(dirty) = &mut self.dirty {
            dirty.push(e.row);
        }
        if let Some(pair) = self.activities.get_mut(e.row) {
            pair.0 = f64::NAN;
        }
        if (e.val == 0.) != (new_val == 0.) {
            self.row_degree.change(e.row, new_val != 0.);
            self.col_degree.change(e.col, new_val != 0.);
        }
    }

    /// Add a new entry to the matrix.
    pub fn add_entry(&mut self, row: usize, col: usize, val: f64) -> usize {
        let idx = self.entries.len();
        self.entries.push(Entry { row, col, val: 0. });
        self.update_entry_val(idx, val);
        self.row_entries[row].push(idx);
        self.col_entries[col].push(idx);
        idx
    }

    /// Check if a bound value represents infinity.
    #[inline]
    pub fn is_inf(v: f64) -> bool {
        v >= INF_BOUND || v == f64::INFINITY
    }

    /// Check if a bound value represents negative infinity.
    #[inline]
    pub fn is_neg_inf(v: f64) -> bool {
        v <= -INF_BOUND || v == f64::NEG_INFINITY
    }

    /// Convert back to an [`LpProblem`] with only the active rows and columns.
    pub fn to_lp(&self) -> LpProblem {
        // Build mappings from old indices to new (compressed) indices.
        let new_ncols = self.active_cols();

        let mut row_map = vec![usize::MAX; self.nrows];
        let mut new_row = 0usize;
        for i in 0..self.nrows {
            if !self.row_deleted[i] {
                row_map[i] = new_row;
                new_row += 1;
            }
        }
        let new_nrows = new_row;

        // Walk live columns directly. Sort and combine only columns
        // that have been extended or reordered by substitutions.
        let mut ptr = Vec::with_capacity(new_ncols + 1);
        let nnz: usize = self.row_degree.counts.iter().sum();
        let mut rows = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        ptr.push(0);
        for j in 0..self.ncols {
            if self.col_deleted[j] {
                continue;
            }
            for &k in &self.col_entries[j] {
                let e = self.entries[k];
                if !self.row_deleted[e.row] && e.val != 0. {
                    rows.push(row_map[e.row]);
                    values.push(e.val);
                }
            }
            ptr.push(rows.len());
        }
        let a_matrix = CscMatrix::compact_columns(ptr, rows, values, new_nrows);

        // Build compressed vectors.
        let mut cost = Vec::with_capacity(new_ncols);
        let mut col_lower = Vec::with_capacity(new_ncols);
        let mut col_upper = Vec::with_capacity(new_ncols);
        let mut integrality = Vec::with_capacity(new_ncols);
        let mut col_names = Vec::new();
        let has_col_names = !self.col_names.is_empty();

        for j in 0..self.ncols {
            if !self.col_deleted[j] {
                cost.push(self.cost[j]);
                col_lower.push(self.col_lower[j]);
                col_upper.push(self.col_upper[j]);
                integrality.push(self.integrality[j]);
                if has_col_names {
                    col_names.push(self.col_names[j].clone());
                }
            }
        }

        let mut row_lower = Vec::with_capacity(new_nrows);
        let mut row_upper = Vec::with_capacity(new_nrows);
        let mut row_names = Vec::new();
        let has_row_names = !self.row_names.is_empty();

        for i in 0..self.nrows {
            if !self.row_deleted[i] {
                row_lower.push(self.row_lower[i]);
                row_upper.push(self.row_upper[i]);
                if has_row_names {
                    row_names.push(self.row_names[i].clone());
                }
            }
        }

        LpProblem {
            name: self.name.clone(),
            num_rows: new_nrows,
            num_cols: new_ncols,
            a_matrix,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            offset: self.obj_offset,
            sense: self.obj_sense,
            col_names,
            row_names,
            integrality,
        }
    }

    /// Count active rows.
    pub fn active_rows(&self) -> usize {
        self.row_deleted.iter().filter(|&&d| !d).count()
    }

    /// Count active columns.
    pub fn active_cols(&self) -> usize {
        self.col_deleted.iter().filter(|&&d| !d).count()
    }
}

// ---------------------------------------------------------------------------
// Postsolve
// ---------------------------------------------------------------------------

/// A postsolve step records one reduction so it can be undone.
///
/// During postsolve, steps are applied in reverse order to lift a solution
/// of the reduced problem back to the original problem space.
#[derive(Debug, Clone)]
pub enum PostsolveStep {
    /// The retained coordinate represents x[keep] + scale * x[removed].
    ParallelColumns {
        keep: usize,
        removed: usize,
        scale: f64,
        kept: (f64, f64),
        other: (f64, f64),
    },
    /// Subtract `scale` times a retained equality from both sides.
    RowDifference {
        row: usize,
        pivot: usize,
        scale: f64,
    },
    /// Equality or complementation implied by binary domains and rows.
    BinaryLiteral {
        col: usize,
        representative: usize,
        complement: bool,
    },
    /// A variable was fixed at a value and removed.
    FixedVariable {
        /// Original column index.
        col: usize,
        /// Value the variable was fixed to.
        value: f64,
    },

    /// An empty row was removed (feasible, no nonzeros).
    EmptyRow {
        /// Original row index.
        row: usize,
    },

    /// A singleton row was removed (row with one nonzero).
    SingletonRow {
        old_lower: f64,
        old_upper: f64,
        /// Original row index.
        row: usize,
        /// The column that had the nonzero.
        col: usize,
        /// The coefficient value.
        coeff: f64,
    },

    /// A doubleton equality was used to substitute one variable.
    DoubletonEquation {
        /// Column at the time of elimination, before substitution.
        pivot_column: Vec<(usize, f64)>,
        old_lower_kept: f64,
        old_upper_kept: f64,
        /// Original row index of the equality constraint.
        row: usize,
        /// Column that was eliminated.
        col_elim: usize,
        /// Column that was kept.
        col_kept: usize,
        /// Coefficient of eliminated variable.
        coeff_elim: f64,
        /// Coefficient of kept variable.
        coeff_kept: f64,
        /// RHS of the equality.
        rhs: f64,
        /// Original cost of eliminated variable.
        cost_elim: f64,
        /// Original lower bound of eliminated variable.
        lower_elim: f64,
        /// Original upper bound of eliminated variable.
        upper_elim: f64,
    },

    /// A free column singleton was removed (unbounded variable with single
    /// constraint appearance that allows deducing optimal value).
    FreeColSingleton {
        /// Original column index.
        col: usize,
        /// Original row index of the constraint.
        row: usize,
        /// Coefficient in that row.
        coeff: f64,
        /// Cost coefficient.
        cost_j: f64,
        /// Chosen row activity after earlier reductions.
        rhs: f64,
        /// Other active columns and their coefficients at elimination.
        row_entries: Vec<(usize, f64)>,
    },

    /// A dominated column was fixed at a bound.
    DominatedColumn {
        /// Original column index.
        col: usize,
        /// Value the variable was fixed to.
        value: f64,
    },

    /// Parallel rows were merged; one was removed.
    ParallelRow {
        row_kept: usize,
        /// Row that was removed.
        row_removed: usize,
        /// Removed row coefficients divided by retained row coefficients.
        scale: f64,
        /// Which sides of the intersection came from the removed row,
        /// expressed in the retained row's orientation.
        lower_from_removed: bool,
        upper_from_removed: bool,
    },

    /// Packing constraints increased the minimum binary row activity.
    /// As with parity, an LP relaxation need not satisfy the deduction.
    CliqueFix {
        col: usize,
        row: usize,
        old_lower: f64,
        old_upper: f64,
    },

    /// An integral unit substitution with the pivot bounds retained.
    IntegerPivot {
        col: usize,
        row: usize,
        constant: f64,
        terms: Vec<(usize, f64)>,
    },
    /// Pairwise binary exclusions replaced by an at-most-one constraint.
    /// Primal coordinates are unchanged. LP prices need a fresh basis.
    CliqueMerge { row: usize, removed: Vec<usize> },
    /// An integer row was divided by a lattice GCD or had coefficients tightened.
    /// Primal coordinates are unchanged, but LP dual/basis lifting is invalid.
    IntegerRowModified { row: usize },
    /// A linear combination of integer equalities fixed the column residue.
    /// The primal value needs no correction. There is no LP price transfer.
    IntegerParity {
        col: usize,
        old_lower: f64,
        old_upper: f64,
        odd: bool,
    },

    /// Variable bounds were tightened (no postsolve needed for the variable
    /// value itself, but we record it for debugging).
    BoundTightened {
        row: usize,
        /// Column whose bounds were tightened.
        col: usize,
        /// Previous lower bound.
        old_lower: f64,
        /// Previous upper bound.
        old_upper: f64,
    },

    /// A redundant constraint was removed (dual reduction).
    ///
    /// The constraint's activity range was entirely within its bounds,
    /// so it could never be violated regardless of variable values.
    RedundantRow {
        /// Original row index.
        row: usize,
    },

    /// A singleton column was removed via implied-free substitution.
    ///
    /// The column appeared in exactly one row. If the row's other variables
    /// implied bounds that were within the column's explicit bounds, the column
    /// was treated as free and substituted out (removing both row and column).
    SingletonColumn {
        /// Original column index.
        col: usize,
        /// Original row index of the constraint.
        row: usize,
        /// Coefficient a_{ij} of this column in the row.
        coeff: f64,
        /// Cost coefficient c_j.
        cost_j: f64,
        /// Original column lower bound.
        col_lower: f64,
        /// Original column upper bound.
        col_upper: f64,
        /// Row entries (col, val) for all other variables in the row.
        row_entries: Vec<(usize, f64)>,
        /// Row lower bound.
        row_lower: f64,
        /// Row upper bound.
        row_upper: f64,
    },

    /// A forcing row was detected — all variables forced to specific bounds.
    ForcingRow {
        /// Original row index.
        row: usize,
        /// Variables fixed by this forcing row: (col, fixed_value).
        fixed_vars: Vec<(usize, f64)>,
    },

    /// An equality row with 3+ entries was used to substitute out an
    /// implied-free column (generalized doubleton equation).
    Aggregation {
        /// Column at the time of elimination, before substitution.
        pivot_column: Vec<(usize, f64)>,
        /// Column that was eliminated.
        col_elim: usize,
        /// Row used for substitution.
        row: usize,
        /// Coefficient of eliminated variable in the pivot row.
        coeff_elim: f64,
        /// RHS of the equality.
        rhs: f64,
        /// Original cost of eliminated variable.
        cost_elim: f64,
        /// Original lower bound of eliminated variable.
        lower_elim: f64,
        /// Original upper bound of eliminated variable.
        upper_elim: f64,
        /// Other entries in the pivot row: (col, coeff) excluding col_elim.
        row_entries: Vec<(usize, f64)>,
    },
}

// ---------------------------------------------------------------------------
// PresolveResult
// ---------------------------------------------------------------------------

/// Result of the presolve phase.
#[derive(Debug, Clone)]
pub struct PresolveResult {
    /// Width before any reductions, including the empty model.
    pub orig_ncols: usize,
    /// The reduced problem.
    pub reduced: LpProblem,
    /// Stack of postsolve steps (apply in reverse to recover full solution).
    pub postsolve_stack: Vec<PostsolveStep>,
    /// Statistics about what was done.
    pub stats: PresolveStats,
    /// Mapping from reduced column indices to original column indices.
    pub col_mapping: Vec<usize>,
    /// Mapping from reduced row indices to original row indices.
    pub row_mapping: Vec<usize>,
    /// Detected infeasibility during presolve (reduced problem is meaningless).
    pub infeasible: bool,
    /// Detected unboundedness during presolve.
    pub unbounded: bool,
}

impl PresolveResult {
    /// Extract live MIP structural handoff (VUB/VLB, `2n` complemented cliques,
    /// binary implications, and implied-integer flags) on the reduced problem.
    pub fn mip_handoff(&self) -> PresolveHandoff {
        if self.infeasible || self.unbounded || !self.reduced.is_mip() {
            return PresolveHandoff::default();
        }
        PresolveHandoff::extract(&self.reduced)
    }

    /// Recover the full-space solution from a reduced-space solution.
    ///
    /// `reduced_values` are the variable values for the reduced problem.
    /// Returns variable values in the original problem space.
    pub fn postsolve(&self, reduced_values: &[f64]) -> Vec<f64> {
        let mut values = vec![0.0; self.orig_ncols];

        // Place reduced solution values at their original positions.
        for (new_j, &orig_j) in self.col_mapping.iter().enumerate() {
            if new_j < reduced_values.len() {
                values[orig_j] = reduced_values[new_j];
            }
        }

        // Apply postsolve steps in reverse order.
        for step in self.postsolve_stack.iter().rev() {
            match step {
                PostsolveStep::ParallelColumns {
                    keep,
                    removed,
                    scale,
                    kept,
                    other,
                } => {
                    (values[*keep], values[*removed]) =
                        parallel_cols::split(values[*keep], *scale, *kept, *other);
                }
                PostsolveStep::BinaryLiteral {
                    col,
                    representative,
                    complement,
                } => {
                    let v = values[*representative];
                    values[*col] = if *complement { 1. - v } else { v };
                }
                PostsolveStep::FixedVariable { col, value } => {
                    values[*col] = *value;
                }
                PostsolveStep::DominatedColumn { col, value } => {
                    values[*col] = *value;
                }
                PostsolveStep::DoubletonEquation {
                    col_elim,
                    col_kept,
                    coeff_elim,
                    coeff_kept,
                    rhs,
                    ..
                } => {
                    // From: coeff_elim * x_elim + coeff_kept * x_kept = rhs
                    // => x_elim = (rhs - coeff_kept * x_kept) / coeff_elim
                    values[*col_elim] = (*rhs - *coeff_kept * values[*col_kept]) / *coeff_elim;
                }
                PostsolveStep::FreeColSingleton {
                    col,
                    coeff,
                    rhs,
                    row_entries,
                    ..
                } => {
                    let other: f64 = row_entries.iter().map(|&(k, a)| a * values[k]).sum();
                    values[*col] = (*rhs - other) / *coeff;
                }
                PostsolveStep::SingletonColumn {
                    col,
                    coeff,
                    col_lower,
                    col_upper,
                    row_entries,
                    row_lower,
                    row_upper,
                    ..
                } => {
                    // Reconstruct x_j from the row constraint.
                    // row: a_ij * x_j + sum_{k != j} a_ik * x_k in [row_lower, row_upper]
                    let other_sum: f64 = row_entries.iter().map(|&(c, a)| a * values[c]).sum();

                    // Compute the feasible range for x_j from this row.
                    let (feas_lo, feas_hi) = if row_lower.is_finite() && row_upper.is_finite() {
                        let v1 = (*row_lower - other_sum) / *coeff;
                        let v2 = (*row_upper - other_sum) / *coeff;
                        (v1.min(v2), v1.max(v2))
                    } else if row_lower.is_finite() {
                        let v = (*row_lower - other_sum) / *coeff;
                        if *coeff > 0.0 {
                            (v, f64::INFINITY)
                        } else {
                            (f64::NEG_INFINITY, v)
                        }
                    } else if row_upper.is_finite() {
                        let v = (*row_upper - other_sum) / *coeff;
                        if *coeff > 0.0 {
                            (f64::NEG_INFINITY, v)
                        } else {
                            (v, f64::INFINITY)
                        }
                    } else {
                        (f64::NEG_INFINITY, f64::INFINITY)
                    };

                    // Clamp to column bounds, then pick midpoint of feasible range.
                    let lo = feas_lo.max(*col_lower);
                    let hi = feas_hi.min(*col_upper);
                    values[*col] = if lo.is_finite() && hi.is_finite() {
                        (lo + hi) * 0.5
                    } else if lo.is_finite() {
                        lo
                    } else if hi.is_finite() {
                        hi
                    } else {
                        0.0
                    };
                }
                PostsolveStep::IntegerPivot {
                    col,
                    constant,
                    terms,
                    ..
                } => {
                    values[*col] = terms
                        .iter()
                        .fold(*constant, |v, &(k, b)| b.mul_add(values[k], v));
                }
                PostsolveStep::Aggregation {
                    col_elim,
                    coeff_elim,
                    rhs,
                    lower_elim,
                    upper_elim,
                    row_entries,
                    ..
                } => {
                    // x_elim = (rhs - sum of other terms) / coeff_elim
                    let other_sum: f64 = row_entries.iter().map(|&(c, a)| a * values[c]).sum();
                    let x = (*rhs - other_sum) / *coeff_elim;
                    values[*col_elim] = x.clamp(*lower_elim, *upper_elim);
                }
                PostsolveStep::ForcingRow { fixed_vars, .. } => {
                    for &(col, val) in fixed_vars {
                        values[col] = val;
                    }
                }
                // Steps that don't affect variable values:
                PostsolveStep::RowDifference { .. }
                | PostsolveStep::EmptyRow { .. }
                | PostsolveStep::SingletonRow { .. }
                | PostsolveStep::ParallelRow { .. }
                | PostsolveStep::CliqueMerge { .. }
                | PostsolveStep::CliqueFix { .. }
                | PostsolveStep::IntegerRowModified { .. }
                | PostsolveStep::IntegerParity { .. }
                | PostsolveStep::BoundTightened { .. }
                | PostsolveStep::RedundantRow { .. } => {}
            }
        }

        values
    }
}

// ---------------------------------------------------------------------------
// Presolver
// ---------------------------------------------------------------------------

/// The main presolver that orchestrates multiple reduction passes.
pub struct Presolver {
    /// Maximum passes to run.
    pub max_passes: usize,
    /// Enable doubleton equation substitution.
    pub enable_doubletons: bool,
    /// Enable dominated column detection.
    pub enable_dominated: bool,
    /// Enable implied bound tightening.
    pub enable_bound_tightening: bool,
    /// Enable redundant row removal.
    pub enable_redundant_rows: bool,
}

impl Default for Presolver {
    fn default() -> Self {
        Self {
            max_passes: MAX_PASSES,
            enable_doubletons: true,
            enable_dominated: true,
            enable_bound_tightening: true,
            enable_redundant_rows: true,
        }
    }
}

fn close_singletons(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
    stats: &mut PresolveStats,
) -> Result<(), PresolveError> {
    // Close singleton equalities immediately. Both operations use
    // sparse queues, so long substitution chains do not require a
    // full pass over the other reductions at every link.
    loop {
        let removed = aggregation::remove_singleton_rows(pp, stack)?;
        stats.singleton_rows += removed;
        stats.rows_removed += removed;
        if removed == 0 {
            break;
        }
        let fixed = bound_tightening::fix_variables(pp, stack)?;
        stats.variables_fixed += fixed;
        stats.cols_removed += fixed;
        if fixed == 0 {
            break;
        }
    }

    Ok(())
}

impl Presolver {
    /// Create a new presolver with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a presolver with a custom max pass count.
    pub fn with_max_passes(max_passes: usize) -> Self {
        Self {
            max_passes,
            ..Default::default()
        }
    }

    /// Run presolve on the given LP problem.
    pub fn presolve(&self, problem: &LpProblem) -> PresolveResult {
        self.presolve_until(problem, None).expect("no deadline")
    }

    /// Soft deadline. All check_time calls are between atomic edits (or
    /// during read-only candidate scans). Retain the reversible prefix on
    /// interruption and leave some time for exporting the compressed matrix.
    pub fn presolve_until(
        &self,
        problem: &LpProblem,
        deadline: Option<std::time::Instant>,
    ) -> Option<PresolveResult> {
        self.presolve_until_with_threads(problem, deadline, 1)
    }

    /// Workers read a common matrix snapshot and commit in column order.
    /// One bounded pool serves all passes and inherits caller cancellation.
    pub fn presolve_until_with_threads(
        &self,
        problem: &LpProblem,
        deadline: Option<std::time::Instant>,
        threads: usize,
    ) -> Option<PresolveResult> {
        self.dispatch(problem, deadline, threads, false)
    }

    /// Retain propagation throughout reduction, then eliminate explicitly
    /// duplicated barrier faces proved by surviving constraints.
    pub fn presolve_for_crossover(
        &self,
        problem: &LpProblem,
        deadline: Option<std::time::Instant>,
        threads: usize,
    ) -> Option<PresolveResult> {
        self.dispatch(problem, deadline, threads, true)
    }

    fn dispatch(
        &self,
        problem: &LpProblem,
        deadline: Option<std::time::Instant>,
        threads: usize,
        crossover: bool,
    ) -> Option<PresolveResult> {
        let workers = if threads > 1
            && problem.num_rows >= 256
            && std::env::var("XEPA_PARALLEL_PRESOLVE").as_deref() != Ok("0")
        {
            threads.min((problem.num_rows / 256).max(2)).min(32)
        } else {
            1
        };
        let reuse =
            rayon::current_thread_index().is_some() && rayon::current_num_threads() <= workers;
        if workers > 1 && !reuse {
            if let Ok(result) = xepa_core::execution::run(workers, || {
                self.run_passes(problem, deadline, workers, crossover)
            }) {
                return result;
            }
            // Scheduling failure must not change the optimization status.
            return self.run_passes(problem, deadline, 1, crossover);
        }
        self.run_passes(problem, deadline, workers, crossover)
    }

    fn run_passes(
        &self,
        problem: &LpProblem,
        deadline: Option<std::time::Instant>,
        workers: usize,
        crossover: bool,
    ) -> Option<PresolveResult> {
        let expired = || {
            xepa_core::execution::cancelled()
                || deadline.is_some_and(|t| std::time::Instant::now() >= t)
        };
        if expired() {
            return None;
        }
        let integer = self.enable_bound_tightening && problem.is_mip();
        let build_start = std::time::Instant::now();
        let mut pp = PresolveProblem::from_lp(problem);
        pp.workers = workers;
        let now = std::time::Instant::now();
        pp.deadline = deadline.map(|end| {
            let reserve =
                (end.saturating_duration_since(now) / 6).max(now.duration_since(build_start) / 2);
            end.checked_sub(reserve).unwrap_or(now)
        });
        if self.max_passes > 1 || self.enable_redundant_rows {
            pp.activities = vec![(f64::NAN, 0.); problem.num_rows];
        }
        if self.enable_bound_tightening {
            pp.dirty = Some(DirtyRows {
                integer: if integer {
                    vec![true; problem.num_rows]
                } else {
                    Vec::new()
                },
                queued: vec![true; problem.num_rows],
                rows: (0..problem.num_rows).collect(),
            });
        }
        let mut stack: Vec<PostsolveStep> = Vec::new();
        let mut stats = PresolveStats::default();
        let mut infeasible = false;
        let mut unbounded = false;

        macro_rules! apply {
            ($expr:expr) => {{
                match $expr {
                    Ok(n) => n,
                    Err(PresolveError::Infeasible) => {
                        infeasible = true;
                        break;
                    }
                    Err(PresolveError::Unbounded) => {
                        unbounded = true;
                        break;
                    }
                    Err(PresolveError::TimeLimit) => {
                        stats.interrupted = true;
                        break;
                    }
                }
            }};
        }

        for pass in 0..self.max_passes {
            let changes_before = stats.rows_removed
                + stats.cols_removed
                + stats.bounds_tightened
                + stats.variables_fixed
                + stats.strengthened_rows
                + stats.lattice_rows
                + stats.sparsified_nonzeros;

            // === TIER 1 (FAST O(nnz)): shrink the model before heavy MIP/global scans ===
            // 1. Remove empty rows
            let n = apply!(aggregation::remove_empty_rows(&mut pp, &mut stack));
            stats.empty_rows += n;
            stats.rows_removed += n;

            // 2. Fix variables with equal bounds
            let n = apply!(bound_tightening::fix_variables(&mut pp, &mut stack));
            if pass == 0 {
                pp.changed_bounds = Some(worklist::IndexSet::new(pp.ncols));
            }
            stats.variables_fixed += n;
            stats.cols_removed += n;

            if integer {
                let n = apply!(residues::propagate(&mut pp, &mut stack));
                stats.parity_bounds += n;
                stats.bounds_tightened += n;
            }

            // 3. Singleton row removal and induced fixings.
            apply!(close_singletons(&mut pp, &mut stack, &mut stats));

            // Record a forcing row as a single price-restoring step before
            // propagation can fragment it into independent fixings.
            let stack_before = stack.len();
            let n = apply!(bound_tightening::forcing_rows(&mut pp, &mut stack));
            stats.forcing_rows += n;
            stats.rows_removed += n;
            // Count fixed vars from forcing rows by scanning new stack entries
            for step in &stack[stack_before..] {
                if let PostsolveStep::FixedVariable { .. } = step {
                    stats.variables_fixed += 1;
                    stats.cols_removed += 1;
                }
            }

            // Cancel shared terms before comparing columns. Implied bounds
            // can make an unbounded absorber finite or round an aggregate
            // endpoint, losing an otherwise exact exchange or merge.
            if self.enable_bound_tightening {
                if self.enable_doubletons {
                    apply!(sparsify::reduce(&mut pp, &mut stats, &mut stack));
                }
                if self.enable_dominated {
                    let n = apply!(exact::parallel_columns(&mut pp, &mut stack));
                    stats.parallel_columns += n;
                    stats.cols_removed += n;
                    let n = apply!(parallel_cols::merge(&mut pp, &mut stack, &mut stats));
                    stats.cols_removed += n;
                }

                // 4. Implied bound tightening
                let n = apply!(bound_tightening::tighten_implied_bounds(
                    &mut pp, &mut stack
                ));
                stats.bounds_tightened += n;
            }

            // 5. Redundant constraint removal
            if self.enable_redundant_rows {
                let n = apply!(bound_tightening::remove_redundant_rows(&mut pp, &mut stack));
                stats.redundant_rows += n;
                stats.rows_removed += n;
            }

            // 6. Fix new variables from tightened bounds
            let n = apply!(bound_tightening::fix_variables(&mut pp, &mut stack));
            stats.variables_fixed += n;
            stats.cols_removed += n;

            // === TIER 2 (MEDIUM / MIP GLOBAL): run on already-shrunk model ===
            if integer {
                let n = apply!(clique::propagate(&mut pp, &mut stack));
                stats.clique_fixings += n;
                stats.bounds_tightened += n;
            }

            if self.enable_bound_tightening {
                if integer {
                    let n = apply!(implications::collapse(&mut pp, &mut stack));
                    stats.binary_substitutions += n;
                    stats.cols_removed += n;
                    apply!(exact::implied_bounds(&mut pp, &mut stats, &mut stack));
                    apply!(exact::integer_rows(&mut pp, &mut stats, &mut stack));
                    let n = apply!(clique::merge(&mut pp, &mut stack));
                    stats.clique_rows_removed += n;
                    stats.rows_removed += n;
                    if pass < 3 {
                        let n = apply!(probing::clique_activity_fixings(&mut pp, &mut stack));
                        stats.bounds_tightened += n;
                        let n = apply!(probing::probe_binaries(&mut pp, &mut stack));
                        stats.bounds_tightened += n;
                    }
                }
                if self.enable_dominated {
                    let n = apply!(exact::price_fixings(&mut pp, &mut stack));
                    stats.price_fixings += n;
                    stats.cols_removed += n;
                    if std::env::var("XEPA_DUAL_INFERENCE").as_deref() != Ok("0") {
                        let n = apply!(dual_infer::reduce(&mut pp, &mut stack));
                        stats.price_fixings += n;
                        stats.cols_removed += n;
                    }
                }
            }

            // 7. Singleton column reduction (first pass — catches singletons from above)
            let (n, nif) = apply!(aggregation::remove_singleton_columns(&mut pp, &mut stack));
            stats.singleton_cols += n;
            stats.implied_free_cols += nif;
            stats.cols_removed += n;
            stats.rows_removed += nif; // implied-free removes row too

            // 8. Doubleton equation substitution (creates singleton columns)
            if self.enable_doubletons {
                let n = apply!(aggregation::remove_doubleton_equations(&mut pp, &mut stack));
                stats.doubleton_equations += n;
                stats.rows_removed += n;
                stats.cols_removed += n;
            }

            if self.enable_doubletons && integer {
                let n = apply!(unit::reduce(&mut pp, &mut stack));
                stats.integer_pivots += n;
                stats.cols_removed += n;
            }

            // 8.5 Aggregation — general substitution for 3+ entry equalities
            if self.enable_doubletons {
                let n = apply!(aggregation::aggregate_substitutions(&mut pp, &mut stack));
                stats.aggregations += n;
                stats.rows_removed += n;
                stats.cols_removed += n;
            }

            // 9. Singleton column reduction (second pass — catches singletons from doubletons + aggregation)
            let (n, nif) = apply!(aggregation::remove_singleton_columns(&mut pp, &mut stack));
            stats.singleton_cols += n;
            stats.implied_free_cols += nif;
            stats.cols_removed += n;
            stats.rows_removed += nif;

            // 11. Free column singleton
            let n = apply!(aggregation::remove_free_col_singletons(&mut pp, &mut stack));
            stats.free_col_singletons += n;
            stats.cols_removed += n;
            stats.rows_removed += n;

            // 12. Dominated column detection (set-covering for MIPs + generalized DomCol for LP+MIP)
            if self.enable_dominated {
                let n = apply!(dominance::reduce(&mut pp, &mut stack));
                stats.dominated_cols += n;
                stats.cols_removed += n;
                let n = apply!(probing::detect_dominated_columns(&mut pp, &mut stack));
                stats.dominated_cols += n;
                stats.cols_removed += n;
            }

            // 13. Parallel row detection
            let n = apply!(probing::detect_parallel_rows(&mut pp, &mut stack));
            stats.parallel_rows += n;
            stats.rows_removed += n;

            let changes_after = stats.rows_removed
                + stats.cols_removed
                + stats.bounds_tightened
                + stats.variables_fixed
                + stats.strengthened_rows
                + stats.lattice_rows
                + stats.sparsified_nonzeros;

            stats.passes = pass + 1;

            if changes_after == changes_before {
                // No progress in this pass -- converged.
                break;
            }
        }

        if stats.interrupted && (stack.is_empty() || expired()) {
            return None;
        }

        // Compute nonzeros removed.
        let orig_nnz = problem.a_matrix.nnz();

        // Build column and row mappings.
        let mut col_mapping = Vec::new();
        for j in 0..pp.ncols {
            if !pp.col_deleted[j] {
                col_mapping.push(j);
            }
        }
        let mut row_mapping = Vec::new();
        for i in 0..pp.nrows {
            if !pp.row_deleted[i] {
                row_mapping.push(i);
            }
        }

        if crossover && !problem.is_mip() && !infeasible && !unbounded && !expired() {
            stats.redundant_faces = parallel::unbox(&mut pp, &stack);
        }
        let reduced = pp.to_lp();
        // A deadline can interrupt a scan after some complete edits.
        stats.rows_removed = problem.num_rows - reduced.num_rows;
        stats.cols_removed = problem.num_cols - reduced.num_cols;
        stats.nonzeros_added = reduced.a_matrix.nnz().saturating_sub(orig_nnz);
        stats.nonzeros_removed = orig_nnz.saturating_sub(reduced.a_matrix.nnz());

        Some(PresolveResult {
            orig_ncols: problem.num_cols,
            reduced,
            postsolve_stack: stack,
            stats,
            col_mapping,
            row_mapping,
            infeasible,
            unbounded,
        })
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur during presolve reductions.
#[derive(Debug, Clone, thiserror::Error)]
pub enum PresolveError {
    #[error("presolve time limit reached")]
    TimeLimit,
    #[error("problem is infeasible")]
    Infeasible,
    #[error("problem is unbounded")]
    Unbounded,
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run presolve on the given LP problem with default settings.
///
/// This is the main entry point for the presolve engine.
pub fn presolve(problem: &LpProblem) -> PresolveResult {
    Presolver::new().presolve(problem)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality, LpProblem, ObjSense};

    /// Helper to build a small LP problem from dense data.
    ///
    ///   min c^T x
    ///   s.t. row_lower <= A x <= row_upper
    ///        col_lower <=  x  <= col_upper
    pub fn make_lp(
        nrows: usize,
        ncols: usize,
        // (row, col, val) triples
        entries: &[(usize, usize, f64)],
        cost: Vec<f64>,
        col_lower: Vec<f64>,
        col_upper: Vec<f64>,
        row_lower: Vec<f64>,
        row_upper: Vec<f64>,
    ) -> LpProblem {
        let rows: Vec<usize> = entries.iter().map(|e| e.0).collect();
        let cols: Vec<usize> = entries.iter().map(|e| e.1).collect();
        let vals: Vec<f64> = entries.iter().map(|e| e.2).collect();
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, nrows, ncols);

        LpProblem {
            name: "test".to_string(),
            num_rows: nrows,
            num_cols: ncols,
            a_matrix,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Continuous; ncols],
        }
    }

    #[test]
    fn reverse_chain_closes_in_one_pass() {
        let n = 4097;
        let mut entries = Vec::new();
        for i in 0..n {
            entries.push((i, i, 1.));
            if i + 1 < n {
                entries.push((i, i + 1, -1.));
            }
        }
        let mut rhs = vec![0.; n];
        rhs[n - 1] = 3.;
        let mut lp = make_lp(
            n,
            n,
            &entries,
            vec![1.; n],
            vec![0.; n],
            vec![10.; n],
            rhs.clone(),
            rhs,
        );
        let solver = Presolver::with_max_passes(1);
        let result = solver.presolve(&lp);
        assert!(!result.infeasible);
        assert_eq!(result.reduced.num_cols, 0);
        assert_eq!(result.postsolve(&[]), vec![3.; n]);
        assert_eq!(result.reduced.offset, 3. * n as f64);
        lp.col_upper[0] = 2.;
        assert!(solver.presolve(&lp).infeasible);
    }

    #[test]
    fn forcing_revisits_only_incident_predecessors() {
        let n = 4097;
        let mut entries = vec![(n - 1, n, 1.), (n - 1, n - 1, 1.)];
        for i in 0..n - 1 {
            entries.extend([(i, i, 1.), (i, i + 1, -1.)]);
        }
        let lp = make_lp(
            n,
            n + 1,
            &entries,
            vec![1.; n + 1],
            vec![0.; n + 1],
            vec![1.; n + 1],
            vec![f64::NEG_INFINITY; n],
            vec![0.; n],
        );
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();
        assert_eq!(
            bound_tightening::forcing_rows(&mut pp, &mut stack).unwrap(),
            n
        );
        assert!(pp.col_deleted.iter().all(|&v| v));
    }

    #[test]
    fn test_empty_problem() {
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
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![],
        };
        let presolver = Presolver::default();
        let expired = std::time::Instant::now();
        assert!(presolver.presolve_until(&lp, Some(expired)).is_none());
        let mut partial = PresolveProblem::from_lp(&lp);
        partial.deadline = Some(expired);
        assert!(matches!(
            partial.check_time(1024),
            Err(PresolveError::TimeLimit)
        ));
        let result = presolve(&lp);
        assert!(!result.infeasible);
        assert_eq!(result.reduced.num_rows, 0);
        assert_eq!(result.reduced.num_cols, 0);
    }

    #[test]
    fn test_fixed_variable_removal() {
        // x0 is fixed at 3.0, x1 and x2 are free
        // min x0 + 2*x1 + x2
        // s.t. x0 + x1 + x2 <= 8
        //           x1 + x2 >= 1
        // After fixing x0=3: x1+x2 <= 5, x1+x2 >= 1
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
            vec![1.0, 2.0, 1.0],
            vec![3.0, 0.0, 0.0],
            vec![3.0, 10.0, 10.0],
            vec![f64::NEG_INFINITY, 1.0],
            vec![8.0, f64::INFINITY],
        );
        let result = presolve(&lp);
        assert!(!result.infeasible);
        // x0 should be removed
        assert!(result.stats.variables_fixed >= 1);
        // Reduced problem should have at most 2 columns (x1, x2)
        assert!(result.reduced.num_cols <= 2);
        // Verify the objective offset includes the fixed variable contribution
        assert!((result.reduced.offset - 3.0).abs() < BOUND_TOL);
        assert!(result.reduced.validate().is_ok());
    }

    #[test]
    fn test_empty_row_removal() {
        // Row 0 has no nonzeros, bounds [-inf, inf] -> feasible empty row
        // Row 1: x0 + x1 >= 2 (keep both directions so cols aren't dominated)
        // Row 2: x0 + x1 <= 10
        let lp = make_lp(
            3,
            2,
            &[(1, 0, 1.0), (1, 1, 1.0), (2, 0, 1.0), (2, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![f64::NEG_INFINITY, 2.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, f64::INFINITY, 10.0],
        );
        let result = presolve(&lp);
        assert!(!result.infeasible);
        assert!(result.stats.empty_rows >= 1);
        // Merging the two bounded columns leaves two singleton rows.
        assert_eq!(result.stats.merged_columns, 1);
        assert_eq!(result.reduced.num_rows, 0);
        assert_eq!(result.reduced.num_cols, 0);
        let x = result.postsolve(&[]);
        assert!(x.iter().all(|v| (0.0..=10.).contains(v)));
        assert_eq!(x[0] + x[1], 2.);
        assert_eq!(result.reduced.offset, 2.);
    }

    #[test]
    fn test_infeasible_empty_row() {
        // Row 0 has no nonzeros, but bounds [5, 10] -> 0 not in [5, 10] -> infeasible
        let lp = make_lp(
            1,
            1,
            &[], // no entries for row 0
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![5.0],
            vec![10.0],
        );
        let result = presolve(&lp);
        assert!(result.infeasible);
    }

    #[test]
    fn test_singleton_row() {
        // Row 0: 2*x0 <= 10  =>  x0 <= 5
        // Row 1: x0 + x1 <= 8
        // x0 in [0, inf), x1 in [0, inf)
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 2.0), (1, 0, 1.0), (1, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![10.0, 8.0],
        );
        let result = presolve(&lp);
        assert!(!result.infeasible);
        // Singleton row should be removed and bound on x0 tightened to 5
        assert!(result.stats.singleton_rows >= 1 || result.stats.bounds_tightened >= 1);
    }

    #[test]
    fn test_doubleton_equation() {
        // Row 0: x0 + x1 = 5 (equality)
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
        let result = presolve(&lp);
        assert!(!result.infeasible);
        // The doubleton equation should eliminate one variable and one row
        assert!(result.stats.doubleton_equations >= 1 || result.reduced.num_cols < 2);
    }

    #[test]
    fn test_postsolve_fixed_variable() {
        // x0 fixed at 3, x1 free
        // min 2*x0 + x1, s.t. x0 + x1 <= 10
        let lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![2.0, 1.0],
            vec![3.0, 0.0],
            vec![3.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![10.0],
        );
        let result = presolve(&lp);
        assert!(!result.infeasible);

        // Suppose reduced solution is x1=4.0
        let reduced_vals: Vec<f64> = result
            .reduced
            .col_lower
            .iter()
            .map(|&lo| if lo.is_finite() { lo } else { 0.0 })
            .collect();

        let full = result.postsolve(&reduced_vals);
        // x0 should be 3.0
        assert!((full[0] - 3.0).abs() < BOUND_TOL);
    }

    #[test]
    fn test_full_pipeline_small_lp() {
        // A problem designed to exercise multiple reductions:
        //
        // min  x0 + 2*x1 + 3*x2
        // s.t. x0 + x1       <= 10   (row 0)
        //           x1 + x2  <= 8    (row 1)
        //      x0             = 3    (row 2: singleton equality -> fix x0)
        // x0 in [0, 10], x1 in [0, 10], x2 in [0, 10]
        let lp = make_lp(
            3,
            3,
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (1, 1, 1.0),
                (1, 2, 1.0),
                (2, 0, 1.0),
            ],
            vec![1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![10.0, 10.0, 10.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 3.0],
            vec![10.0, 8.0, 3.0],
        );

        let result = presolve(&lp);
        assert!(!result.infeasible);
        assert!(!result.unbounded);

        // x0 should have been fixed (row 2 is a singleton equality)
        // After fixing x0=3, row 0 becomes x1 <= 7
        assert!(
            result.reduced.num_cols <= 2,
            "expected at most 2 cols, got {}",
            result.reduced.num_cols
        );
        assert!(result.stats.passes >= 1);
        assert!(result.reduced.validate().is_ok());
    }

    #[test]
    fn test_already_optimal_no_changes() {
        // A simple problem that can't be reduced much:
        // min x0 + x1
        // s.t. x0 + x1 >= 1
        //      x0 + x1 <= 10
        //      x0, x1 in [0, 100]
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![100.0, 100.0],
            vec![1.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, 10.0],
        );

        let result = presolve(&lp);
        assert!(!result.infeasible);
        assert!(result.reduced.validate().is_ok());
    }

    #[test]
    fn test_presolver_custom_passes() {
        let presolver = Presolver::with_max_passes(1);
        let lp = make_lp(
            1,
            1,
            &[(0, 0, 1.0)],
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![f64::NEG_INFINITY],
            vec![5.0],
        );
        let result = presolver.presolve(&lp);
        assert!(!result.infeasible);
        assert!(result.stats.passes <= 1);
    }

    #[test]
    fn test_presolve_preserves_obj_offset() {
        let mut lp = make_lp(
            1,
            1,
            &[(0, 0, 1.0)],
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![f64::NEG_INFINITY],
            vec![5.0],
        );
        lp.offset = 42.0;

        let result = presolve(&lp);
        // The offset may have been modified by fixing variables, but should
        // include the original offset.
        assert!(result.reduced.offset >= 42.0 - BOUND_TOL);
    }

    #[test]
    fn test_postsolve_doubleton() {
        // x0 + x1 = 6 (equality)
        // x0 + 2*x1 <= 10
        // min x0 + x1
        // x0 in [0, inf), x1 in [0, inf)
        let lp = make_lp(
            2,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 2.0)],
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY],
            vec![6.0, f64::NEG_INFINITY],
            vec![6.0, 10.0],
        );
        let result = presolve(&lp);
        assert!(!result.infeasible);

        if result.reduced.num_cols == 1 {
            // A doubleton equation was applied.
            // Pick a feasible reduced solution.
            let reduced_val = vec![3.0]; // say the kept variable = 3
            let full = result.postsolve(&reduced_val);
            // Check that x0 + x1 = 6
            assert!(
                (full[0] + full[1] - 6.0).abs() < 1e-6,
                "postsolve failed: x0={}, x1={}, sum={}",
                full[0],
                full[1],
                full[0] + full[1]
            );
        }
    }

    #[test]
    fn test_presolve_with_integrality() {
        // MIP problem: x0 binary, x1 continuous
        let mut lp = make_lp(
            1,
            2,
            &[(0, 0, 1.0), (0, 1, 1.0)],
            vec![1.0, 2.0],
            vec![0.0, 0.0],
            vec![1.0, 10.0],
            vec![f64::NEG_INFINITY],
            vec![5.0],
        );
        lp.integrality = vec![Integrality::Binary, Integrality::Continuous];

        let result = presolve(&lp);
        assert!(!result.infeasible);
        assert!(result.reduced.validate().is_ok());
    }

    #[test]
    fn test_presolveproblem_roundtrip() {
        // Verify that PresolveProblem -> LpProblem roundtrip preserves the problem
        // when no reductions are applied.
        let lp = make_lp(
            2,
            3,
            &[(0, 0, 1.0), (0, 1, 2.0), (1, 1, 3.0), (1, 2, 4.0)],
            vec![1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![10.0, 20.0, 30.0],
            vec![1.0, f64::NEG_INFINITY],
            vec![f64::INFINITY, 15.0],
        );

        let pp = PresolveProblem::from_lp(&lp);
        let lp2 = pp.to_lp();

        assert_eq!(lp2.num_rows, lp.num_rows);
        assert_eq!(lp2.num_cols, lp.num_cols);
        assert_eq!(lp2.cost, lp.cost);
        assert_eq!(lp2.col_lower, lp.col_lower);
        assert_eq!(lp2.col_upper, lp.col_upper);
        assert_eq!(lp2.row_lower, lp.row_lower);
        assert_eq!(lp2.row_upper, lp.row_upper);
        assert_eq!(lp2.a_matrix.nnz(), lp.a_matrix.nnz());
    }

    #[test]
    fn test_25fv47_presolve_reduction() {
        use std::path::PathBuf;
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let inst = manifest.join("../../vendor/highs/check/instances/25fv47.mps");
        if !inst.exists() {
            return;
        }
        let parsed = xepa_core::mps::parse_mps_file(&inst).expect("parse 25fv47");
        let lp = xepa_core::lp::LpProblem::from_parsed_mps(&parsed);
        assert_eq!(lp.num_rows, 821);

        let result = presolve(&lp);
        assert!(!result.infeasible);
        eprintln!(
            "25fv47 presolve: {} -> {} rows, {} -> {} cols, aggregations={}",
            lp.num_rows,
            result.reduced.num_rows,
            lp.num_cols,
            result.reduced.num_cols,
            result.stats.aggregations,
        );
        eprintln!("Stats: {:?}", result.stats);
        // Target: ~675 rows (HiGHS gets 673, we had 720 before aggregation)
        assert!(
            result.reduced.num_rows <= 700,
            "expected <= 700 rows after aggregation, got {}",
            result.reduced.num_rows,
        );
    }
}
