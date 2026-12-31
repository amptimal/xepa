//! Dual pricing strategies: Dual Steepest Edge (DSE) with Devex fallback.
//!
//! DSE selects the leaving variable by maximizing |infeasibility|² / weight,
//! where weight = ||B^{-T} e_i||². This gives near-optimal pivots but requires
//! maintaining weights across iterations.
//!
//! Devex is a cheaper approximation that uses approximate weights updated
//! via a simpler formula.

use crate::basis::{SimplexBasis, VarStatus};
use crate::constants::*;
use crate::data::SimplexData;

/// Use the support of the solved cross term, not the number of rows
/// or the density of the input pivot row. One dense pivot after a sparse
/// run should not discard a good set of steepest-edge weights.
#[derive(Default)]
pub(crate) struct EdgeDensity {
    nonzeros: usize,
    samples: usize,
}

impl EdgeDensity {
    pub(crate) fn observe(&mut self, nnz: usize, m: usize) -> bool {
        self.nonzeros += nnz;
        self.samples += 1;
        if self.samples < 32 {
            return false;
        }
        let dense = self.nonzeros * 20 > self.samples * m * 3;
        *self = Self::default();
        dense
    }
}

/// Pricing strategy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PricingStrategy {
    /// Dual Steepest Edge: exact weights, best pivot quality.
    DualSteepestEdge,
    /// Devex: approximate weights, cheaper per iteration.
    Devex,
    /// Most infeasible: no weights, cheapest but worst pivot quality.
    MostInfeasible,
}

/// State for dual pricing.
pub struct DualPricing {
    /// Current strategy.
    pub strategy: PricingStrategy,
    /// DSE weights: w[k] = ||B^{-T} e_k||² for basis position k.
    /// Only used for DSE and Devex.
    pub weights: Vec<f64>,
    /// Sparse list of infeasible row indices for CHUZR.
    /// When < 70% of m are infeasible, we scan only this list.
    pub infeasible_list: Vec<usize>,
    /// Whether each row position is in the infeasible list.
    pub in_infeasible_list: Vec<bool>,
    /// Whether the infeasible list is valid (rebuilt after refactorization).
    pub infeasible_list_valid: bool,

    // --- Merit cutoff for CHUZR (HiGHS-style) ---
    /// Merit cutoff threshold. When > 0, only rows with merit >= cutoff are in the list.
    pub work_cutoff: f64,
    /// Scratch space for partial selection on large infeasible bases.
    merit_scratch: Vec<f64>,

    // --- Devex framework refresh ---
    /// Devex reference set: devex_index[var] = 1 if variable is basic (in reference), 0 otherwise.
    pub devex_index: Vec<u8>,
    /// Number of Devex iterations since last framework refresh.
    pub devex_iterations: usize,

    // --- Positive edge anti-degeneracy ---
    /// Whether positive edge pricing is enabled.
    pub pe_enabled: bool,
    /// Compatible row flags: pe_compatible[k] = true means row k is compatible
    /// (guaranteed non-degenerate dual step if selected as leaving).
    pub pe_compatible: Vec<bool>,
    /// Count of compatible rows.
    pub pe_count: usize,
    /// Pre-generated random vector for stochastic compatibility test.
    pe_random: Vec<f64>,
    /// Iterations since last full compatible set recomputation.
    pe_iters_since_recomp: usize,
    /// Adaptive recomputation interval (50-300).
    pe_interval: usize,
    /// PE priority factor: compatible row chosen if merit >= psi * best_overall.
    pe_psi: f64,
}

impl DualPricing {
    /// Create new pricing state.
    pub fn new(strategy: PricingStrategy, m: usize) -> Self {
        let weights = match strategy {
            PricingStrategy::MostInfeasible => vec![],
            _ => vec![1.0; m], // Initialize to 1.0 (identity basis)
        };

        Self {
            strategy,
            weights,
            infeasible_list: Vec::new(),
            in_infeasible_list: vec![false; m],
            infeasible_list_valid: false,
            work_cutoff: 0.0,
            merit_scratch: Vec::new(),
            devex_index: Vec::new(),
            devex_iterations: 0,
            pe_enabled: false,
            pe_compatible: Vec::new(),
            pe_count: m,
            pe_random: Vec::new(),
            pe_iters_since_recomp: 0,
            pe_interval: 100,
            pe_psi: 0.9,
        }
    }

    /// Rebuild the infeasible list from scratch (call after refactorization).
    pub fn rebuild_infeasible_list(
        &mut self,
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
    ) {
        let m = data.num_rows;
        self.infeasible_list.clear();
        self.in_infeasible_list.resize(m, false);
        self.in_infeasible_list.fill(false);
        self.work_cutoff = 0.0;

        for k in 0..m {
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let hi = data.upper[bvar];
            if val < lo - primal_tol || val > hi + primal_tol {
                self.infeasible_list.push(k);
                self.in_infeasible_list[k] = true;
            }
        }
        self.infeasible_list_valid = true;
        self.restrict_candidates(data, basis, x_b);
    }

    /// Update the infeasible list after a pivot.
    ///
    /// Scans all rows since x_b can change from both the pivot update
    /// (x_b -= theta * pivot_col) and BFRT flip updates (x_b -= flip_col).
    pub fn update_infeasible_list(
        &mut self,
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
        _leave_pos: usize,
    ) {
        self.refresh_rows(data, basis, x_b, primal_tol, 0..data.num_rows)
    }
    pub(crate) fn refresh_rows(
        &mut self,
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
        rows: impl Iterator<Item = usize>,
    ) {
        if !self.infeasible_list_valid {
            return;
        }
        let m = data.num_rows;

        // If list is > 70% of m, invalidate and let rebuild happen lazily
        if self.infeasible_list.len() > m * 7 / 10 {
            self.infeasible_list_valid = false;
            return;
        }

        for k in rows {
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let hi = data.upper[bvar];
            let is_infeas = val < lo - primal_tol || val > hi + primal_tol;
            let was_infeas = self.in_infeasible_list[k];

            if is_infeas && !was_infeas {
                // When merit cutoff active, only add rows that beat the threshold
                if self.work_cutoff > 0.0 {
                    let infeas = if val < lo - primal_tol {
                        lo - val
                    } else {
                        val - hi
                    };
                    let w = self
                        .weights
                        .get(k)
                        .copied()
                        .unwrap_or(1.0)
                        .max(WEIGHT_FLOOR);
                    let merit = infeas * infeas / w;
                    if merit < self.work_cutoff {
                        continue;
                    }
                }
                self.infeasible_list.push(k);
                self.in_infeasible_list[k] = true;
            }
            // Removals handled during find_leaving by skipping feasible entries
        }
    }

    /// Find the leaving variable (most dual-infeasible basic variable).
    ///
    /// Uses sparse infeasible list when valid, falls back to full scan.
    /// Returns `Some((leave_pos, leave_val, leave_to_lower))` or None if
    /// all basic variables are feasible (optimal or need primal pivots).
    pub fn find_leaving(
        &mut self,
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
    ) -> Option<(usize, f64, bool)> {
        let m = data.num_rows;

        // Use sparse list if valid and sparse enough
        if self.infeasible_list_valid && self.infeasible_list.len() < m * 7 / 10 {
            return self.find_leaving_sparse(data, basis, x_b, primal_tol, true);
        }

        // Full scan fallback
        self.find_leaving_full(data, basis, x_b, primal_tol)
    }

    /// Find leaving variable using sparse infeasible list.
    /// Integrates positive edge: tracks both best overall and best compatible
    /// candidate, preferring compatible if merit >= psi * best_overall.
    fn find_leaving_sparse(
        &mut self,
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
        allow_rebuild: bool,
    ) -> Option<(usize, f64, bool)> {
        let mut best_score = 0.0_f64;
        let mut best_pos: Option<usize> = None;
        let mut best_var = usize::MAX;
        // Positive edge: track best compatible candidate separately
        let mut best_compat_score = 0.0_f64;
        let mut best_compat_pos: Option<usize> = None;
        let mut best_compat_var = usize::MAX;
        let pe_active = self.pe_enabled && self.pe_count > 0;
        let psi = self.pe_psi;
        let tie_eps = 1e-14;

        // Clean up stale entries and find best
        let mut write = 0;
        for read in 0..self.infeasible_list.len() {
            let k = self.infeasible_list[read];
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let hi = data.upper[bvar];

            let infeas = if val < lo - primal_tol {
                lo - val
            } else if val > hi + primal_tol {
                val - hi
            } else {
                // No longer infeasible — remove from list
                self.in_infeasible_list[k] = false;
                continue;
            };

            // Keep in list
            self.infeasible_list[write] = k;
            write += 1;

            let score = match self.strategy {
                PricingStrategy::DualSteepestEdge | PricingStrategy::Devex => {
                    let w = self.weights[k].max(WEIGHT_FLOOR);
                    infeas * infeas / w
                }
                PricingStrategy::MostInfeasible => infeas,
            };

            // Update best overall
            if score > best_score {
                best_score = score;
                best_pos = Some(k);
                best_var = bvar;
            } else if (score - best_score).abs() <= tie_eps && score > 0.0 && bvar < best_var {
                best_pos = Some(k);
                best_var = bvar;
            }

            // Update best compatible
            if pe_active && k < self.pe_compatible.len() && self.pe_compatible[k] {
                if score > best_compat_score {
                    best_compat_score = score;
                    best_compat_pos = Some(k);
                    best_compat_var = bvar;
                } else if (score - best_compat_score).abs() <= tie_eps
                    && score > 0.0
                    && bvar < best_compat_var
                {
                    best_compat_pos = Some(k);
                    best_compat_var = bvar;
                }
            }
        }
        self.infeasible_list.truncate(write);

        // Every omitted score is below the threshold. Revisit all rows
        // before declaring feasibility or accepting a possible near tie.
        if allow_rebuild
            && self.work_cutoff > 0.
            && (best_pos.is_none() || best_score <= self.work_cutoff + tie_eps)
        {
            self.rebuild_infeasible_list(data, basis, x_b, primal_tol);
            return self.find_leaving_sparse(data, basis, x_b, primal_tol, false);
        }

        // Positive edge selection: prefer compatible if merit >= psi * best_overall
        let chosen = if let Some(compat_k) = best_compat_pos {
            if best_compat_score >= psi * best_score {
                Some(compat_k)
            } else {
                best_pos
            }
        } else {
            best_pos
        };

        chosen.map(|k| {
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let to_lower = val < lo;
            (k, val, to_lower)
        })
    }

    /// Find leaving variable by scanning all rows (fallback).
    /// Integrates positive edge: prefers compatible rows.
    fn find_leaving_full(
        &self,
        data: &SimplexData,
        basis: &SimplexBasis,
        x_b: &[f64],
        primal_tol: f64,
    ) -> Option<(usize, f64, bool)> {
        let m = data.num_rows;
        let mut best_score = 0.0_f64;
        let mut best_pos: Option<usize> = None;
        let mut best_var = usize::MAX;
        let mut best_compat_score = 0.0_f64;
        let mut best_compat_pos: Option<usize> = None;
        let mut best_compat_var = usize::MAX;
        let pe_active = self.pe_enabled && self.pe_count > 0;
        let psi = self.pe_psi;
        let tie_eps = 1e-14;

        for k in 0..m {
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let hi = data.upper[bvar];

            let infeas = if val < lo - primal_tol {
                lo - val
            } else if val > hi + primal_tol {
                val - hi
            } else {
                continue;
            };

            let score = match self.strategy {
                PricingStrategy::DualSteepestEdge | PricingStrategy::Devex => {
                    let w = self.weights[k].max(WEIGHT_FLOOR);
                    infeas * infeas / w
                }
                PricingStrategy::MostInfeasible => infeas,
            };

            if score > best_score {
                best_score = score;
                best_pos = Some(k);
                best_var = bvar;
            } else if (score - best_score).abs() <= tie_eps && score > 0.0 && bvar < best_var {
                best_pos = Some(k);
                best_var = bvar;
            }

            if pe_active && k < self.pe_compatible.len() && self.pe_compatible[k] {
                if score > best_compat_score {
                    best_compat_score = score;
                    best_compat_pos = Some(k);
                    best_compat_var = bvar;
                } else if (score - best_compat_score).abs() <= tie_eps
                    && score > 0.0
                    && bvar < best_compat_var
                {
                    best_compat_pos = Some(k);
                    best_compat_var = bvar;
                }
            }
        }

        // Positive edge selection
        let chosen = if let Some(compat_k) = best_compat_pos {
            if best_compat_score >= psi * best_score {
                Some(compat_k)
            } else {
                best_pos
            }
        } else {
            best_pos
        };

        chosen.map(|k| {
            let bvar = basis.basic_vars[k];
            let val = x_b[k];
            let lo = data.lower[bvar];
            let to_lower = val < lo;
            (k, val, to_lower)
        })
    }

    /// Keep the highest weighted infeasibilities and all ties. A pivot
    /// updates both values and weights only on the rows visited by
    /// refresh_rows. A global weight reset invalidates the selection.
    fn restrict_candidates(&mut self, data: &SimplexData, basis: &SimplexBasis, x_b: &[f64]) {
        let n = self.infeasible_list.len();
        if n < 4096 || self.pe_enabled || self.strategy == PricingStrategy::MostInfeasible {
            return;
        }
        let weights = &self.weights;
        let merit = |k: usize| {
            let j = basis.basic_vars[k];
            let violation = (data.lower[j] - x_b[k]).max(x_b[k] - data.upper[j]);
            violation * violation / weights[k].max(WEIGHT_FLOOR)
        };
        let scores = &mut self.merit_scratch;
        scores.clear();
        scores.extend(self.infeasible_list.iter().copied().map(merit));
        let keep = (n / 1024).max(256);
        let cutoff = *scores.select_nth_unstable_by(n - keep, f64::total_cmp).1;
        // Don't exclude a row within the pricing tie tolerance. If
        // scores are tiny or overflow, retain the ordinary full list.
        if !cutoff.is_finite() || cutoff <= 2e-14 {
            return;
        }
        let cutoff = cutoff - 1e-14;
        let membership = &mut self.in_infeasible_list;
        self.infeasible_list.retain(|&k| {
            let keep = merit(k) >= cutoff;
            membership[k] = keep;
            keep
        });
        if self.infeasible_list.len() < n {
            self.work_cutoff = cutoff;
        }
    }

    fn invalidate_filtered_rows(&mut self) {
        if self.work_cutoff > 0. {
            self.infeasible_list_valid = false;
            self.work_cutoff = 0.;
        }
    }

    /// Update DSE weights after a pivot.
    ///
    /// # Arguments
    /// * `leave_pos` - Position of the leaving variable
    /// * `cross` - FTRAN of the pivot row for DSE (unused for Devex)
    /// * `pivot_row` - The BTRAN result: e_{leave_pos}^T * B^{-1} (dense, length m)
    /// * `pivot_col` - The FTRAN result: B^{-1} * a_entering (dense, length m)
    /// * `pivot_element` - pivot_col[leave_pos]
    /// Returns (updated_weight, computed_weight) for Devex refresh check, or (0,0) for DSE.
    pub fn update_weights(
        &mut self,
        cross: &[f64],
        leave_pos: usize,
        pivot_row: &[f64],
        pivot_col: &[f64],
        pivot_element: f64,
    ) -> (f64, f64) {
        match self.strategy {
            PricingStrategy::MostInfeasible => (0.0, 0.0),
            PricingStrategy::DualSteepestEdge => {
                self.update_dse_weights(cross, leave_pos, pivot_row, pivot_col, pivot_element);
                (0.0, 0.0)
            }
            PricingStrategy::Devex => {
                self.update_devex_weights(leave_pos, pivot_col, pivot_element)
            }
        }
    }

    /// Count of DSE weight rejections since last Devex switch check.
    pub fn dse_weight_reject_count(&self) -> usize {
        // Tracked externally for now
        0
    }

    /// Exact DSE weight update.
    ///
    /// After replacing basis column `leave_pos` with entering column,
    /// the new weights are:
    ///   w_k' = w_k - 2*(alpha_k/alpha_p)*tau_k + (alpha_k/alpha_p)^2 * w_p
    /// where alpha = B^{-1}*a_q (pivot_col), tau = B^{-1} B^{-T} e_p (FTRAN of pivot_row),
    /// and alpha_p = pivot_element.
    ///
    /// Returns the updated weight at leave_pos for accuracy checking.
    fn update_dse_weights(
        &mut self,
        cross: &[f64],
        leave_pos: usize,
        pivot_row: &[f64],
        pivot_col: &[f64],
        pivot_element: f64,
    ) {
        self.dse_rows(
            cross,
            leave_pos,
            pivot_row.iter().map(|&v| v * v).sum(),
            pivot_col,
            pivot_element,
            0..self.weights.len(),
        );
    }

    pub(crate) fn dse_rows(
        &mut self,
        cross: &[f64],
        leave_pos: usize,
        tau_sq: f64,
        pivot_col: &[f64],
        pivot_element: f64,
        rows: impl Iterator<Item = usize>,
    ) {
        let alpha_p = pivot_element;
        let alpha_p_sq = alpha_p * alpha_p;

        // New weight for the entering variable at position leave_pos
        self.weights[leave_pos] = tau_sq / alpha_p_sq;

        // Sparse update: only modify rows where pivot_col[k] != 0.
        // When alpha_k = 0, the update formula gives w_k' = w_k (no change).
        for k in rows {
            let alpha_k = pivot_col[k];
            if alpha_k.abs() < SPARSE_ZERO_TOL || k == leave_pos {
                continue;
            }

            let ratio = alpha_k / alpha_p;

            // DSE update formula
            let new_w = self.weights[k] - 2.0 * ratio * cross[k] + ratio * ratio * tau_sq;

            // Clamp to avoid negative weights from numerical error
            self.weights[k] = new_w.max(WEIGHT_MIN);
        }
    }

    /// Verify the DSE weight at position `k` against an exact computation.
    /// Returns true if the weight is acceptable (ratio >= 0.25).
    /// If not acceptable, corrects the weight.
    pub fn verify_dse_weight<F>(&mut self, k: usize, m: usize, btran: F) -> bool
    where
        F: Fn(&[f64], &mut [f64]),
    {
        if self.strategy != PricingStrategy::DualSteepestEdge || k >= m {
            return true;
        }
        let updated_w = self.weights[k];

        // Compute exact weight via BTRAN
        let mut e_k = vec![0.0; m];
        let mut result = vec![0.0; m];
        e_k[k] = 1.0;
        btran(&e_k, &mut result);
        let exact_w = result.iter().map(|&v| v * v).sum::<f64>().max(WEIGHT_MIN);

        let ratio = updated_w / exact_w;
        if ratio < DSE_WEIGHT_VALIDATION_RATIO || ratio > DSE_WEIGHT_VALIDATION_UPPER {
            // Weight is inaccurate — correct it
            self.weights[k] = exact_w;
            false
        } else {
            true
        }
    }

    /// Devex weight update (approximate).
    ///
    /// Returns (updated_weight, computed_weight) for framework refresh decision.
    fn update_devex_weights(
        &mut self,
        leave_pos: usize,
        pivot_col: &[f64],
        pivot_element: f64,
    ) -> (f64, f64) {
        // Callers without a tableau row only have the stored estimate.
        self.devex_rows(
            leave_pos,
            pivot_col,
            pivot_element,
            self.weights[leave_pos],
            0..self.weights.len(),
        )
    }

    pub(crate) fn devex_rows(
        &mut self,
        leave_pos: usize,
        pivot_col: &[f64],
        pivot_element: f64,
        reference_norm_sq: f64,
        rows: impl Iterator<Item = usize>,
    ) -> (f64, f64) {
        let old_weight = self.weights[leave_pos];
        let measured = reference_norm_sq.max(1.);
        let scaled = measured / (pivot_element * pivot_element);
        self.weights[leave_pos] = scaled.max(1.);

        // Sparse update: skip rows where pivot_col[k] = 0 (candidate would be 0).
        for k in rows {
            let alpha_k = pivot_col[k];
            if alpha_k.abs() < SPARSE_ZERO_TOL || k == leave_pos {
                continue;
            }
            // scaled already includes the squared pivot denominator.
            let candidate = alpha_k * alpha_k * scaled;
            self.weights[k] = self.weights[k].max(candidate).max(WEIGHT_MIN);
        }

        self.devex_iterations += 1;
        (old_weight, measured)
    }

    /// Check if Devex framework needs refresh (HiGHS-style).
    /// Triggers when weight ratio exceeds 3.0 (squared: 9.0) or
    /// iteration count exceeds max(25, 100*m).
    pub fn needs_devex_refresh(&self, m: usize, updated_weight: f64, computed_weight: f64) -> bool {
        if self.strategy != PricingStrategy::Devex {
            return false;
        }

        self.devex_iterations > 25_usize.max(m / 5)
            || !updated_weight.is_finite()
            || !computed_weight.is_finite()
            || updated_weight > 9. * computed_weight
            || computed_weight > 9. * updated_weight
    }

    /// Initialize/refresh the Devex framework.
    /// Resets all weights to 1.0 and rebuilds the reference set from current basis.
    pub fn initialise_devex_framework(&mut self, basis: &SimplexBasis, num_total: usize) {
        let m = self.weights.len();

        self.invalidate_filtered_rows();
        // Reset all weights to 1.0
        self.weights.fill(1.0);

        // Build reference set: devex_index[var] = 1 if basic, 0 if nonbasic
        self.devex_index.resize(num_total, 0);
        self.devex_index.fill(0);
        for k in 0..m {
            let bvar = basis.basic_vars[k];
            if bvar < num_total {
                self.devex_index[bvar] = 1;
            }
        }

        self.devex_iterations = 0;
    }

    // --- Positive edge methods ---

    /// Recompute the compatible row set using the stochastic test.
    ///
    /// Identifies dual degenerate nonbasic variables (|d_j| <= eps_degen),
    /// forms w = A_Z * r (random combination of degenerate columns),
    /// solves v = B^{-1} * w via FTRAN, then classifies rows:
    /// row i is compatible if |v[i]| < eps_compat.
    pub fn recompute_compatible_rows<F>(
        &mut self,
        data: &SimplexData,
        basis: &SimplexBasis,
        y: &[f64],
        dual_tol: f64,
        ftran: F,
    ) where
        F: Fn(&[f64], &mut [f64]), // ftran(rhs, result)
    {
        if !self.pe_enabled {
            return;
        }
        let m = data.num_rows;
        // Ordinary pricing and short probes never request compatibility.
        if self.pe_random.len() != m.max(1) {
            // Pre-generate random vector for positive edge compatibility test.
            // Uses deterministic seed for reproducibility.
            let n_rand = m.max(1);
            let mut pe_random = Vec::with_capacity(n_rand);
            let mut rng_state: u64 = 314159265;
            for _ in 0..n_rand {
                // Simple LCG: produces integers spread across [-500000, 500000]
                rng_state = rng_state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let val = ((rng_state >> 33) as i64 % 1_000_001) as f64 - 500_000.0;
                pe_random.push(if val == 0.0 { 1.0 } else { val });
            }

            self.pe_random = pe_random;
        }
        let eps_degen = dual_tol.max(1e-6) * 10.0; // threshold for dual degeneracy (wider than dual_tol)
        let eps_compat = 1e-5; // threshold for compatibility classification

        // Step 1: Form w = A_Z * r where Z = dual degenerate nonbasics.
        let mut w = vec![0.0; m];
        let mut k = 0usize; // index into random vector
        for j in 0..data.num_total {
            match basis.var_status[j] {
                VarStatus::Basic | VarStatus::Fixed => continue,
                _ => {}
            }
            let dj = data.reduced_cost_from_dual(j, y);
            if dj.abs() > eps_degen {
                k += 1;
                continue;
            }
            // j is dual degenerate — add r[k] * column_j to w
            let r = self.pe_random[k % self.pe_random.len()];
            if j < data.num_cols {
                // Structural column

                for (coordinate, coefficient) in data.column(j) {
                    w[coordinate] += r * coefficient;
                }
            } else {
                // Slack column: identity column for row (j - num_cols)
                let row = j - data.num_cols;
                w[row] += r;
            }
            k += 1;
        }

        // Step 2: v = B^{-1} * w via FTRAN
        let mut v = vec![0.0; m];
        ftran(&w, &mut v);

        // Step 3: Classify rows
        self.pe_compatible.resize(m, false);
        self.pe_count = 0;
        for i in 0..m {
            self.pe_compatible[i] = v[i].abs() < eps_compat;
            if self.pe_compatible[i] {
                self.pe_count += 1;
            }
        }

        self.pe_iters_since_recomp = 0;
    }

    /// Conservatively update compatible set after a pivot using the true
    /// transformed pivot column support `B^{-1} a_q` (`pivot_col_idx`).
    pub fn update_compatible_from_pivot_col(&mut self, pivot_col_idx: &[usize]) {
        if !self.pe_enabled || self.pe_count == 0 {
            return;
        }
        for &row in pivot_col_idx {
            if row < self.pe_compatible.len() && self.pe_compatible[row] {
                self.pe_compatible[row] = false;
                self.pe_count -= 1;
            }
        }
    }

    /// Legacy compatibility shim (prefer `update_compatible_from_pivot_col`).
    pub fn update_compatible_after_pivot(&mut self, data: &SimplexData, entering: usize) {
        if !self.pe_enabled || self.pe_count == 0 {
            return;
        }
        if entering < data.num_cols {
            for (coordinate, _) in data.column(entering) {
                let row = coordinate;
                if self.pe_compatible[row] {
                    self.pe_compatible[row] = false;
                    self.pe_count -= 1;
                }
            }
        } else {
            let row = entering - data.num_cols;
            if row < self.pe_compatible.len() && self.pe_compatible[row] {
                self.pe_compatible[row] = false;
                self.pe_count -= 1;
            }
        }
    }

    /// Increment the PE iteration counter and return true if recomputation is due.
    pub fn pe_needs_recompute(&mut self) -> bool {
        if !self.pe_enabled {
            return false;
        }
        self.pe_iters_since_recomp += 1;
        // Recompute when interval reached AND compatible set is getting small
        let m = self.pe_compatible.len();
        let ratio = if m > 0 {
            self.pe_count as f64 / m as f64
        } else {
            0.0
        };
        self.pe_iters_since_recomp >= self.pe_interval
            && (ratio < 0.1 || self.pe_iters_since_recomp >= 500)
    }

    /// Reset all weights to 1.0 (call after refactorization with identity-like basis).
    pub fn reset_weights(&mut self, m: usize) {
        if self.strategy != PricingStrategy::MostInfeasible {
            self.weights.resize(m, 1.0);
            self.weights.fill(1.0);
        }
        self.infeasible_list_valid = false;
        self.work_cutoff = 0.0;
        self.devex_iterations = 0;
    }

    /// Compute exact DSE weights from scratch using BTRAN.
    /// Call this after refactorization for numerical accuracy.
    pub fn compute_exact_weights<F>(&mut self, m: usize, btran: F)
    where
        F: Fn(&[f64], &mut [f64]), // btran(e_k, result)
    {
        if self.strategy != PricingStrategy::DualSteepestEdge {
            return;
        }

        self.invalidate_filtered_rows();
        self.weights.resize(m, 0.0);
        let mut e_k = vec![0.0; m];
        let mut result = vec![0.0; m];

        for k in 0..m {
            e_k.fill(0.0);
            e_k[k] = 1.0;
            btran(&e_k, &mut result);
            self.weights[k] = result.iter().map(|&v| v * v).sum::<f64>().max(WEIGHT_MIN);
        }
    }
}

/// Check dual feasibility of nonbasic variables.
/// Returns true if all reduced costs have the correct sign.
pub fn check_dual_feasibility(
    data: &SimplexData,
    basis: &SimplexBasis,
    y: &[f64],
    dual_tol: f64,
) -> bool {
    let mut col_buf = vec![0.0; data.num_rows];
    check_dual_feasibility_with_buffer(data, basis, y, dual_tol, &mut col_buf)
}

/// Check dual feasibility of nonbasic variables using a caller-provided
/// column buffer to avoid per-call allocations.
pub fn check_dual_feasibility_with_buffer(
    data: &SimplexData,
    basis: &SimplexBasis,
    y: &[f64],
    dual_tol: f64,
    _col_buf: &mut [f64],
) -> bool {
    for j in 0..data.num_total {
        match basis.var_status[j] {
            VarStatus::Basic | VarStatus::Fixed => continue,
            _ => {}
        }

        let dj = data.reduced_cost_from_dual(j, y);

        match basis.var_status[j] {
            VarStatus::AtLower => {
                if dj < -dual_tol {
                    return false;
                }
            }
            VarStatus::AtUpper => {
                if dj > dual_tol {
                    return false;
                }
            }
            VarStatus::FreeNonbasic => {
                if dj.abs() > dual_tol {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

#[test]
fn exact_weight_update_matches_explicit_inverse_rows() {
    let mut pricing = DualPricing::new(PricingStrategy::DualSteepestEdge, 3);
    let mut inv = [[1., -0.2, 0.3], [0.2, 1., 0.4], [-0.1, 0.3, 1.]];
    let dot = |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for i in 0..3 {
        pricing.weights[i] = dot(&inv[i], &inv[i]);
    }
    for t in 0..63 {
        let p = t % 3;
        let mut col = [0.11, -0.27, 0.19];
        col[p] = if t % 2 == 0 { 1.1 } else { -0.95 };
        let r = inv[p];
        let cross = inv.map(|row| dot(&row, &r));
        pricing.update_weights(&cross, p, &r, &col, col[p]);
        for i in 0..3 {
            for j in 0..3 {
                inv[i][j] = if i == p {
                    r[j] / col[p]
                } else {
                    inv[i][j] - col[i] * r[j] / col[p]
                };
            }
            let exact = dot(&inv[i], &inv[i]);
            assert!((pricing.weights[i] - exact).abs() < 1e-10 * exact.max(1.));
        }
    }
}

#[test]
fn sparse_edge_updates_match_full_scan_over_reused_rows() {
    let n = 97;
    let mut dense = DualPricing::new(PricingStrategy::DualSteepestEdge, n);
    let mut sparse = DualPricing::new(PricingStrategy::DualSteepestEdge, n);
    for seed in 0..256 {
        let p = seed % n;
        let mut col = vec![0.; n];
        let mut row = vec![0.; n];
        let mut cross = vec![0.; n];
        for k in 0..=seed % 9 {
            let j = (p + k * 11) % n;
            col[j] = (k as f64 - 3.) / 4.;
            row[j] = k as f64 / 10.;
            cross[j] = k as f64 / 8.;
        }
        col[p] = if seed % 2 == 0 { 1.25 } else { -1.5 };
        row[p] = 1.;
        dense.update_weights(&cross, p, &row, &col, col[p]);
        let support = (0..n).filter(|&j| col[j] != 0.);
        sparse.dse_rows(
            &cross,
            p,
            row.iter().map(|v| v * v).sum(),
            &col,
            col[p],
            support,
        );
        assert_eq!(sparse.weights, dense.weights);
    }
}

#[test]
fn devex_divides_by_the_pivot_only_once() {
    let mut p = DualPricing::new(PricingStrategy::Devex, 3);
    p.weights[0] = 4.;
    let (before, measured) = p.devex_rows(0, &[2., 3., 0.], 2., 8., 0..3);
    assert_eq!((before, measured), (4., 8.));
    assert_eq!(p.weights, [2., 18., 1.]);
    assert!(!p.needs_devex_refresh(3, before, measured));
    assert!(p.needs_devex_refresh(3, 1., 10.));
}

#[test]
fn touched_rows_still_enter_the_sparse_list_with_a_positive_cutoff() {
    let data = SimplexData::from_raw(
        4,
        1,
        &[0, 1],
        &[0],
        &[1.],
        &[0.],
        &[0.],
        &[1.],
        &[0.; 4],
        &[1.; 4],
    );
    let basis = crate::crash::slack_basis(&data);
    let mut pricing = DualPricing::new(PricingStrategy::Devex, 4);
    pricing.rebuild_infeasible_list(&data, &basis, &[0.; 4], 1e-7);
    pricing.work_cutoff = 4.;
    pricing.weights[1] = 4.;
    // Only row 2 beats the cutoff. Row 0 is outside the supplied support.
    pricing.refresh_rows(&data, &basis, &[10., 3., -4., 1.], 1e-7, 1..4);
    assert_eq!(pricing.infeasible_list, [2]);
    pricing.refresh_rows(&data, &basis, &[0., 5., -4., 1.], 1e-7, 1..4);
    assert_eq!(pricing.infeasible_list, [2, 1]);
}

#[test]
fn partial_pricing_agrees_with_the_full_scan_across_weight_and_value_changes() {
    let m = 16384;
    let data = SimplexData::from_raw(
        m,
        1,
        &[0, 1],
        &[0],
        &[1.],
        &[0.],
        &[0.],
        &[1.],
        &vec![0.; m],
        &vec![1.; m],
    );
    let basis = crate::crash::slack_basis(&data);
    for strategy in [PricingStrategy::Devex, PricingStrategy::DualSteepestEdge] {
        let mut pricing = DualPricing::new(strategy, m);
        let mut x: Vec<_> = (0..m).map(|k| -(k as f64 + 1.)).collect();
        pricing.rebuild_infeasible_list(&data, &basis, &x, 1e-7);
        assert!(pricing.work_cutoff > 0.);
        assert_eq!(pricing.infeasible_list.len(), 256);
        let mut seed = 13_u64;
        for i in 0..1024 {
            let winner = pricing.find_leaving(&data, &basis, &x, 1e-7);
            assert_eq!(winner, pricing.find_leaving_full(&data, &basis, &x, 1e-7));
            let k = winner.unwrap().0;
            x[k] = 0.;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let j = (seed >> 32) as usize % m;
            if i % 2 == 0 {
                x[j] = 2. + (seed % 20000) as f64;
            }
            pricing.weights[j] = ((seed >> 16) % 1024 + 1) as f64 / 512.;
            pricing.refresh_rows(&data, &basis, &x, 1e-7, [k, j].into_iter());
        }
        assert!(pricing.work_cutoff > 0.);
        pricing.initialise_devex_framework(&basis, data.num_total);
        assert_eq!(
            pricing.find_leaving(&data, &basis, &x, 1e-7),
            pricing.find_leaving_full(&data, &basis, &x, 1e-7)
        );
        x.fill(0.);
        pricing.update_infeasible_list(&data, &basis, &x, 1e-7, 0);
        assert_eq!(pricing.find_leaving(&data, &basis, &x, 1e-7), None);
    }
}

#[cfg(test)]
mod benchmark;

#[test]
fn edge_density_requires_sustained_fill_and_resets_samples() {
    for m in [4096, 20_000, 20_001, 1_000_000] {
        let mut density = EdgeDensity::default();
        for i in 0..32 {
            assert!(!density.observe(if i == 0 { m } else { 1 }, m));
        }
        for i in 0..32 {
            assert_eq!(density.observe(m * 3 / 20 + 1, m), i == 31);
        }
        for _ in 0..32 {
            assert!(!density.observe(m * 3 / 20, m));
        }
    }
}
