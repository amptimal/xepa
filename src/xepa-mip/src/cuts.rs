//! Cutting plane families and separation routines for MIP.
//!
//!
//! Cover separation and cut management.
//! Cut management includes efficacy filtering, orthogonality checks, and
//! aging-based pool maintenance.

use std::fmt;
use xepa_core::lp::{Integrality, LpProblem};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Sense of a cut constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutSense {
    /// Less than or equal: a^T x <= rhs
    Le,
    /// Greater than or equal: a^T x >= rhs
    Ge,
    /// Equality: a^T x == rhs
    Eq,
}

impl fmt::Display for CutSense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CutSense::Le => write!(f, "<="),
            CutSense::Ge => write!(f, ">="),
            CutSense::Eq => write!(f, "="),
        }
    }
}

/// Type of cutting plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutType {
    /// Gomory mixed-integer cut.
    Gomory,
    /// Mixed-integer rounding cut.
    MIR,
    /// Cover inequality for knapsack constraints.
    Cover,
    /// Clique cut for binary variables.
    Clique,
    /// Mandatory global constraint submitted by the caller.
    Callback,
}

impl fmt::Display for CutType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CutType::Gomory => write!(f, "Gomory"),
            CutType::MIR => write!(f, "MIR"),
            CutType::Cover => write!(f, "Cover"),
            CutType::Clique => write!(f, "Clique"),
            CutType::Callback => write!(f, "Callback"),
        }
    }
}

/// A cutting plane: a linear inequality that is valid for the MIP but violated
/// by the current LP relaxation solution.
#[derive(Debug, Clone)]
pub struct Cut {
    /// Variable indices with non-zero coefficients.
    pub indices: Vec<usize>,
    /// Coefficients corresponding to each index.
    pub coefficients: Vec<f64>,
    /// Right-hand side of the cut.
    pub rhs: f64,
    /// Sense of the constraint.
    pub sense: CutSense,
    /// How much the cut is violated by the LP solution (higher = better).
    pub efficacy: f64,
    /// Which cut family generated this cut.
    pub cut_type: CutType,
    /// Number of LP solves since this cut was added to the LP.
    pub age: usize,
}

impl Cut {
    /// Evaluate the left-hand side of the cut at a given point.
    pub fn evaluate(&self, x: &[f64]) -> f64 {
        self.indices
            .iter()
            .zip(self.coefficients.iter())
            .map(|(&i, &c)| c * x[i])
            .sum()
    }

    /// Check if the cut is violated by the given solution.
    pub fn is_violated_by(&self, x: &[f64]) -> bool {
        let lhs = self.evaluate(x);
        match self.sense {
            CutSense::Le => lhs > self.rhs + 1e-8,
            CutSense::Ge => lhs < self.rhs - 1e-8,
            CutSense::Eq => (lhs - self.rhs).abs() > 1e-8,
        }
    }

    /// Check if the cut is satisfied by the given solution.
    pub fn is_satisfied_by(&self, x: &[f64]) -> bool {
        let lhs = self.evaluate(x);
        match self.sense {
            CutSense::Le => lhs <= self.rhs + 1e-8,
            CutSense::Ge => lhs >= self.rhs - 1e-8,
            CutSense::Eq => (lhs - self.rhs).abs() <= 1e-8,
        }
    }

    /// Compute the violation of this cut at a point.
    pub fn violation(&self, x: &[f64]) -> f64 {
        let lhs = self.evaluate(x);
        match self.sense {
            CutSense::Le => (lhs - self.rhs).max(0.0),
            CutSense::Ge => (self.rhs - lhs).max(0.0),
            CutSense::Eq => (lhs - self.rhs).abs(),
        }
    }

    /// Compute the L2 norm of the cut coefficients.
    pub fn norm(&self) -> f64 {
        self.coefficients.iter().map(|c| c * c).sum::<f64>().sqrt()
    }

    /// Compute the normalized efficacy (violation / norm).
    pub fn normalized_efficacy(&self, x: &[f64]) -> f64 {
        let n = self.norm();
        if n < 1e-12 {
            return 0.0;
        }
        self.violation(x) / n
    }
}

impl fmt::Display for Cut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let terms: Vec<String> = self
            .indices
            .iter()
            .zip(self.coefficients.iter())
            .map(|(&i, &c)| format!("{c:.4}*x_{i}"))
            .collect();
        write!(
            f,
            "{} ({}) {} {:.4} [eff={:.6}]",
            self.cut_type,
            terms.join(" + "),
            self.sense,
            self.rhs,
            self.efficacy
        )
    }
}

// ---------------------------------------------------------------------------
// Cut Generator Trait
// ---------------------------------------------------------------------------

/// Trait for cut generators.
pub trait CutGenerator {
    /// Generate cuts that are violated by the current LP solution.
    ///
    /// Returns a vector of cuts, sorted by efficacy (most efficacious first).
    fn generate(
        &mut self,
        problem: &LpProblem,
        solution: &[f64],
        basis: Option<&[BasisStatus]>,
    ) -> Vec<Cut>;

    /// Name of this cut generator.
    fn name(&self) -> &str;
}

/// Basis status of a variable in the LP solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BasisStatus {
    /// Variable is basic (in the basis).
    Basic,
    /// Variable is at its lower bound.
    AtLower,
    /// Variable is at its upper bound.
    AtUpper,
    /// Variable is free (superbasic).
    Free,
}

// ---------------------------------------------------------------------------
// Cover Cut Generator
// ---------------------------------------------------------------------------

/// Generates cover inequalities for knapsack-type constraints.
///
/// For a constraint sum(a_j * x_j) <= b where all x_j are binary and a_j > 0,
/// a *cover* C is a subset with sum_{j in C}(a_j) > b.
/// The cover inequality is: sum_{j in C}(x_j) <= |C| - 1.
pub struct CoverCutGenerator {
    /// Maximum number of cuts per round.
    pub max_cuts: usize,
    /// Minimum efficacy threshold.
    pub min_efficacy: f64,
}

impl CoverCutGenerator {
    /// Create a new cover cut generator.
    pub fn new() -> Self {
        Self {
            max_cuts: 20,
            min_efficacy: 1e-3,
        }
    }
}

impl Default for CoverCutGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl CutGenerator for CoverCutGenerator {
    fn generate(
        &mut self,
        problem: &LpProblem,
        solution: &[f64],
        _basis: Option<&[BasisStatus]>,
    ) -> Vec<Cut> {
        self.separate(problem, solution, &problem.a_matrix.to_csr())
    }
    fn name(&self) -> &str {
        "Cover"
    }
}

impl CoverCutGenerator {
    pub(crate) fn separate(
        &self,
        problem: &LpProblem,
        solution: &[f64],
        csr: &xepa_core::sparse::CsrMatrix,
    ) -> Vec<Cut> {
        let mut cuts = Vec::new();
        for i in 0..problem.num_rows {
            // Need <= constraint with finite rhs
            if !problem.row_upper[i].is_finite() {
                continue;
            }

            let rhs = problem.row_upper[i];
            let (col_idx, col_vals) = csr.row_slice(i);

            // Check if this is a knapsack row: all binary variables, positive coefficients
            let is_knapsack = col_idx.iter().zip(col_vals.iter()).all(|(&j, &a)| {
                a > 0.0
                    && (problem.integrality[j] == Integrality::Binary
                        || (problem.integrality[j] == Integrality::Integer
                            && problem.col_lower[j] == 0.0
                            && problem.col_upper[j] == 1.0))
            });

            if !is_knapsack || col_idx.is_empty() {
                continue;
            }

            // Find a minimal cover using greedy: sort by LP value descending,
            // add variables until sum of coefficients exceeds rhs.
            let mut var_info: Vec<(usize, f64, f64)> = col_idx
                .iter()
                .zip(col_vals.iter())
                .map(|(&j, &a)| (j, a, solution[j]))
                .collect();

            // Sort by LP value descending (prefer variables close to 1)
            var_info.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());

            let mut cover_sum = 0.0;
            let mut cover: Vec<(usize, f64)> = Vec::new();

            for &(j, a_j, _lp_val) in &var_info {
                cover.push((j, a_j));
                cover_sum += a_j;
                if cover_sum > rhs + 1e-8 {
                    break;
                }
            }

            if cover_sum <= rhs + 1e-8 {
                continue; // No cover found
            }

            // Make it minimal: try removing variables in reverse order
            let mut minimal_cover: Vec<(usize, f64)> = Vec::new();
            let mut min_sum = 0.0;

            // Keep all variables, then try to remove one by one
            let mut sorted_by_coeff = cover.clone();
            sorted_by_coeff.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            let mut remaining_sum = cover_sum;
            let mut keep = vec![true; sorted_by_coeff.len()];

            for k in 0..sorted_by_coeff.len() {
                let a_k = sorted_by_coeff[k].1;
                if remaining_sum - a_k > rhs + 1e-8 {
                    // Can remove this variable and still have a cover
                    keep[k] = false;
                    remaining_sum -= a_k;
                }
            }

            for (k, &(j, a_j)) in sorted_by_coeff.iter().enumerate() {
                if keep[k] {
                    minimal_cover.push((j, a_j));
                    min_sum += a_j;
                }
            }

            if min_sum <= rhs + 1e-8 || minimal_cover.is_empty() {
                continue;
            }

            // Cover inequality: sum_{j in C} x_j <= |C| - 1
            let cover_size = minimal_cover.len();
            let cut_rhs = (cover_size - 1) as f64;

            if minimal_cover
                .iter()
                .fold(0f64, |v, &(_, w)| (v + w).next_down())
                <= rhs.next_up()
            {
                continue;
            }
            let mut cut_indices: Vec<usize> = minimal_cover.iter().map(|&(j, _)| j).collect();
            let mut cut_coeffs: Vec<f64> = vec![1.0; cover_size];
            // Sequential up-lifting. dp[t] lower-encloses the minimum
            // weight of a subset scoring t in the lifted inequality.
            if cover_size <= 96
                && var_info.len() <= 512
                && !col_idx.windows(2).any(|w| w[0] >= w[1])
            {
                let mut dp = vec![f64::INFINITY; cover_size];
                dp[0] = 0.;
                let insert = |dp: &mut Vec<f64>, w: f64, k: usize| {
                    for t in (k..dp.len()).rev() {
                        if dp[t - k].is_finite() {
                            dp[t] = dp[t].min((dp[t - k] + w).next_down())
                        }
                    }
                };
                for &(_, w) in &minimal_cover {
                    insert(&mut dp, w, 1);
                }
                for &(j, w, _) in &var_info {
                    if cut_indices.contains(&j) {
                        continue;
                    }
                    let z = (0..cover_size)
                        .rev()
                        .find(|&t| (dp[t] + w).next_down() <= rhs.next_up())
                        .unwrap_or(0);
                    let k = cover_size - 1 - z;
                    if k > 0 {
                        insert(&mut dp, w, k);
                        cut_indices.push(j);
                        cut_coeffs.push(k as f64);
                    }
                }
            }

            // Compute efficacy
            let cut_activity: f64 = cut_indices
                .iter()
                .zip(&cut_coeffs)
                .map(|(&j, &a)| a * solution[j])
                .sum();
            let violation = cut_activity - cut_rhs;

            let norm = cut_coeffs.iter().map(|a| a * a).sum::<f64>().sqrt();
            let efficacy = violation / norm;
            if !efficacy.is_finite() || efficacy <= self.min_efficacy {
                continue;
            }

            let cut = Cut {
                indices: cut_indices,
                coefficients: cut_coeffs,
                rhs: cut_rhs,
                sense: CutSense::Le,
                efficacy,
                cut_type: CutType::Cover,
                age: 0,
            };

            cuts.push(cut);

            if cuts.len() >= self.max_cuts {
                break;
            }
        }

        cuts.sort_by(|a, b| b.efficacy.partial_cmp(&a.efficacy).unwrap());
        cuts.truncate(self.max_cuts);
        cuts
    }
}
// ---------------------------------------------------------------------------
// Cut Pool
// ---------------------------------------------------------------------------

/// Manages a pool of cutting planes with aging and filtering.
#[derive(Clone)]
pub struct CutPool {
    /// All cuts in the pool.
    cuts: Vec<Cut>,
    /// Maximum number of cuts in the pool.
    max_size: usize,
    /// Maximum age before a cut is removed.
    max_age: usize,
    /// Minimum efficacy for a cut to be added.
    min_efficacy: f64,
    /// Minimum orthogonality between cuts (cosine distance).
    min_orthogonality: f64,
    /// Inactive global rows. Never consulted as bounds without re-solving.
    dormant: std::collections::VecDeque<Cut>,
    /// Reusable dense scratch vector for O(nnz) orthogonality checks.
    scratch: Vec<f64>,
}

impl CutPool {
    /// Create a new cut pool.
    pub fn new(max_size: usize) -> Self {
        Self {
            cuts: Vec::new(),
            max_size,
            max_age: 10,
            min_efficacy: 1e-4,
            min_orthogonality: 0.1,
            dormant: Default::default(),
            scratch: Vec::new(),
        }
    }

    /// Allocate lazily. The limit controls expansion, not initial capacity.
    pub(super) fn for_model(rows: usize) -> Self {
        Self::new(rows.saturating_mul(2).max(2000))
    }

    pub(super) fn room_for_round(&self) -> bool {
        self.len().saturating_add(20) <= self.max_size
    }

    /// Caller rows are model restrictions, not heuristic suggestions.
    /// Never filter, age or evict them for lack of efficacy.
    pub(super) fn append_mandatory(&mut self, rows: Vec<Cut>) {
        self.max_size = self.max_size.saturating_add(rows.len());
        self.cuts.extend(rows.into_iter().map(|mut row| {
            row.cut_type = CutType::Callback;
            row.age = 0;
            row
        }));
    }

    pub(super) fn respects_mandatory(&self, x: &[f64]) -> bool {
        self.cuts
            .iter()
            .filter(|c| c.cut_type == CutType::Callback)
            .all(|c| {
                let eval = c.evaluate(x);
                let tol = 1e-6 * (1.0 + c.rhs.abs().max(c.norm()));
                eval.is_finite() && c.violation(x) <= tol
            })
    }

    /// Number of cuts in the pool.
    pub fn len(&self) -> usize {
        self.cuts.len()
    }

    /// Whether the pool is empty.
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// Get the cuts in the pool.
    pub fn cuts(&self) -> &[Cut] {
        &self.cuts
    }

    /// A local-branching row defines the neighborhood. Keep it even when
    /// parallel to a global cut, without evicting any of the warm prefix.
    pub(super) fn restricted(&self, row: Cut) -> Self {
        let mut pool = self.clone();
        pool.cuts.push(row);
        pool.max_size = pool.cuts.len();
        pool
    }

    pub(super) fn is_full(&self) -> bool {
        self.cuts.len() >= self.max_size
    }

    /// Roll back recently added cuts beyond `len`.
    pub fn truncate(&mut self, len: usize) {
        self.cuts.truncate(len);
    }

    /// Add a cut to the pool if it passes filtering.
    ///
    /// Returns true if the cut was added.
    pub fn add(&mut self, cut: Cut, num_cols: usize) -> bool {
        // Check efficacy
        if !cut.efficacy.is_finite()
            || cut.efficacy < self.min_efficacy
            || !cut.rhs.is_finite()
            || cut.indices.len() != cut.coefficients.len()
            || cut.indices.iter().any(|&j| j >= num_cols)
        {
            return false;
        }
        let (mut min, mut max) = (f64::INFINITY, 0_f64);
        for &a in &cut.coefficients {
            if !a.is_finite() {
                return false;
            }
            if a != 0. {
                min = min.min(a.abs());
                max = max.max(a.abs());
            }
        }
        if max == 0. || max > 1e7 * min {
            return false;
        }

        // Check orthogonality with existing cuts
        if !self.check_orthogonality(&cut, num_cols) {
            return false;
        }

        self.cuts.push(cut);

        // If over limit, remove worst cuts
        if self.cuts.len() > self.max_size {
            self.cuts.sort_by(|a, b| {
                (b.cut_type == CutType::Callback)
                    .cmp(&(a.cut_type == CutType::Callback))
                    .then_with(|| b.efficacy.total_cmp(&a.efficacy))
            });
            self.cuts.truncate(self.max_size);
        }

        true
    }

    /// Check if a new cut is sufficiently orthogonal to existing cuts in O(nnz).
    fn check_orthogonality(&mut self, new_cut: &Cut, num_cols: usize) -> bool {
        if self.cuts.is_empty() {
            return true;
        }

        let new_norm = new_cut.norm();
        if new_norm < 1e-12 {
            return false;
        }

        if self.scratch.len() < num_cols {
            self.scratch.resize(num_cols, 0.0);
        }
        for (&i, &c) in new_cut.indices.iter().zip(new_cut.coefficients.iter()) {
            if i < num_cols {
                self.scratch[i] += c;
            }
        }

        let mut orthogonal = true;
        for existing in &self.cuts {
            let existing_norm = existing.norm();
            if existing_norm < 1e-12 {
                continue;
            }

            let mut dot = 0.0;
            for (&i, &c) in existing.indices.iter().zip(existing.coefficients.iter()) {
                if i < num_cols {
                    dot += self.scratch[i] * c;
                }
            }

            let cosine = dot / (new_norm * existing_norm);
            // Two MIR cuts can share a large continuous component yet
            // impose different restrictions on the integer variables.
            let orthogonality = if self.cuts.len() < 32
                && new_cut.cut_type == CutType::MIR
                && existing.cut_type == CutType::MIR
            {
                0.001
            } else {
                self.min_orthogonality
            };
            if cosine.abs() > 1.0 - orthogonality {
                orthogonal = false;
                break;
            }
        }

        for &i in &new_cut.indices {
            if i < num_cols {
                self.scratch[i] = 0.0;
            }
        }

        orthogonal
    }

    // Keep binding cuts. Prefer to release slack rows before the
    // shallow separation window closes. Preserve survivor order so
    // TreeSession::sync can remove rows through their basic slacks.
    pub(super) fn reserve_tree(&mut self, x: &[f64], active: Option<&[bool]>) -> usize {
        if self.len() < 400 {
            return 0;
        }
        let mut slack: Vec<_> = self
            .cuts
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                if c.cut_type == CutType::Callback || active.is_some_and(|a| a[i]) {
                    return None;
                }
                let margin = (c.evaluate(x) - c.rhs).abs() / c.norm().max(1e-12);
                (margin > 1e-6 && !c.is_violated_by(x)).then_some((margin, i))
            })
            .collect();
        slack.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let n = slack.len().min(self.len() - 320);
        for &(_, i) in &slack[..n] {
            self.cuts[i].age = self.max_age + 1;
        }
        self.park();
        n
    }
    fn park(&mut self) {
        for c in self.cuts.extract_if(.., |c| {
            c.cut_type != CutType::Callback && c.age > self.max_age
        }) {
            if c.indices.len() <= 128 {
                if self.dormant.len() >= 20_000 {
                    self.dormant.pop_front();
                }
                self.dormant.push_back(c);
            }
        }
    }
    pub(super) fn recall(&self, x: &[f64], batch: &mut Vec<Cut>) {
        for c in &self.dormant {
            let e = c.normalized_efficacy(x);
            if e > self.min_efficacy {
                let mut r = c.clone();
                r.age = 0;
                r.efficacy = e;
                batch.push(r)
            }
        }
    }
    /// A nonbasic slack or a nonzero row price protects the row.
    /// Basic, zero-priced rows can be redundant even at zero slack.
    /// Fall back to margin aging when a relaxation supplied no basis.
    pub(super) fn retire_inactive(&mut self, x: &[f64], active: Option<&[bool]>) {
        let active = active.filter(|a| a.len() == self.cuts.len());
        for (i, cut) in self.cuts.iter_mut().enumerate() {
            if cut.cut_type == CutType::Callback
                || active.map_or_else(
                    || {
                        (cut.evaluate(x) - cut.rhs).abs() <= 1e-6 * cut.norm().max(1.)
                            || cut.is_violated_by(x)
                    },
                    |a| a[i],
                )
            {
                cut.age = 0;
            } else {
                cut.age = cut.age.saturating_add(1);
            }
        }
        self.park();
    }
    /// Age all cuts and remove those that are too old.
    pub fn age_cuts(&mut self) {
        for cut in &mut self.cuts {
            cut.age += 1;
        }
        self.cuts
            .retain(|c| c.cut_type == CutType::Callback || c.age <= self.max_age);
    }

    /// Remove all cuts from the pool.
    pub fn clear(&mut self) {
        self.cuts.clear();
        self.dormant.clear();
    }
}

/// Convert sparse indices/coefficients to dense vector.
#[allow(dead_code)]
fn to_dense(indices: &[usize], coefficients: &[f64], num_cols: usize) -> Vec<f64> {
    let mut dense = vec![0.0; num_cols];
    for (&i, &c) in indices.iter().zip(coefficients.iter()) {
        if i < num_cols {
            dense[i] = c;
        }
    }
    dense
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::sparse::CscMatrix;

    /// Build a small MIP problem for testing cuts.
    ///
    /// min x0 + x1 + x2
    /// s.t. 3*x0 + 4*x1 + 5*x2 <= 10   (knapsack)
    ///      x0, x1, x2 in {0, 1}
    fn knapsack_problem() -> LpProblem {
        let rows = vec![0, 0, 0];
        let cols = vec![0, 1, 2];
        let vals = vec![3.0, 4.0, 5.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 3);

        LpProblem {
            name: "knapsack".to_string(),
            num_rows: 1,
            num_cols: 3,
            a_matrix,
            cost: vec![1.0, 1.0, 1.0],
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![1.0, 1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![10.0],
            offset: 0.0,
            sense: xepa_core::ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["knap".into()],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        }
    }

    #[test]
    fn cut_evaluation() {
        let cut = Cut {
            indices: vec![0, 1],
            coefficients: vec![2.0, 3.0],
            rhs: 5.0,
            sense: CutSense::Le,
            efficacy: 1.0,
            cut_type: CutType::Gomory,
            age: 0,
        };

        // 2*1 + 3*1 = 5 <= 5: satisfied
        assert!(cut.is_satisfied_by(&[1.0, 1.0, 0.0]));

        // 2*2 + 3*2 = 10 > 5: violated
        assert!(cut.is_violated_by(&[2.0, 2.0, 0.0]));

        // Violation amount
        assert!((cut.violation(&[2.0, 2.0, 0.0]) - 5.0).abs() < 1e-8);
        assert!(cut.violation(&[1.0, 1.0, 0.0]) < 1e-8);
    }

    #[test]
    fn cut_ge_sense() {
        let cut = Cut {
            indices: vec![0],
            coefficients: vec![1.0],
            rhs: 3.0,
            sense: CutSense::Ge,
            efficacy: 1.0,
            cut_type: CutType::Gomory,
            age: 0,
        };

        // x0 = 4 >= 3: satisfied
        assert!(cut.is_satisfied_by(&[4.0]));
        // x0 = 2 < 3: violated
        assert!(cut.is_violated_by(&[2.0]));
        assert!((cut.violation(&[2.0]) - 1.0).abs() < 1e-8);
    }

    #[test]
    fn cut_norm() {
        let cut = Cut {
            indices: vec![0, 1],
            coefficients: vec![3.0, 4.0],
            rhs: 5.0,
            sense: CutSense::Le,
            efficacy: 1.0,
            cut_type: CutType::Gomory,
            age: 0,
        };
        assert!((cut.norm() - 5.0).abs() < 1e-8);
    }

    #[test]
    fn cover_cut_generator() {
        // Tight knapsack: 3+4+5=12 > 10, so {x0,x1,x2} is a cover
        let problem = knapsack_problem();
        // LP solution with all variables fractional and sum > |C|-1=2
        let solution = vec![0.9, 0.8, 0.7];

        let mut generator = CoverCutGenerator::new();
        let cuts = generator.generate(&problem, &solution, None);

        assert!(!cuts.is_empty(), "Should generate cover cuts");
        for cut in &cuts {
            assert_eq!(cut.cut_type, CutType::Cover);
            assert_eq!(cut.sense, CutSense::Le);
            // The cut should be satisfied by any binary feasible solution
            // With |C|=3, rhs = 2 or with minimal cover, rhs = |C_min|-1
        }
    }

    #[test]
    fn cover_cut_valid_for_binary_solutions() {
        let problem = knapsack_problem();
        let solution = vec![0.9, 0.8, 0.7];

        let mut generator = CoverCutGenerator::new();
        let cuts = generator.generate(&problem, &solution, None);

        if !cuts.is_empty() {
            let cut = &cuts[0];
            // All binary feasible solutions to knapsack must satisfy the cover cut
            // 3+4+5=12>10, so can't have all three at 1
            // Feasible: (1,1,0): 3+4=7<=10, cut sum=2
            // Feasible: (1,0,1): 3+5=8<=10
            // Feasible: (0,1,1): 4+5=9<=10
            // Not feasible: (1,1,1): 12>10

            // All feasible binary solutions should satisfy the cover cut
            for sol in &[
                vec![0.0, 0.0, 0.0],
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
                vec![1.0, 1.0, 0.0],
                vec![1.0, 0.0, 1.0],
                vec![0.0, 1.0, 1.0],
            ] {
                assert!(
                    cut.is_satisfied_by(sol),
                    "Cover cut violated by feasible binary solution {:?}",
                    sol
                );
            }
        }
    }

    #[test]
    fn priced_rows_survive_and_degenerate_slacks_age_out() {
        let mut pool = CutPool::for_model(12);
        assert_eq!(pool.max_size, 2000);
        assert_eq!(CutPool::for_model(1800).max_size, 3600);
        for j in 0..3 {
            pool.cuts.push(Cut {
                indices: vec![j],
                coefficients: vec![1.],
                sense: CutSense::Le,
                rhs: 1.,
                age: 0,
                efficacy: 1.,
                cut_type: if j == 2 {
                    CutType::Callback
                } else {
                    CutType::MIR
                },
            });
        }
        for _ in 0..=pool.max_age {
            pool.retire_inactive(&[1., 1., 1.], Some(&[true, false, false]));
        }
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.cuts[0].indices, [0]);
        assert_eq!(pool.cuts[1].indices, [2]);
        assert_eq!(pool.dormant[0].indices, [1]);
    }

    #[test]
    fn dormant_rows_reenter_only_if_violated_and_active_order_survives() {
        let mut pool = CutPool::new(500);
        for j in 0..500 {
            pool.cuts.push(Cut {
                indices: vec![j],
                coefficients: vec![1.],
                sense: CutSense::Le,
                rhs: 1.,
                age: 0,
                efficacy: 1.,
                cut_type: CutType::Cover,
            });
        }
        let mut x = vec![1.; 500];
        for j in (0..400).step_by(2) {
            x[j] = 0.;
        }
        assert_eq!(pool.reserve_tree(&x, None), 180);
        assert_eq!(pool.len(), 320);
        assert!(pool.cuts.windows(2).all(|c| c[0].indices < c[1].indices));
        assert!(
            (0..500)
                .filter(|j| x[*j] == 1.)
                .all(|j| pool.cuts.iter().any(|c| c.indices == [j]))
        );
        let mut recalled = Vec::new();
        pool.recall(&x, &mut recalled);
        assert!(recalled.is_empty());
        x[0] = 2.;
        pool.recall(&x, &mut recalled);
        assert_eq!(recalled.len(), 1);
        assert_eq!(recalled[0].indices, [0]);
        assert_eq!(recalled[0].age, 0);
        assert!(pool.add(recalled.pop().unwrap(), 500));
        pool.clear();
        pool.recall(&x, &mut recalled);
        assert!(recalled.is_empty());
    }

    #[test]
    fn cut_pool_basic() {
        let mut pool = CutPool::new(10);
        assert!(pool.is_empty());

        let cut = Cut {
            indices: vec![0],
            coefficients: vec![1.0],
            rhs: 5.0,
            sense: CutSense::Le,
            efficacy: 0.5,
            cut_type: CutType::Gomory,
            age: 0,
        };

        assert!(pool.add(cut, 3));
        assert_eq!(pool.len(), 1);
    }

    #[test]
    fn pool_limits_coefficient_spread_independently_of_scale_and_sign() {
        for scale in [0.25, -1., 1024.] {
            let mut pool = CutPool::new(10);
            let row = |ratio| Cut {
                indices: vec![0, 1],
                coefficients: vec![scale, -scale * ratio],
                rhs: 5.,
                sense: CutSense::Le,
                efficacy: 1.,
                cut_type: CutType::Gomory,
                age: 0,
            };
            for ratio in [10_000_001., f64::INFINITY, f64::NAN] {
                assert!(!pool.add(row(ratio), 2));
            }
            assert!(pool.add(row(10_000_000.), 2));
        }
    }

    #[test]
    fn cut_pool_rejects_low_efficacy() {
        let mut pool = CutPool::new(10);

        let cut = Cut {
            indices: vec![0],
            coefficients: vec![1.0],
            rhs: 5.0,
            sense: CutSense::Le,
            efficacy: 1e-8, // too low
            cut_type: CutType::Gomory,
            age: 0,
        };

        assert!(!pool.add(cut, 3));
        assert!(pool.is_empty());
    }

    #[test]
    fn cut_pool_aging() {
        let mut pool = CutPool::new(10);

        let cut = Cut {
            indices: vec![0],
            coefficients: vec![1.0],
            rhs: 5.0,
            sense: CutSense::Le,
            efficacy: 0.5,
            cut_type: CutType::Gomory,
            age: 0,
        };
        pool.add(cut, 3);

        // Age 11 times (max_age = 10)
        for _ in 0..11 {
            pool.age_cuts();
        }

        assert!(pool.is_empty(), "Cut should be removed after max age");
    }

    #[test]
    fn cut_pool_size_limit() {
        let mut pool = CutPool::new(3);

        for i in 0..5 {
            let cut = Cut {
                indices: vec![i],
                coefficients: vec![1.0 + i as f64],
                rhs: 5.0,
                sense: CutSense::Le,
                efficacy: 0.5 + i as f64,
                cut_type: CutType::Gomory,
                age: 0,
            };
            pool.add(cut, 10);
        }

        assert!(pool.len() <= 3);
    }

    #[test]
    fn cut_display() {
        let cut = Cut {
            indices: vec![0, 1],
            coefficients: vec![2.0, 3.0],
            rhs: 5.0,
            sense: CutSense::Le,
            efficacy: 0.5,
            cut_type: CutType::Gomory,
            age: 0,
        };
        let s = format!("{cut}");
        assert!(s.contains("Gomory"));
        assert!(s.contains("<="));
    }

    #[test]
    fn cut_sense_display() {
        assert_eq!(format!("{}", CutSense::Le), "<=");
        assert_eq!(format!("{}", CutSense::Ge), ">=");
        assert_eq!(format!("{}", CutSense::Eq), "=");
    }

    #[test]
    fn cut_type_display() {
        assert_eq!(format!("{}", CutType::Gomory), "Gomory");
        assert_eq!(format!("{}", CutType::MIR), "MIR");
        assert_eq!(format!("{}", CutType::Cover), "Cover");
        assert_eq!(format!("{}", CutType::Clique), "Clique");
    }
}

#[test]
fn callback_rows_survive_cut_capacity_and_aging() {
    let mut pool = CutPool::new(1);
    let row = Cut {
        indices: vec![0],
        coefficients: vec![1.],
        rhs: 0.5,
        sense: CutSense::Le,
        cut_type: CutType::Callback,
        efficacy: 0.,
        age: 0,
    };
    pool.append_mandatory(vec![row; 501]);
    for _ in 0..20 {
        pool.age_cuts();
        pool.retire_inactive(&[0.], None);
        assert_eq!(pool.reserve_tree(&[0.], None), 0);
    }
    assert_eq!(pool.len(), 501);
    assert!(!pool.respects_mandatory(&[1.]));
    assert!(pool.respects_mandatory(&[0.]));
}
