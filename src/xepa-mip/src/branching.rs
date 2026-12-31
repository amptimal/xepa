//! Branching strategies for MIP tree search.
//!
//! Implements multiple variable selection strategies for branch-and-bound:
//! - **Most Fractional**: Select the variable closest to 0.5 fractionality
//! - **Reliability Branching**: Track pseudo-costs, use strong branching for uninitialized
//! - **First Fractional**: Select the first fractional integer variable (baseline)

use xepa_core::lp::{Integrality, LpProblem};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Direction of branching on a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchDirection {
    /// Branch down: x_j <= floor(value)
    Down,
    /// Branch up: x_j >= ceil(value)
    Up,
}

impl std::fmt::Display for BranchDirection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BranchDirection::Down => write!(f, "down"),
            BranchDirection::Up => write!(f, "up"),
        }
    }
}

/// A branching candidate: a variable and information about branching on it.
#[derive(Debug, Clone)]
pub struct BranchCandidate {
    /// Variable index to branch on.
    pub variable: usize,
    /// Current fractional value.
    pub value: f64,
    /// Score for this candidate (higher = better branching choice).
    pub score: f64,
    /// Estimated lower bound after branching down (if available).
    pub down_bound: Option<f64>,
    /// Estimated lower bound after branching up (if available).
    pub up_bound: Option<f64>,
}

// ---------------------------------------------------------------------------
// Branching Rule Trait
// ---------------------------------------------------------------------------

/// Trait for branching variable selection strategies.
pub trait BranchingRule {
    #[doc(hidden)]
    fn observe_domain(&mut self, _j: usize, _deductions: usize, _conflict: bool) {}
    #[doc(hidden)]
    fn observe_probe(&mut self, _j: usize, _x: f64, _gains: [Option<f64>; 2], _cutoffs: u8) {}
    #[doc(hidden)]
    fn reliability_history(&self) -> Option<&ReliabilityBranching> {
        None
    }

    /// Select a variable to branch on.
    ///
    /// Returns `None` if all integer variables are integral (no branching needed).
    fn select_variable(
        &mut self,
        solution: &[f64],
        problem: &LpProblem,
        lower_bound: f64,
    ) -> Option<BranchCandidate>;

    /// A symmetry detector may identify variables to defer. A custom
    /// branching rule is free to ignore that preference.
    fn select_preferred(
        &mut self,
        solution: &[f64],
        problem: &LpProblem,
        lower_bound: f64,
        _defer: &[bool],
    ) -> Option<BranchCandidate> {
        self.select_variable(solution, problem, lower_bound)
    }

    /// Name of this branching rule.
    fn name(&self) -> &str;

    /// Notify the branching rule of the result of a branching decision.
    /// Used by pseudo-cost-based rules to update their estimates.
    fn update(
        &mut self,
        _variable: usize,
        _direction: BranchDirection,
        _value: f64,
        _parent_bound: f64,
        _child_bound: f64,
    ) {
        // Default: do nothing
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Get the fractional part of a value, normalized to [0, 0.5].
/// Returns 0.0 if the value is integral within tolerance.
fn fractionality(val: f64) -> f64 {
    let frac = val - val.floor();
    if frac < 1e-6 || frac > 1.0 - 1e-6 {
        0.0
    } else {
        frac.min(1.0 - frac)
    }
}

/// Check if a value is integer within tolerance.
fn is_integral(val: f64) -> bool {
    (val - val.round()).abs() < 1e-6
}

/// Get the list of fractional integer variable indices.
pub fn fractional_variables(solution: &[f64], problem: &LpProblem) -> Vec<usize> {
    let mut result = Vec::new();
    for j in 0..problem.num_cols {
        if problem.integrality[j] == Integrality::Continuous {
            continue;
        }
        if !is_integral(solution[j]) {
            result.push(j);
        }
    }
    result
}

/// Compute the product score used by reliability branching.
/// score = (1 - mu) * min(d_down, d_up) + mu * max(d_down, d_up)
/// where mu is typically 1/6.
fn product_score(d_down: f64, d_up: f64) -> f64 {
    let mu = 1.0 / 6.0;
    let min_d = d_down.min(d_up);
    let max_d = d_down.max(d_up);
    (1.0 - mu) * min_d + mu * max_d
}

// ---------------------------------------------------------------------------
// First Fractional
// ---------------------------------------------------------------------------

/// Simplest branching rule: select the first fractional integer variable.
///
/// This is a baseline strategy useful for testing. Production solvers
/// use more sophisticated rules.
pub struct FirstFractional;

impl FirstFractional {
    /// Create a new first-fractional branching rule.
    pub fn new() -> Self {
        Self
    }
}

impl Default for FirstFractional {
    fn default() -> Self {
        Self::new()
    }
}

impl BranchingRule for FirstFractional {
    fn select_variable(
        &mut self,
        solution: &[f64],
        problem: &LpProblem,
        _lower_bound: f64,
    ) -> Option<BranchCandidate> {
        for j in 0..problem.num_cols {
            if problem.integrality[j] == Integrality::Continuous {
                continue;
            }
            let val = solution[j];
            if !is_integral(val) {
                return Some(BranchCandidate {
                    variable: j,
                    value: val,
                    score: fractionality(val),
                    down_bound: None,
                    up_bound: None,
                });
            }
        }
        None
    }

    fn name(&self) -> &str {
        "FirstFractional"
    }
}

// ---------------------------------------------------------------------------
// Most Fractional
// ---------------------------------------------------------------------------

/// Select the variable whose value is closest to 0.5 (most fractional).
///
/// Intuition: variables close to 0.5 create the most balanced branches,
/// which tends to lead to faster exploration of the search tree.
pub struct MostFractional;

impl MostFractional {
    /// Create a new most-fractional branching rule.
    pub fn new() -> Self {
        Self
    }
}

impl Default for MostFractional {
    fn default() -> Self {
        Self::new()
    }
}

impl BranchingRule for MostFractional {
    fn select_variable(
        &mut self,
        solution: &[f64],
        problem: &LpProblem,
        _lower_bound: f64,
    ) -> Option<BranchCandidate> {
        let mut best: Option<BranchCandidate> = None;
        let mut best_score = -1.0;

        for j in 0..problem.num_cols {
            if problem.integrality[j] == Integrality::Continuous {
                continue;
            }

            let val = solution[j];
            let frac = fractionality(val);

            if frac > 1e-6 && frac > best_score {
                best_score = frac;
                best = Some(BranchCandidate {
                    variable: j,
                    value: val,
                    score: frac,
                    down_bound: None,
                    up_bound: None,
                });
            }
        }

        best
    }

    fn name(&self) -> &str {
        "MostFractional"
    }
}

// ---------------------------------------------------------------------------
// Pseudo-Cost Branching (Reliability Branching)
// ---------------------------------------------------------------------------

/// Pseudo-cost data for a single variable.
#[derive(Debug, Clone)]
struct PseudoCostEntry {
    /// Moving average of observed deductions and conflicts.
    signal: f64,
    /// Sum of per-unit bound improvements when branching down.
    down_cost_sum: f64,
    /// Number of times we branched down on this variable.
    down_count: usize,
    /// Sum of per-unit bound improvements when branching up.
    up_cost_sum: f64,
    /// Number of times we branched up on this variable.
    up_count: usize,
}

impl PseudoCostEntry {
    fn new() -> Self {
        Self {
            signal: 0.,
            down_cost_sum: 0.0,
            down_count: 0,
            up_cost_sum: 0.0,
            up_count: 0,
        }
    }

    /// Average down pseudo-cost (per-unit improvement).
    fn down_cost(&self) -> f64 {
        if self.down_count == 0 {
            1.0 // default
        } else {
            self.down_cost_sum / self.down_count as f64
        }
    }

    /// Average up pseudo-cost.
    fn up_cost(&self) -> f64 {
        if self.up_count == 0 {
            1.0 // default
        } else {
            self.up_cost_sum / self.up_count as f64
        }
    }

    /// Whether this variable has been initialized (observed at least once in each direction).
    fn is_reliable(&self, min_reliable: usize) -> bool {
        self.down_count >= min_reliable && self.up_count >= min_reliable
    }
}

/// Experimental ordering policy. The cache contains no proof information.
pub(super) fn use_history() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("XEPA_BRANCH_HISTORY").as_deref() != Ok("0"))
}

/// Shift before multiplying so a flat direction does not erase evidence
/// of a useful gain on the other side of the split.
pub(super) fn shifted_product(down: f64, up: f64) -> f64 {
    ((1e-7 + down.max(0.)) * (1e-7 + up.max(0.))).min(f64::MAX)
}

#[derive(Clone, Default)]
struct ProbeHistory {
    epoch: u64,
    recent: std::collections::HashMap<usize, ProbeScore>,
}

#[derive(Clone, Copy)]
struct ProbeScore {
    epoch: u64,
    split: f64,
    product: Option<f64>,
    cutoffs: f64,
}

impl ProbeHistory {
    fn record(&mut self, j: usize, x: f64, gains: [Option<f64>; 2], cutoffs: u8) {
        let product = match gains {
            [Some(d), Some(u)] if d.is_finite() && u.is_finite() => Some(shifted_product(d, u)),
            _ => None,
        };
        if product.is_none() && cutoffs == 0 {
            return;
        }
        // A proven infeasible direction is a censored observation.
        // Keep it out of the objective-unit pseudo-cost sum.
        let past = self
            .recent
            .get(&j)
            .map_or(0., |entry| entry.cutoffs * self.decay(entry));
        self.recent.insert(
            j,
            ProbeScore {
                epoch: self.epoch,
                split: x.floor(),
                product,
                cutoffs: 0.75 * past + 0.25 * f64::from(cutoffs),
            },
        );
    }

    fn decay(&self, entry: &ProbeScore) -> f64 {
        let age = self.epoch.saturating_sub(entry.epoch);
        if age >= 64 {
            0.
        } else {
            (-(age as f64) / 8.).exp2()
        }
    }

    fn rank(&self, j: usize, x: f64, base: f64) -> f64 {
        let Some(entry) = self.recent.get(&j) else {
            return base;
        };
        let weight = self.decay(entry);
        // A different integer split can have very different measured gains.
        // Preserve only the smoothed variable-level cutoff activity there.
        let score = if x.floor() == entry.split
            && let Some(local) = entry.product
        {
            let mix = 0.5 * weight;
            (1. - mix) * base + mix * local
        } else {
            base
        };
        (score * (1. + weight * entry.cutoffs)).min(f64::MAX)
    }
}

/// Reliability Branching with pseudo-costs.
///
/// Tracks pseudo-cost estimates for each integer variable. When a variable
/// has been branched on enough times (reliability count), uses the pseudo-cost
/// to estimate bound improvement. For uninitialized variables, falls back
/// to strong branching (or most-fractional in this simplified version).
#[derive(Clone)]
pub struct ReliabilityBranching {
    /// Pseudo-cost data per variable.
    pseudo_costs: Vec<PseudoCostEntry>,
    history: Option<ProbeHistory>,
    /// Pool observations in each direction for sparse branch histories.
    pooled: bool,
    total: PseudoCostEntry,
    /// Minimum number of observations before a variable is considered "reliable".
    pub min_reliable: usize,
    /// Whether pseudo_costs has been initialized.
    initialized: bool,
}

impl ReliabilityBranching {
    /// Create a new reliability branching rule.
    pub fn new(min_reliable: usize) -> Self {
        Self {
            pseudo_costs: Vec::new(),
            history: use_history().then(ProbeHistory::default),
            pooled: false,
            total: PseudoCostEntry::new(),
            min_reliable,
            initialized: false,
        }
    }

    pub(crate) fn pooled() -> Self {
        Self {
            pooled: true,
            ..Self::new(4)
        }
    }

    pub(crate) fn uncertain(&self, j: usize) -> bool {
        self.pseudo_costs
            .get(j)
            .is_none_or(|e| !e.is_reliable(self.min_reliable))
    }
    // Pool by observation count. A variable with no history gets the
    // directional mean, and two observations carry as much weight as the
    // prior. These are estimates for ordering only, never pruning bounds.
    pub(super) fn prior(&self) -> Option<(f64, f64)> {
        if !self.pooled {
            return None;
        }
        let total = &self.total;
        (total.down_count > 0 && total.up_count > 0).then(|| (total.down_cost(), total.up_cost()))
    }

    pub(super) fn directional_cost(&self, j: usize) -> (f64, f64) {
        let (down, up) = self.prior().unwrap_or((1., 1.));
        let Some(pc) = self.pseudo_costs.get(j) else {
            return (down, up);
        };
        (
            (pc.down_cost_sum + 2. * down) / (pc.down_count as f64 + 2.),
            (pc.up_cost_sum + 2. * up) / (pc.up_count as f64 + 2.),
        )
    }

    /// Estimate the sum of fractional rounding losses, excluding the
    /// split variable whose direction is known for each child.
    pub(super) fn completion_loss(&self, p: &LpProblem, x: &[f64], split: usize) -> f64 {
        let Some((down, up)) = self.prior() else {
            return 0.;
        };
        let mut total = 0.;
        for (j, &v) in x.iter().enumerate() {
            if j == split || p.integrality[j] == Integrality::Continuous || is_integral(v) {
                continue;
            }
            let pc = &self.pseudo_costs[j];
            let d = (pc.down_cost_sum + 2. * down) / (pc.down_count as f64 + 2.);
            let u = (pc.up_cost_sum + 2. * up) / (pc.up_count as f64 + 2.);
            total += (d * (v - v.floor())).min(u * (v.ceil() - v));
        }
        total
    }

    /// Rank unreliable candidates by expected product gain, then let
    /// both strong LPs measure the actual improvement. A direction
    /// with little evidence borrows the global per-unit cost.
    pub(super) fn probe_score(&self, j: usize, x: f64, (down, up): (f64, f64)) -> f64 {
        let pc = &self.pseudo_costs[j];
        let d = (pc.down_cost_sum + 2. * down) / (2. + pc.down_count as f64);
        let u = (pc.up_cost_sum + 2. * up) / (2. + pc.up_count as f64);
        let f = x - x.floor();
        let gain = if let Some(cache) = &self.history {
            cache.rank(j, x, shifted_product(d * f, u * (1. - f)))
        } else {
            d.max(1e-7) * u.max(1e-7) * f * (1. - f)
        };
        gain * (1. + 0.08 * pc.signal)
    }

    /// Initialize pseudo-cost storage for a problem.
    fn ensure_initialized(&mut self, num_cols: usize) {
        if !self.initialized || self.pseudo_costs.len() != num_cols {
            self.pseudo_costs = vec![PseudoCostEntry::new(); num_cols];
            self.total = PseudoCostEntry::new();
            if let Some(cache) = &mut self.history {
                *cache = ProbeHistory::default();
            }
            self.initialized = true;
        }
    }
}

impl BranchingRule for ReliabilityBranching {
    fn observe_probe(&mut self, j: usize, x: f64, gains: [Option<f64>; 2], cutoffs: u8) {
        if let Some(cache) = &mut self.history {
            cache.record(j, x, gains, cutoffs);
        }
    }

    fn observe_domain(&mut self, j: usize, deductions: usize, conflict: bool) {
        if let Some(e) = self.pseudo_costs.get_mut(j) {
            e.signal = 0.8 * e.signal
                + 0.2 * ((deductions as f64).ln_1p().min(4.) + if conflict { 4. } else { 0. });
        }
    }
    fn reliability_history(&self) -> Option<&ReliabilityBranching> {
        Some(self)
    }

    fn select_variable(
        &mut self,
        solution: &[f64],
        problem: &LpProblem,
        lower_bound: f64,
    ) -> Option<BranchCandidate> {
        self.select_preferred(solution, problem, lower_bound, &[])
    }

    fn select_preferred(
        &mut self,
        solution: &[f64],
        problem: &LpProblem,
        _lower_bound: f64,
        defer: &[bool],
    ) -> Option<BranchCandidate> {
        let mut best_deferred = true;
        self.ensure_initialized(problem.num_cols);
        if let Some(cache) = &mut self.history {
            cache.epoch = cache.epoch.saturating_add(1);
        }

        let mut best: Option<BranchCandidate> = None;
        let mut best_score = -1.0;

        let prior = self.prior();
        for (j, &val) in solution.iter().enumerate() {
            if problem.integrality[j] == Integrality::Continuous || is_integral(val) {
                continue;
            }
            let f_down = val - val.floor(); // fractional part
            let f_up = val.ceil() - val;

            let pc = &self.pseudo_costs[j];

            let score = if let Some((down, up)) = prior {
                self.probe_score(j, val, (down, up))
            } else if pc.is_reliable(self.min_reliable) {
                // Use pseudo-costs
                let d_down = pc.down_cost() * f_down;
                let d_up = pc.up_cost() * f_up;
                if let Some(cache) = &self.history {
                    cache.rank(j, val, shifted_product(d_down, d_up))
                } else {
                    product_score(d_down, d_up)
                }
            } else {
                // Fallback: most fractional
                fractionality(val)
            };

            // Achterberg hybrid ordering signal (conflict + inference + cutoff activity).
            // Always active, including under dual degeneracy (`score ~ 0`). Never enters dual bounds.
            let hybrid_boost = pc.signal.max(0.0).ln_1p();
            let hybrid_score = score * (1.0 + 0.25 * hybrid_boost) + 1e-6 * hybrid_boost;
            // Preserve score in objective units for other consumers.
            let rank = hybrid_score * exposure(problem, j);
            let deferred = defer.get(j).copied().unwrap_or(false);
            if (best_deferred && !deferred) || (best_deferred == deferred && rank > best_score) {
                best_deferred = deferred;
                best_score = rank;

                let pc = &self.pseudo_costs[j];
                best = Some(BranchCandidate {
                    variable: j,
                    value: val,
                    score,
                    down_bound: if pc.down_count > 0 {
                        Some(_lower_bound + pc.down_cost() * f_down)
                    } else {
                        None
                    },
                    up_bound: if pc.up_count > 0 {
                        Some(_lower_bound + pc.up_cost() * f_up)
                    } else {
                        None
                    },
                });
            }
        }

        best
    }

    fn name(&self) -> &str {
        "ReliabilityBranching"
    }

    fn update(
        &mut self,
        variable: usize,
        direction: BranchDirection,
        value: f64,
        parent_bound: f64,
        child_bound: f64,
    ) {
        if variable >= self.pseudo_costs.len() {
            return;
        }

        if !child_bound.is_finite() || !parent_bound.is_finite() || !value.is_finite() {
            return;
        }
        // Tiny distances magnify LP noise and dominate the pooled prior.
        // Limit the extrapolation to fifty times the measured improvement.
        let improvement = (child_bound - parent_bound).max(0.0);

        match direction {
            BranchDirection::Down => {
                let f_down = value - value.floor();
                if f_down > 1e-8 {
                    let per_unit = improvement / f_down.max(0.02);
                    if !per_unit.is_finite() {
                        return;
                    }
                    self.total.down_cost_sum += per_unit;
                    self.total.down_count += 1;
                    self.pseudo_costs[variable].down_cost_sum += per_unit;
                    self.pseudo_costs[variable].down_count += 1;
                }
            }
            BranchDirection::Up => {
                let f_up = value.ceil() - value;
                if f_up > 1e-8 {
                    let per_unit = improvement / f_up.max(0.02);
                    if !per_unit.is_finite() {
                        return;
                    }
                    self.total.up_cost_sum += per_unit;
                    self.total.up_count += 1;
                    self.pseudo_costs[variable].up_cost_sum += per_unit;
                    self.pseudo_costs[variable].up_count += 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::lp::ObjSense;
    use xepa_core::sparse::CscMatrix;

    #[test]
    fn probe_history_expires_and_cannot_become_a_child_bound() {
        let mut rule = ReliabilityBranching::pooled();
        rule.history = Some(ProbeHistory::default());
        let p = binary_mip();
        let x = [0.5, 0.5];
        rule.select_variable(&x, &p, 0.);
        for j in 0..2 {
            for dir in [BranchDirection::Down, BranchDirection::Up] {
                rule.update(j, dir, 0.5, 0., 1.);
            }
        }
        rule.observe_probe(1, 0.5, [Some(100.), Some(200.)], 0);
        let chosen = rule.select_variable(&x, &p, 0.).unwrap();
        assert_eq!(chosen.variable, 1);
        assert_eq!(chosen.down_bound, Some(1.));
        assert_eq!(chosen.up_bound, Some(1.));
        let h = rule.history.as_mut().unwrap();
        assert_eq!(h.rank(1, 1.5, 2.), 2.);
        h.epoch += 64;
        assert_eq!(h.rank(1, 0.5, 2.), 2.);
        h.record(0, 0.5, [Some(f64::INFINITY), None], 1);
        assert!(h.rank(0, 0.5, 2.) > 2.);
        assert!(h.recent[&0].product.is_none());
        assert!(shifted_product(0., 1.) > shifted_product(0., 0.));
    }

    fn binary_mip() -> LpProblem {
        // min x0 + 2*x1
        // s.t. x0 + x1 >= 1
        //      x0, x1 in {0,1}
        let rows = vec![0, 0];
        let cols = vec![0, 1];
        let vals = vec![1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 2);

        LpProblem {
            name: "binary_mip".to_string(),
            num_rows: 1,
            num_cols: 2,
            a_matrix,
            cost: vec![1.0, 2.0],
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

    fn mixed_mip() -> LpProblem {
        // min x0 + x1 + x2
        // s.t. x0 + x1 + x2 <= 5
        //      x0 in {0..10} integer, x1 in {0,1}, x2 continuous
        let rows = vec![0, 0, 0];
        let cols = vec![0, 1, 2];
        let vals = vec![1.0, 1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 1, 3);

        LpProblem {
            name: "mixed_mip".to_string(),
            num_rows: 1,
            num_cols: 3,
            a_matrix,
            cost: vec![1.0, 1.0, 1.0],
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![10.0, 1.0, 5.0],
            row_lower: vec![f64::NEG_INFINITY],
            row_upper: vec![5.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "x2".into()],
            row_names: vec!["c0".into()],
            integrality: vec![
                Integrality::Integer,
                Integrality::Binary,
                Integrality::Continuous,
            ],
        }
    }

    #[test]
    fn preferred_branching_keeps_original_values_and_falls_back_inside_an_orbit() {
        let p = mixed_mip();
        let mut rule = ReliabilityBranching::pooled();
        let defer = [true, false, false];
        let candidate = rule
            .select_preferred(&[1.5, 0.1, 2.7], &p, 0., &defer)
            .unwrap();
        assert_eq!((candidate.variable, candidate.value), (1, 0.1));
        let candidate = rule
            .select_preferred(&[1.5, 0., 2.7], &p, 0., &defer)
            .unwrap();
        assert_eq!((candidate.variable, candidate.value), (0, 1.5));
        assert!(
            rule.select_preferred(&[1., 0., 2.7], &p, 0., &defer)
                .is_none()
        );
    }

    #[test]
    fn fractionality_test() {
        assert!((fractionality(0.5) - 0.5).abs() < 1e-8);
        assert!((fractionality(0.3) - 0.3).abs() < 1e-8);
        assert!((fractionality(0.7) - 0.3).abs() < 1e-8);
        assert!(fractionality(1.0) < 1e-6);
        assert!(fractionality(0.0) < 1e-6);
        assert!(fractionality(3.0) < 1e-6);
    }

    #[test]
    fn fractional_variables_test() {
        let problem = mixed_mip();
        // x0=1.5 (integer, fractional), x1=0.3 (binary, fractional), x2=2.7 (continuous, ignored)
        let solution = vec![1.5, 0.3, 2.7];
        let frac = fractional_variables(&solution, &problem);
        assert_eq!(frac, vec![0, 1]); // x2 is continuous, not included
    }

    #[test]
    fn no_fractional_variables() {
        let problem = binary_mip();
        let solution = vec![1.0, 0.0]; // integral
        let frac = fractional_variables(&solution, &problem);
        assert!(frac.is_empty());
    }

    #[test]
    fn first_fractional_selects_first() {
        let problem = binary_mip();
        let mut rule = FirstFractional::new();

        let solution = vec![0.3, 0.7];
        let candidate = rule.select_variable(&solution, &problem, 0.0);
        assert!(candidate.is_some());
        assert_eq!(candidate.unwrap().variable, 0);
    }

    #[test]
    fn first_fractional_returns_none_for_integral() {
        let problem = binary_mip();
        let mut rule = FirstFractional::new();

        let solution = vec![1.0, 0.0];
        assert!(rule.select_variable(&solution, &problem, 0.0).is_none());
    }

    #[test]
    fn most_fractional_selects_closest_to_half() {
        let problem = mixed_mip();
        let mut rule = MostFractional::new();

        // x0=1.5 (frac=0.5), x1=0.3 (frac=0.3), x2=continuous
        let solution = vec![1.5, 0.3, 2.7];
        let candidate = rule.select_variable(&solution, &problem, 0.0);
        assert!(candidate.is_some());
        let c = candidate.unwrap();
        assert_eq!(c.variable, 0); // x0 has frac=0.5, highest
        assert!((c.score - 0.5).abs() < 1e-8);
    }

    #[test]
    fn most_fractional_name() {
        let rule = MostFractional::new();
        assert_eq!(rule.name(), "MostFractional");
    }

    #[test]
    fn reliability_branching_fallback() {
        let problem = binary_mip();
        let mut rule = ReliabilityBranching::new(4);

        // Before any updates, should fall back to most-fractional
        let solution = vec![0.3, 0.7];
        let candidate = rule.select_variable(&solution, &problem, 0.0);
        assert!(candidate.is_some());
        // Both have same fractionality (0.3), so picks the first
        let c = candidate.unwrap();
        assert!((c.score - 0.3).abs() < 1e-8);
    }

    #[test]
    fn pooled_branching_scores_unseen_and_one_sided_variables_in_cost_units() {
        let mut rule = ReliabilityBranching::pooled();
        rule.history = None;
        let p = binary_mip();
        let x = [0.5, 0.5];
        rule.select_variable(&x, &p, 0.);
        rule.update(0, BranchDirection::Down, 0.5, 0., 6.);
        assert!(rule.prior().is_none());
        rule.update(0, BranchDirection::Up, 0.5, 0., 4.);
        rule.update(1, BranchDirection::Down, 0.5, 0., 12.);
        assert_eq!(rule.prior(), Some((18., 8.)));
        let c = rule.select_variable(&x, &p, 0.).unwrap();
        assert_eq!(c.variable, 1);
        assert_eq!(c.score, 40.);
        assert!(c.up_bound.is_none());

        // Identical observations with the shifted product still select the
        // same variable. Borrowed directional priors remain estimates.
        rule.history = Some(ProbeHistory::default());
        let shifted = rule.select_variable(&x, &p, 0.).unwrap();
        assert_eq!(shifted.variable, 1);
        assert_eq!(shifted.score, (10.0 + 1e-7) * (4.0 + 1e-7));
        assert!(shifted.up_bound.is_none());
    }

    #[test]
    fn probe_priority_uses_finite_directional_costs_and_caps_extrapolation() {
        let mut h = ReliabilityBranching::pooled();
        h.ensure_initialized(2);
        h.update(0, BranchDirection::Down, 1e-7, 0., 1.);
        h.update(0, BranchDirection::Up, 0.5, 0., 4.);
        h.update(1, BranchDirection::Down, 0.5, 0., f64::INFINITY);
        let prior = h.prior().unwrap();
        assert_eq!(prior, (50., 8.));
        h.update(1, BranchDirection::Down, 0.5, 0., 1.);
        let prior = h.prior().unwrap();
        assert!(h.probe_score(0, 0.45, prior) > h.probe_score(1, 0.5, prior));
        assert!(h.uncertain(1));
    }

    #[test]
    fn reliability_branching_with_updates() {
        let problem = binary_mip();
        let mut rule = ReliabilityBranching::new(1); // min_reliable=1

        // Update pseudo-costs for variable 0
        rule.select_variable(&vec![0.5, 0.5], &problem, 0.0); // initializes
        rule.update(0, BranchDirection::Down, 0.5, 0.0, 0.5);
        rule.update(0, BranchDirection::Up, 0.5, 0.0, 0.8);

        // Now variable 0 has pseudo-cost data
        let solution = vec![0.5, 0.5];
        let candidate = rule.select_variable(&solution, &problem, 0.0);
        assert!(candidate.is_some());
    }

    #[test]
    fn branch_direction_display() {
        assert_eq!(format!("{}", BranchDirection::Down), "down");
        assert_eq!(format!("{}", BranchDirection::Up), "up");
    }

    #[test]
    fn product_score_balanced() {
        // Equal improvements: score is the improvement itself
        let score = product_score(1.0, 1.0);
        assert!((score - 1.0).abs() < 1e-8);

        // Unbalanced: penalizes the smaller one
        // With similar total "weight", a balanced split scores higher
        let score_unbalanced = product_score(0.01, 2.0);
        let score_balanced = product_score(1.0, 1.0);
        // Balanced should score higher because the weighted sum penalizes
        // having a very small minimum even if the maximum is larger
        assert!(score_balanced > score_unbalanced);
    }
}

/// Structural prior for ordering only. Use the same score in the strong
/// shortlist and pseudocost fallback, never in a certified child bound.
pub(super) fn exposure(p: &LpProblem, j: usize) -> f64 {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("XEPA_BRANCH_EXPOSURE").as_deref() != Ok("0")) {
        return 1.;
    }
    let (rows, coeff) = p.a_matrix.col_slice(j);
    let mixed = coeff.iter().any(|a| a.abs() != 1.);
    (if mixed { 4.0 } else { 1.0 }) * (rows.len() as f64 + 1.).ln_1p()
}
