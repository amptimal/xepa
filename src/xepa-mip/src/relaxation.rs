use super::lookahead::Probe;
use super::*;
use cuts::CutSense;
use std::cell::RefCell;
use xepa_simplex::{
    SimplexConfig, SimplexStatus,
    session::{LpSession, LpView},
};

pub(super) fn augment_problem_with_cuts(problem: &LpProblem, cuts: &[Cut]) -> LpProblem {
    if cuts.is_empty() {
        return problem.clone();
    }

    let n_orig_rows = problem.num_rows;
    let n_cuts = cuts.len();
    let n_total_rows = n_orig_rows + n_cuts;

    // Collect existing COO triplets from the CSC matrix
    let mut coo_rows: Vec<usize> = Vec::new();
    let mut coo_cols: Vec<usize> = Vec::new();
    let mut coo_vals: Vec<f64> = Vec::new();

    for j in 0..problem.num_cols {
        let (ri, rv) = problem.a_matrix.col_slice(j);
        for (k, &row) in ri.iter().enumerate() {
            coo_rows.push(row);
            coo_cols.push(j);
            coo_vals.push(rv[k]);
        }
    }

    // Add cut rows
    let mut row_lower = problem.row_lower.clone();
    let mut row_upper = problem.row_upper.clone();
    let mut row_names = if problem.row_names.len() == n_orig_rows {
        problem.row_names.clone()
    } else {
        vec![]
    };

    for (ci, cut) in cuts.iter().enumerate() {
        let row_idx = n_orig_rows + ci;
        for (&col, &coeff) in cut.indices.iter().zip(cut.coefficients.iter()) {
            coo_rows.push(row_idx);
            coo_cols.push(col);
            coo_vals.push(coeff);
        }

        match cut.sense {
            CutSense::Le => {
                row_lower.push(f64::NEG_INFINITY);
                row_upper.push(cut.rhs);
            }
            CutSense::Ge => {
                row_lower.push(cut.rhs);
                row_upper.push(f64::INFINITY);
            }
            CutSense::Eq => {
                row_lower.push(cut.rhs);
                row_upper.push(cut.rhs);
            }
        }

        if !row_names.is_empty() {
            row_names.push(format!("cut_{}", ci));
        }
    }

    let a_matrix = xepa_core::CscMatrix::from_coo(
        &coo_rows,
        &coo_cols,
        &coo_vals,
        n_total_rows,
        problem.num_cols,
    );

    LpProblem {
        name: problem.name.clone(),
        num_rows: n_total_rows,
        num_cols: problem.num_cols,
        a_matrix,
        cost: problem.cost.clone(),
        col_lower: problem.col_lower.clone(),
        col_upper: problem.col_upper.clone(),
        row_lower,
        row_upper,
        offset: problem.offset,
        sense: problem.sense,
        col_names: problem.col_names.clone(),
        row_names,
        integrality: problem.integrality.clone(),
    }
}
/// Propagate finite bounds solely for evaluating a dual certificate. For
/// each side sum a lower enclosure of the other terms. Round every operation
/// outward and skip infinite residuals. Never change the primal model here.
pub fn implied_box(p: &LpProblem) -> (Vec<f64>, Vec<f64>) {
    propagate_box(p, p.col_lower.clone(), p.col_upper.clone())
}

/// Suppose the objective is at most cap. The objective row then bounds
/// costly columns and may indirectly bound unpriced slack variables. Points
/// excluded by this temporary box cost more than cap, so min(cap, support)
/// is an unconditional lower bound even for a poor trial objective.
/// Never use the restricted prices as global reduced costs.
fn capped_support(p: &LpProblem, y: &[f64], cap: f64) -> Option<f64> {
    if !cap.is_finite() || p.sense != ObjSense::Minimize || y.len() != p.num_rows {
        return None;
    }
    let (mut lo, mut hi) = (p.col_lower.clone(), p.col_upper.clone());
    let mut minimum = p.offset;
    for (j, &c) in p.cost.iter().enumerate() {
        if c != 0. {
            let x = if c > 0. { lo[j] } else { hi[j] };
            minimum = c.mul_add(x, minimum).next_down();
        }
    }
    let allowance = (cap - minimum).next_up();
    if !allowance.is_finite() || allowance < 0. {
        return None;
    }
    let mut changed = false;
    for (j, &c) in p.cost.iter().enumerate() {
        if c > 0. {
            let upper = (lo[j] + (allowance / c).next_up()).next_up();
            if upper < hi[j] {
                hi[j] = upper;
                changed = true;
            }
        } else if c < 0. {
            let lower = (hi[j] - (allowance / (-c)).next_up()).next_down();
            if lower > lo[j] {
                lo[j] = lower;
                changed = true;
            }
        }
    }
    if !changed {
        return None;
    }
    let (lo, hi) = propagate_box(p, lo, hi);
    enclosed_bound(p, &project_prices(p.into(), y), &lo, &hi).map(|value| value.min(cap))
}

fn propagate_box(p: &LpProblem, lo: Vec<f64>, hi: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    propagate_rows(p, &p.a_matrix.to_csr(), lo, hi)
}

pub(super) fn propagate_rows(
    p: &LpProblem,
    a: &xepa_core::CsrMatrix,
    mut lo: Vec<f64>,
    mut hi: Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let mut terms = Vec::new();
    for _ in 0..6 {
        let mut changed = false;
        for i in 0..p.num_rows {
            let (js, vs) = a.row_slice(i);
            for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !rhs.is_finite() {
                    continue;
                }
                terms.clear();
                let mut inf = 0;
                let mut sum = 0.;
                for (&j, &v) in js.iter().zip(vs) {
                    let c = v * sign;
                    let lower = (c * if c > 0. { lo[j] } else { hi[j] }).next_down();
                    if lower.is_finite() {
                        sum = (sum + lower).next_down();
                    } else {
                        inf += 1;
                    }
                    terms.push(lower);
                }
                if inf > 1 || !sum.is_finite() {
                    continue;
                }
                for ((&j, &v), &lower) in js.iter().zip(vs).zip(&terms) {
                    let c = v * sign;
                    if c == 0. || (inf == 1 && lower.is_finite()) {
                        continue;
                    }
                    let residual = if inf == 1 {
                        sum
                    } else {
                        (sum - lower).next_down()
                    };
                    let limit = (rhs - residual).next_up() / c;
                    if c > 0. && limit.next_up() < hi[j] && limit.next_up() >= lo[j] {
                        hi[j] = limit.next_up();
                        changed = true;
                    } else if c < 0. && limit.next_down() > lo[j] && limit.next_down() <= hi[j] {
                        lo[j] = limit.next_down();
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    (lo, hi)
}

/// Lagrangian lower bound for a minimization LP in original units. An
/// infinite support value is not a finite proof, even for small multipliers.
pub(super) fn dual_bound(p: &LpProblem, y: &[f64]) -> Option<f64> {
    priced_bound(p.into(), y, None)
}

/// A numerical basis failure can leave a useful primal and dual pair.
/// As for an interior point, only the independently enclosed support
/// can enter the tree. Neither the solver objective nor the failed
/// basis is a certificate. Do not expose its reduced costs for fixing.
pub(super) fn checked_point(p: &LpProblem, x: &[f64], y: &[f64]) -> Option<f64> {
    let checked = xepa_simplex::session::check_solution(p, x, y)?;
    if !checked.primal.is_finite() || checked.primal > 1e-7 || !checked.objective.is_finite() {
        return None;
    }
    let bound = point_bound(p, y, checked.objective)?;
    ((checked.objective - bound).abs() <= 1e-7 * checked.objective.abs().max(1.))
        .then_some(bound.min(checked.objective))
}

/// An interior point has no basic reduced costs. Independently enclose
/// support before using its dual vector as a lower bound. In particular,
/// a tiny wrong sign on an open variable cannot be ignored.
pub(super) fn point_bound(p: &LpProblem, y: &[f64], objective: f64) -> Option<f64> {
    if p.sense != ObjSense::Minimize
        || !objective.is_finite()
        || y.len() != p.num_rows
        || y.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let projected = project_prices(p.into(), y);
    let direct = enclosed_bound(p, &projected, &p.col_lower, &p.col_upper);
    let scale = objective.abs().max(1.);
    if direct.is_some_and(|v| objective - v <= 1e-7 * scale) {
        return direct;
    }
    let (lo, hi) = implied_box(p);
    let implied = enclosed_bound(p, &projected, &lo, &hi);
    if implied.is_some_and(|v| objective - v <= 1e-7 * scale) {
        return implied;
    }
    // Interior prices can leave roundoff on columns with very large
    // capacities. Quantization only proposes a vector. Recompute its full
    // outward-rounded support before accepting any improvement.
    let mut best = capped_support(p, &projected, objective + scale)
        .into_iter()
        .chain(implied)
        .chain(direct)
        .reduce(f64::max);
    let mut trial = projected.clone();
    for grid in [1e8, 1e6, 1e4, 1e2] {
        if best.is_some_and(|v| objective - v <= 1e-7 * scale) || xepa_core::execution::cancelled()
        {
            break;
        }
        for (t, &v) in trial.iter_mut().zip(&projected) {
            *t = (v * grid).round() / grid;
        }
        if let Some(lower) = enclosed_bound(p, &trial, &lo, &hi) {
            best = Some(best.map_or(lower, |v| v.max(lower)));
        }
    }
    best
}

fn project_prices(p: LpView<'_>, y: &[f64]) -> Vec<f64> {
    // Project onto the row sign cone first. Recompute *all* structural
    // reduced costs from the projected vector, including free columns.
    y.iter()
        .enumerate()
        .map(|(i, &v)| {
            if v > 0. && !p.row_lower()[i].is_finite() || v < 0. && !p.row_upper()[i].is_finite() {
                0.
            } else {
                v
            }
        })
        .collect()
}

fn priced_bound(p: LpView<'_>, y: &[f64], mut prices: Option<&mut Vec<f64>>) -> Option<f64> {
    if y.len() != p.num_rows() || p.sense() != ObjSense::Minimize {
        return None;
    }
    let y = project_prices(p, y);
    let mut value = p.offset();
    let mut add = |d: f64, l: f64, h: f64| {
        if d != 0. {
            value += d * if d > 0. { l } else { h };
        }
    };
    for (i, &d) in y.iter().enumerate() {
        add(d, p.row_lower()[i], p.row_upper()[i]);
    }
    let mut implied = None;
    for j in 0..p.num_cols() {
        let mut dot = 0.;
        p.visit_column(j, |i, a| dot += a * y[i]);
        let d = p.cost()[j] - dot;
        if let Some(ref mut col) = prices {
            col.push(d);
        }
        if (d < 0. && !p.col_upper()[j].is_finite()) || (d > 0. && !p.col_lower()[j].is_finite()) {
            let (lo, hi) = implied.get_or_insert_with(|| implied_box(p.model()));
            add(d, lo[j], hi[j]);
        } else {
            add(d, p.col_lower()[j], p.col_upper()[j]);
        }
    }
    if value.is_finite() {
        return Some(value);
    }
    // A limiting price can give an unbounded column a wrong-sign reduced
    // cost by one ulp. Try nearby prices, never round a reduced cost to zero.
    if let Some(ref mut col) = prices {
        col.clear();
    }
    let (lo, hi) = implied?;
    [1. - 1e-10, 1. + 1e-10].into_iter().find_map(|factor| {
        let prices: Vec<_> = y.iter().map(|v| v * factor).collect();
        enclosed_bound(p.model(), &prices, &lo, &hi)
    })
}

// Evaluate the lower support over the row and column boxes, enclosing
// each dot product and rounding each contribution toward minus infinity.
pub fn enclosed_bound(p: &LpProblem, y: &[f64], lo: &[f64], hi: &[f64]) -> Option<f64> {
    support(p, y, lo, hi, false)
}

fn support(p: &LpProblem, y: &[f64], lo: &[f64], hi: &[f64], feasibility: bool) -> Option<f64> {
    support_on(p.into(), y, feasibility, |j| (lo[j], hi[j]))
}

fn support_on(
    p: LpView<'_>,
    y: &[f64],
    feasibility: bool,
    mut bounds: impl FnMut(usize) -> (f64, f64),
) -> Option<f64> {
    if y.len() != p.num_rows() {
        return None;
    }
    // Limit the growth of outward-rounding error when many small terms
    // follow a large offset. Each block and the outer sum stay lower bounds.
    let mut total = if feasibility { 0. } else { p.offset() };
    let mut bound = 0.0;
    for (i, &v) in y.iter().enumerate() {
        if i % 64 == 0 && bound != 0. {
            total = (total + bound).next_down();
            bound = 0.;
        }
        if v != 0. {
            let side = if v > 0. {
                p.row_lower()[i]
            } else {
                p.row_upper()[i]
            };
            if !side.is_finite() || !v.is_finite() {
                return None;
            }
            bound = v.mul_add(side, bound).next_down();
        }
    }
    for j in 0..p.num_cols() {
        if j % 64 == 0 && bound != 0. {
            total = (total + bound).next_down();
            bound = 0.;
        }
        let (lower, upper) = bounds(j);
        let c = if feasibility { 0. } else { p.cost()[j] };
        let (mut low, mut high) = (c, c);
        p.visit_column(j, |i, a| {
            if y[i] != 0. && a != 0. {
                low = (-a).mul_add(y[i], low).next_down();
                high = (-a).mul_add(y[i], high).next_up();
            }
        });
        if !low.is_finite() || !high.is_finite() || lower > upper {
            return None;
        }
        if low == 0. && high == 0. {
            continue;
        }
        let mut best = f64::INFINITY;
        for x in [lower, upper] {
            let rc = if x >= 0. { low } else { high };
            if x.is_finite() {
                best = best.min(rc.mul_add(x, bound).next_down());
            } else if x.is_nan() || (x > 0. && rc < 0.) || (x < 0. && rc > 0.) {
                return None;
            }
        }
        if !best.is_finite() {
            return None;
        }
        bound = best;
    }
    let bound = if bound == 0. {
        total
    } else {
        (total + bound).next_down()
    };
    bound.is_finite().then_some(bound)
}

fn interval_infeasible(p: &LpProblem) -> bool {
    let (lower, upper) = implied_box(p);
    let mut lo = vec![0.; p.num_rows];
    let mut hi = lo.clone();
    for j in 0..p.num_cols {
        let (rows, vals) = p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(vals) {
            if a == 0. {
                continue;
            }
            let l = a * lower[j];
            let u = a * upper[j];
            lo[i] = (lo[i] + l.min(u).next_down()).next_down();
            hi[i] = (hi[i] + l.max(u).next_up()).next_up();
        }
    }
    (0..p.num_rows).any(|i| lo[i] > p.row_upper[i] + 1e-7 || hi[i] < p.row_lower[i] - 1e-7)
}

/// Check infeasibility independently of the simplex termination code. Most
/// branching conflicts can be witnessed by a single contradictory interval.
/// Otherwise solve an elastic LP and verify its positive dual lower bound.
#[cfg(test)]
fn infeasibility_witness(p: &LpProblem, deadline: Option<Instant>) -> bool {
    elastic_witness(p, deadline, &Default::default())
}
fn elastic_witness(
    p: &LpProblem,
    deadline: Option<Instant>,
    ray: &RefCell<Option<Vec<f64>>>,
) -> bool {
    if interval_infeasible(p) {
        return true;
    }
    let mut q = p.clone();
    q.offset = 0.;
    q.cost.fill(0.);
    q.sense = ObjSense::Minimize;
    for i in 0..q.num_rows {
        for a in [-1., 1.] {
            q.a_matrix.row_indices.push(i);
            q.a_matrix.values.push(a);
            q.a_matrix.col_ptrs.push(q.a_matrix.values.len());
            q.col_lower.push(0.);
            q.col_upper.push(f64::INFINITY);
            q.cost.push(1.);
        }
    }
    q.num_cols = q.cost.len();
    q.a_matrix.ncols = q.num_cols;
    q.col_names.clear();
    q.integrality = vec![xepa_core::lp::Integrality::Continuous; q.num_cols];
    let remaining = deadline.map_or(f64::INFINITY, |t| {
        t.saturating_duration_since(Instant::now()).as_secs_f64()
    });
    if remaining == 0. {
        return false;
    }
    let r = xepa_simplex::DualSimplexSolver::new(SimplexConfig {
        time_limit: remaining,
        max_iterations: (12 * p.num_rows).max(4096),
        use_perturbation: false,
        ..Default::default()
    })
    .solve_lp(&q);
    // Unit-cost violation variables constrain the elastic dual to [-1,1].
    let y: Vec<_> = r.y.iter().map(|v| v.clamp(-1., 1.)).collect();
    if sparse_contradiction(p, &y)
        || dual_bound(&q, &y).is_some_and(|v| v > 1e-7 * q.num_rows.max(1) as f64)
    {
        ray.replace(Some(y));
        true
    } else {
        false
    }
}

// For a feasible point with row residuals at most eps, a combination of
// inequalities can lose at most eps * ||y||_1. The full elastic objective
// test charges eps even for rows that do not participate in this proof.
// Recheck the combination with zero objective on the original node box.
fn sparse_contradiction(p: &LpProblem, prices: &[f64]) -> bool {
    if prices.len() != p.num_rows || !prices.iter().all(|v| v.is_finite()) {
        return false;
    }
    let y: Vec<_> = prices
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if v.abs() < 1e-12
                || (v > 0. && !p.row_lower[i].is_finite())
                || (v < 0. && !p.row_upper[i].is_finite())
            {
                0.
            } else {
                v
            }
        })
        .collect();
    let norm = y.iter().fold(0f64, |a, v| (a + v.abs()).next_up());
    let tol = (norm.max(1.) * 1e-7).next_up();
    if support(p, &y, &p.col_lower, &p.col_upper, true).is_some_and(|v| v > tol) {
        return true;
    }
    // A rounded residual at an unbounded column may give infinite
    // support. Reprice using only outward-rounded implied intervals.
    let (lo, hi) = implied_box(p);
    support(p, &y, &lo, &hi, true).is_some_and(|v| v > tol)
}

/// A propagated box can already price out a node. Round each fused
/// contribution downward, including for negative costs. An unbounded
/// direction or numerical overflow leaves the decision to the LP.
fn box_lower_bound(p: LpView<'_>) -> Option<f64> {
    if p.sense() != ObjSense::Minimize {
        return None;
    }
    let mut bound = p.offset();
    for (j, &c) in p.cost().iter().enumerate() {
        if c == 0. {
            continue;
        }
        let x = if c > 0. {
            p.col_lower()[j]
        } else {
            p.col_upper()[j]
        };
        bound = c.mul_add(x, bound);
        if !bound.is_finite() {
            return None;
        }
        bound = bound.next_down();
    }
    bound.is_finite().then_some(bound)
}

fn cutoff_result(bound: f64) -> LpRelaxResult {
    LpRelaxResult {
        status: LpStatus::Cutoff,
        solution: vec![],
        objective: bound,
    }
}

pub(super) fn failed(status: LpStatus) -> LpRelaxResult {
    LpRelaxResult {
        status,
        solution: vec![],
        objective: f64::INFINITY,
    }
}

pub struct SimpleLpSolver;
impl SimpleLpSolver {
    #[cfg(test)]
    pub(crate) fn solve_internal(p: &LpProblem, b: &[(usize, f64, f64)]) -> LpRelaxResult {
        SimpleLpSolver.solve_lp(p, b, &[])
    }
}
impl LpSolver for SimpleLpSolver {
    fn solve_lp_until(
        &self,
        p: &LpProblem,
        b: &[(usize, f64, f64)],
        cuts: &[Cut],
        deadline: Option<Instant>,
    ) -> LpRelaxResult {
        NodeLp::default().solve_lp_until(p, b, cuts, deadline)
    }
    fn solve_lp(&self, p: &LpProblem, b: &[(usize, f64, f64)], cuts: &[Cut]) -> LpRelaxResult {
        NodeLp::default().solve_lp(p, b, cuts)
    }
}

#[derive(Default)]
pub struct NodeLp {
    // Only the coordinator owns the cross-solve relaxation. Worker forks
    // cannot write sibling bounds or an incumbent cutoff into this slot.
    pub(super) root_memory: RefCell<Option<RootMemory>>,
    // A zero-gap proof needs node feasibility tighter than the
    // absolute proof budget, especially after outward propagation.
    pub(super) strict_proof: bool,
    pub(super) epoch_pivots: std::cell::Cell<usize>,
    // Resolve the optional recovery policy once per LP worker.
    barrier_recovery: std::cell::OnceCell<bool>,
    // A candidate Farkas ray must be verified again on the global box.
    ray: RefCell<Option<Vec<f64>>>,
    cut_work: RefCell<CutWork>,
    current_node: Option<usize>,
    // Prices from the verified support calculation on the current node.
    // Do not carry a sibling or a failed solve's prices into a new box.
    // Never used for pruning without a fresh support calculation.
    pub(super) root_prices: RefCell<super::restart::Prices>,
    priced: RefCell<Vec<f64>>,
    last_row_duals: RefCell<Vec<f64>>,
    priced_at: std::cell::Cell<Option<f64>>,
    // A lifted optimum has no basis. Store it only as a proposal for
    // the next solve. It must never supply tableau rows or reduced costs.
    lifted: RefCell<Option<(Vec<f64>, Vec<f64>)>>,
    deadline: Option<Instant>,
    cutoff: std::cell::Cell<Option<f64>>,
    cached: RefCell<Option<LpSession>>,
    tree: RefCell<Option<TreeSession>>,
    stopped: RefCell<Option<(Vec<f64>, Vec<f64>)>>,
}
/// Work on attempted separation LPs, including retries. Prices here
/// are for diagnostics only and have no authority to prune a node.
#[derive(Default)]
pub(super) struct CutWork {
    pub pivots: usize,
    pub refactors: usize,
    pub factor: Duration,
    first: usize,
    pub prices: Vec<f64>,
}
/// Warm LP state for successive MILP solves. Only the first cut-free
/// relaxation is retained. All integer proofs and node queues start fresh.
#[derive(Default)]
pub struct RootMemory {
    lp: Option<LpSession>,
    prices: Vec<f64>,
    reuses: usize,
    rebuilds: usize,
}
impl RootMemory {
    /// Rematch old LP multipliers across inserted rows and columns. Only
    /// the support recomputed on the current, unrestricted model is valid.
    pub fn transfer_bound(&self, p: &LpProblem) -> Option<f64> {
        if self.prices.is_empty() || p.validate().is_err() {
            return None;
        }
        super::transfer::transfer(p, self.lp.as_ref()?.model(), &self.prices)
    }
    // Any row multiplier is admissible if its entire current support can
    // be enclosed. Appended rows receive a zero multiplier. A deleted
    // row, changed cost, or new bound never inherits an old objective.
    pub(super) fn reprice(&self, p: &LpProblem) -> Option<f64> {
        if self.prices.is_empty() {
            return None;
        }
        let mut y = self.prices.clone();
        y.resize(p.num_rows, 0.);
        enclosed_bound(p, &y, &p.col_lower, &p.col_upper)
    }
    /// Successful root solves that started with compatible retained factors.
    pub fn reuses(&self) -> usize {
        self.reuses
    }
    pub fn rebuilds(&self) -> usize {
        self.rebuilds
    }
    pub fn has_basis(&self) -> bool {
        self.lp.as_ref().is_some_and(LpSession::has_basis)
    }
}

struct TreeSession {
    active: Vec<bool>,
    checkpoints: super::basis_cache::BasisCache,
    // Tableau multipliers use the current LP matrix, including all added
    // cuts. VUB/VLB substitutions are valid globally from the base model.
    base_cmir: Option<std::sync::Arc<crate::cmir::CmirSeparator>>,
    // Keep the same separation strategy for later rounds at this root.
    decimal: bool,
    // Branching changes bounds and cut rows, never the objective.
    sparse_objective: bool,
    lp: LpSession,
    cuts: Vec<Cut>,
    touched: Vec<usize>,
}

fn same_cut(l: &Cut, r: &Cut) -> bool {
    l.sense == r.sense
        && l.rhs == r.rhs
        && l.indices == r.indices
        && l.coefficients == r.coefficients
}
impl TreeSession {
    fn sync(&mut self, p: &LpProblem, cuts: &[Cut]) {
        // Retire stale rows in place, keeping the longest surviving
        // ordered prefix. The suffix is appended with basic logicals.
        let mut removed = vec![];
        let mut prefix = 0;
        for (k, c) in self.cuts.iter().enumerate() {
            if cuts.get(prefix).is_some_and(|v| same_cut(c, v)) {
                prefix += 1
            } else {
                removed.push(p.num_rows + k)
            }
        }
        if !removed.is_empty() {
            self.cuts = cuts[..prefix].to_vec();
            self.decimal = false;
        }
        for j in self.touched.drain(..) {
            self.lp.set_col_bounds(j, p.col_lower[j], p.col_upper[j]);
        }
        let added = &cuts[self.cuts.len()..];
        if added.is_empty() && removed.is_empty() {
            return;
        }
        let (mut i, mut j, mut v) = (vec![], vec![], vec![]);
        let (mut lo, mut hi) = (vec![], vec![]);
        for (r, c) in added.iter().enumerate() {
            i.extend(std::iter::repeat_n(r, c.indices.len()));
            j.extend_from_slice(&c.indices);
            v.extend_from_slice(&c.coefficients);
            lo.push(if c.sense == CutSense::Le {
                f64::NEG_INFINITY
            } else {
                c.rhs
            });
            hi.push(if c.sense == CutSense::Ge {
                f64::INFINITY
            } else {
                c.rhs
            });
        }
        self.checkpoints.edit(|| {
            self.lp.edit_rows(
                &removed,
                &xepa_core::CscMatrix::from_coo(&i, &j, &v, added.len(), p.num_cols),
                &lo,
                &hi,
            )
        });
        self.cuts.extend_from_slice(added);
    }
}
/// Isolate heuristic bound edits from the live tree. This wrapper exists
/// only for a single node and borrows its immutable original model. Thus
/// repeated dives need neither matrix comparisons nor cold cut reassembly.
pub(super) struct PrimalLp<'a> {
    model: &'a LpProblem,
    parent: &'a NodeLp,
    trial: RefCell<Option<Trial>>,
}
struct Trial {
    lp: LpSession,
    touched: Vec<usize>,
}
impl NodeLp {
    pub(super) fn primal<'a>(&'a self, model: &'a LpProblem) -> PrimalLp<'a> {
        PrimalLp {
            parent: self,
            model,
            trial: RefCell::default(),
        }
    }
}
impl PrimalLp<'_> {
    fn fresh(&self) -> Option<LpSession> {
        let tree = self.parent.tree.borrow();
        let node = tree.as_ref()?;
        let p = self.model;
        if node.lp.shape() != (p.num_rows + node.cuts.len(), p.num_cols) {
            return None;
        }
        let mut lp = node.lp.snapshot();
        for &j in &node.touched {
            lp.set_col_bounds(j, p.col_lower[j], p.col_upper[j]);
        }
        Some(lp)
    }
}
impl LpSolver for PrimalLp<'_> {
    fn projection_start(&self, p: &LpProblem) -> Option<LpSession> {
        if !std::ptr::eq(p, self.model) {
            return None;
        }
        self.fresh()
    }
    fn solve_lp(&self, p: &LpProblem, b: &[(usize, f64, f64)], cuts: &[Cut]) -> LpRelaxResult {
        self.solve_lp_until(p, b, cuts, None)
    }
    fn solve_lp_until(
        &self,
        p: &LpProblem,
        b: &[(usize, f64, f64)],
        cuts: &[Cut],
        end: Option<Instant>,
    ) -> LpRelaxResult {
        if !std::ptr::eq(p, self.model) || !cuts.is_empty() {
            return self.parent.solve_lp_until(p, b, cuts, end);
        }
        let end = end.into_iter().chain(self.parent.deadline).min();
        if xepa_core::execution::cancelled() || end.is_some_and(|t| Instant::now() >= t) {
            return failed(LpStatus::TimeLimit);
        }
        let mut cache = self.trial.borrow_mut();
        let trial = cache.get_or_insert_with(|| Trial {
            lp: self.fresh().unwrap_or_else(|| LpSession::new(p.clone())),
            touched: Vec::new(),
        });
        for j in trial.touched.drain(..) {
            trial.lp.set_col_bounds(j, p.col_lower[j], p.col_upper[j]);
        }
        trial.touched.extend(b.iter().map(|v| v.0));
        NodeLp::relax_heuristic(&mut trial.lp, b, end)
    }
}

impl LpSolver for NodeLp {
    fn native_mut(&mut self) -> Option<&mut NodeLp> {
        Some(self)
    }
    fn take_interrupted_root(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        self.stopped.take()
    }

    fn activation_seed(&self, x: &[f64], budget: Duration) -> Option<Vec<f64>> {
        use xepa_core::lp::Integrality;
        let tree = self.tree.borrow();
        let lp = &tree.as_ref()?.lp;
        let p = lp.model();
        let n = p.num_integers();
        if super::DIAGNOSTIC && super::lot_dive::candidate(p) {
            let end = Instant::now().checked_add(budget)?;
            return super::lot_dive::dive(lp, x, self.deadline.map_or(end, |t| t.min(end)));
        }
        if n < 32 || n >= p.num_cols || p.num_rows > 20000 || budget.is_zero() {
            return None;
        }
        let binaries: Vec<_> = (0..p.num_cols)
            .filter(|&j| p.integrality[j] != Integrality::Continuous)
            .collect();
        // Fixed-charge models often use small positive fractions of switches
        // to permit essential flow. Keep those routes open and reoptimize
        // all continuous recourse before attempting nearest rounding.
        if binaries.iter().any(|&j| {
            p.col_lower[j] < 0.
                || p.col_upper[j] > 1.
                || p.cost[j] < 0.
                || !p.a_matrix.col_slice(j).1.iter().any(|&v| v < 0.)
        }) {
            return None;
        }
        let end = Instant::now().checked_add(budget)?;
        let end = self.deadline.map_or(end, |t| t.min(end));
        if Instant::now() >= end {
            return None;
        }
        let mut trial = lp.snapshot();
        for &j in &binaries {
            let b = if x[j] > 1e-8 { 1. } else { 0. };
            if b < p.col_lower[j] || b > p.col_upper[j] {
                return None;
            }
            trial.set_col_bounds(j, b, b);
        }
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        let r = trial.solve(SimplexConfig {
            time_limit: remaining.as_secs_f64(),
            use_perturbation: false,
            ..Default::default()
        });
        (r.status == SimplexStatus::Optimal && is_integer_feasible(p, &r.x)).then_some(r.x)
    }
    fn reduced_cost_hint(&self) -> Option<Vec<f64>> {
        if self.priced_at.get().is_some() {
            return Some(self.priced.borrow().clone());
        }
        self.tree.borrow().as_ref()?.lp.reduced_cost_hint()
    }
    fn node_reduced_costs(&self, bound: f64) -> Option<Vec<f64>> {
        if self.priced_at.take() == Some(bound) {
            return Some(self.priced.take());
        }
        None
    }
    fn tableau_cuts(&self, x: &[f64]) -> Vec<Cut> {
        let mut tree = self.tree.borrow_mut();
        let Some(state) = tree.as_mut() else {
            return vec![];
        };
        let p = state.lp.model();
        let mut fractional = branching::fractional_variables(x, p);
        fractional.sort_by(|&j, &k| {
            (x[k] - x[k].round())
                .abs()
                .total_cmp(&(x[j] - x[j].round()).abs())
        });
        let mut cuts = vec![];
        // Retain the original basis multipliers for a second pass only
        // when no integer-data cut separates the first relaxation.
        let mut rejected = vec![];
        let try_decimal = (state.decimal || state.cuts.is_empty())
            && p.a_matrix.values.iter().any(|v| v.fract() != 0.);
        let work = (p.num_rows + p.num_cols + p.a_matrix.nnz()).max(1);
        let trials = (8_000_000 / work).clamp(1, 48);
        for j in fractional.into_iter().take(trials) {
            if self.deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if let Some(y) = state.lp.basic_multiplier(j) {
                if !state.decimal
                    && let Some(c) = tableau::separate(p, x, &y)
                {
                    cuts.push(c);
                } else if rejected.len().saturating_mul(p.num_rows) < 2_000_000 {
                    rejected.push(y);
                }
            }
        }
        if cuts.is_empty() && try_decimal {
            for y in &rejected {
                if self.deadline.is_some_and(|d| Instant::now() >= d) {
                    break;
                }
                if let Some(c) = tableau::decimal(p, x, y) {
                    state.decimal = true;
                    cuts.push(c);
                }
            }
        }
        // Floating-point GMI/c-MIR fallback from exact tableau multipliers when
        // exact dyadic separation produced few/no cuts (e.g. non-dyadic or VUB models).
        if cuts.len() < 16 && !rejected.is_empty() {
            let temporary;
            let cmir = if let Some(cached) = state.base_cmir.as_deref() {
                cached
            } else if state.cuts.is_empty() && state.touched.is_empty() {
                &**state
                    .base_cmir
                    .insert(std::sync::Arc::new(crate::cmir::CmirSeparator::new(p)))
            } else {
                temporary = crate::cmir::CmirSeparator::new(p);
                &temporary
            };
            for y in &rejected {
                if self.deadline.is_some_and(|d| Instant::now() >= d) || cuts.len() >= 32 {
                    break;
                }
                if let Some(c) = cmir.separate_from_multiplier(p, x, y) {
                    cuts.push(c);
                }
            }
        }
        cuts
    }
    fn probe(&self, _p: &LpProblem, b: &[(usize, f64, f64)], cuts: &[Cut]) -> Option<f64> {
        let parent = self.tree.borrow();
        let parent = parent.as_ref()?;
        if parent.cuts.len() != cuts.len()
            || !parent.cuts.iter().zip(cuts).all(|(l, r)| same_cut(l, r))
        {
            return None;
        }
        Self::probe_from(&parent.lp, b, self.deadline, self.cutoff.get())?.bound
    }
    fn set_deadline(&mut self, d: Option<Instant>) {
        self.deadline = d;
    }
    fn set_cutoff(&self, cutoff: Option<f64>) {
        self.cutoff.set(cutoff);
    }
    fn solve_lp(&self, p: &LpProblem, b: &[(usize, f64, f64)], cuts: &[Cut]) -> LpRelaxResult {
        self.solve_lp_until(p, b, cuts, None)
    }

    fn solve_lp_until(
        &self,
        p: &LpProblem,
        b: &[(usize, f64, f64)],
        cuts: &[Cut],
        deadline: Option<Instant>,
    ) -> LpRelaxResult {
        let deadline = match (self.deadline, deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if xepa_core::execution::cancelled() || deadline.is_some_and(|t| Instant::now() >= t) {
            return failed(LpStatus::TimeLimit);
        }
        // Primal heuristics call solve_lp repeatedly with bound fixings and never use
        // its result for dual bounds or node pruning. Seed the heuristic cache from
        // the warm tree basis when available, and skip slow elastic infeasibility proofs.
        let mut cache = self.cached.borrow_mut();
        let mut temp;
        let session = if cuts.is_empty() {
            if cache.as_ref().is_some_and(|s| !s.matches_base_problem(p)) {
                *cache = None;
            }
            if cache.is_none()
                && let Some(tree) = self.tree.borrow().as_ref()
                && tree.cuts.is_empty()
                && tree.lp.matches_base_problem(p)
            {
                *cache = Some(tree.lp.snapshot());
            }
            cache.get_or_insert_with(|| LpSession::new(p.clone()))
        } else {
            temp = LpSession::new(augment_problem_with_cuts(p, cuts));
            &mut temp
        };
        for j in 0..p.num_cols {
            if p.col_lower[j] > p.col_upper[j] {
                return failed(LpStatus::Infeasible);
            }
            session.set_col_bounds(j, p.col_lower[j], p.col_upper[j]);
        }
        Self::relax_heuristic(session, b, deadline)
    }
    fn solve_node(&self, p: &LpProblem, b: &[(usize, f64, f64)], cuts: &[Cut]) -> LpRelaxResult {
        self.discard_prices();
        if xepa_core::execution::cancelled() || self.deadline.is_some_and(|t| Instant::now() >= t) {
            return failed(LpStatus::TimeLimit);
        }
        let mut tree = self.tree.borrow_mut();
        if tree.is_none() && p.col_lower.iter().zip(&p.col_upper).any(|(l, h)| l > h) {
            return failed(LpStatus::Infeasible);
        }
        self.ray.take();
        self.stopped.take();
        let root = tree.is_none() && cuts.is_empty();
        let warm = if root {
            self.root_memory.borrow_mut().as_mut().and_then(|mem| {
                let mut lp = mem.lp.take()?;
                if lp.reconcile(p) && lp.has_basis() {
                    Some(lp)
                } else {
                    mem.rebuilds += 1;
                    None
                }
            })
        } else {
            None
        };
        let reused = warm.is_some();
        let initial = root && b.is_empty() && !reused;
        let state = tree.get_or_insert_with(|| TreeSession {
            active: Vec::new(),
            checkpoints: Default::default(),
            base_cmir: None,
            decimal: false,
            sparse_objective: p.num_cols >= 1024
                && p.cost
                    .iter()
                    .filter(|&&v| v != 0.)
                    .nth(p.num_cols / 64)
                    .is_none(),
            lp: warm.unwrap_or_else(|| LpSession::new(p.clone())),
            cuts: vec![],
            touched: vec![],
        });
        state.sync(p, cuts);
        state.touched.extend(b.iter().map(|e| e.0));
        state.active.clear();
        let result = self.relax(state, b, initial, cuts.len());
        if root
            && result.status == LpStatus::Optimal
            && state.lp.has_basis()
            && let Some(mem) = self.root_memory.borrow_mut().as_mut()
        {
            mem.prices.clone_from(&self.last_row_duals.borrow());
            mem.lp = Some(state.lp.snapshot());
            mem.reuses += usize::from(reused);
        }
        if result.status != LpStatus::Optimal {
            state.active.clear();
            self.discard_prices();
        }
        result
    }
}
impl NodeLp {
    /// Verify against the exact worker session. Leave the ray available
    /// until conflict analysis has had a chance to minimize its support.
    pub(super) fn certify_cut_ray(&self, cuts: &[Cut]) -> bool {
        let ray = self.ray.borrow();
        let Some(y) = ray.as_deref() else {
            return false;
        };
        let tree = self.tree.borrow();
        let Some(s) = tree.as_ref() else { return false };
        !cuts.is_empty()
            && s.cuts.len() == cuts.len()
            && s.cuts.iter().zip(cuts).all(|(a, b)| same_cut(a, b))
            && sparse_contradiction(s.lp.model(), y)
    }

    /// Restore global column bounds before deriving globally reusable
    /// clauses. Never treat a local branch restriction as an input bound.
    pub(super) fn ray_model(&self, p: &LpProblem, cuts: &[Cut]) -> Option<LpProblem> {
        if cuts.is_empty()
            || self.ray.borrow().as_ref()?.len() != p.num_rows.checked_add(cuts.len())?
        {
            return None;
        }
        let tree = self.tree.borrow();
        let state = tree.as_ref()?;
        if state.cuts.len() != cuts.len()
            || !state.cuts.iter().zip(cuts).all(|(a, b)| same_cut(a, b))
        {
            return None;
        }
        Some(augment_problem_with_cuts(p, cuts))
    }

    pub(super) fn start_cut_work(&self, first: usize) {
        self.cut_work.replace(CutWork {
            first,
            ..Default::default()
        });
    }
    pub(super) fn finish_cut_work(&self) -> CutWork {
        self.cut_work.take()
    }
    fn measure(&self, r: &xepa_simplex::SimplexResult) {
        self.epoch_pivots
            .set(self.epoch_pivots.get().saturating_add(r.iterations));
        let mut w = self.cut_work.borrow_mut();
        if w.first == 0 {
            return;
        }
        w.pivots += r.iterations;
        w.refactors += r.timing.refactorize_count;
        w.factor += r.timing.factorization;
        w.prices.clear();
        if let Some(tail) = r.y.get(w.first..) {
            w.prices.extend_from_slice(tail);
        }
    }
    pub(super) fn with_ray(&self, f: impl FnOnce(&[f64])) {
        if let Some(y) = self.ray.borrow().as_ref() {
            f(y);
        }
    }
    pub(super) fn discard_prices(&self) {
        self.priced_at.set(None);
        self.priced.borrow_mut().clear();
        self.last_row_duals.borrow_mut().clear();
    }
    pub(super) fn limit_deadline(&mut self, end: Instant) -> Option<Instant> {
        self.deadline
            .replace(self.deadline.map_or(end, |old| old.min(end)))
    }

    /// Delete assumptions one at a time. Reprice on the global matrix,
    /// dropping all local continuous bounds, cuts and the objective cutoff.
    pub(super) fn explain(
        &mut self,
        p: &LpProblem,
        b: &[(usize, f64, f64)],
    ) -> Option<super::domain::Clause> {
        let y = self.ray.take()?;
        if y.len() != p.num_rows || b.is_empty() {
            return None;
        }
        let tol = (1e-7 * y.iter().fold(0f64, |s, v| (s + v.abs()).next_up()).max(1.)).next_up();
        let (mut lo, mut hi) = (p.col_lower.clone(), p.col_upper.clone());
        let mut slots = vec![];
        for &(j, l, u) in b {
            if p.integrality[j] == xepa_core::lp::Integrality::Continuous {
                continue;
            }
            if l > lo[j] {
                lo[j] = l;
                slots.push(2 * j)
            }
            if u < hi[j] {
                hi[j] = u;
                slots.push(2 * j + 1)
            }
        }
        slots.sort_unstable();
        slots.dedup();
        let valid = |l: &[f64], h: &[f64]| support(p, &y, l, h, true).is_some_and(|v| v > tol);
        if slots.len() > 96 || !valid(&lo, &hi) {
            return None;
        }
        let mut out = vec![];
        let budget = (1_000_000 / p.a_matrix.values.len().max(1)).clamp(1, 48);
        for (k, s) in slots.into_iter().enumerate() {
            let j = s / 2;
            let lower = s % 2 == 0;
            let v = if lower {
                std::mem::replace(&mut lo[j], p.col_lower[j])
            } else {
                -std::mem::replace(&mut hi[j], p.col_upper[j])
            };
            if k < budget && valid(&lo, &hi) {
                continue;
            }
            if lower {
                lo[j] = v
            } else {
                hi[j] = -v
            }
            out.push((s, v));
        }
        Some(out)
    }

    /// Witzig–Gleixner dual-proof (bound-exceeding) conflict analysis:
    /// When a node is pruned because its LP dual bound meets or exceeds the
    /// verified incumbent cutoff `U`, uses exact outward-rounded `enclosed_bound`
    /// on the original rows to find a minimal subset of local integer branching
    /// bounds sufficient to prove `dual_bound >= cutoff`. Because the incumbent
    /// objective only ever decreases monotonically, forbidding that combination
    /// is globally valid for the remainder of the B&B search.
    pub(super) fn explain_bound(
        &self,
        p: &LpProblem,
        b: &[(usize, f64, f64)],
        cutoff: f64,
    ) -> Option<super::domain::Clause> {
        if !cutoff.is_finite() || b.is_empty() || p.sense != ObjSense::Minimize {
            return None;
        }
        let duals_ref = self.last_row_duals.borrow();
        if duals_ref.len() < p.num_rows {
            return None;
        }
        let mut y = duals_ref[..p.num_rows].to_vec();
        drop(duals_ref);
        for (i, v) in y.iter_mut().enumerate() {
            if !v.is_finite() {
                return None;
            }
            if (*v > 0. && !p.row_lower[i].is_finite()) || (*v < 0. && !p.row_upper[i].is_finite())
            {
                *v = 0.;
            }
        }
        let (mut lo, mut hi) = (p.col_lower.clone(), p.col_upper.clone());
        let mut slots = Vec::new();
        for &(j, l, u) in b {
            if p.integrality[j] == xepa_core::lp::Integrality::Continuous {
                continue;
            }
            if l > lo[j] {
                lo[j] = l;
                slots.push(2 * j);
            }
            if u < hi[j] {
                hi[j] = u;
                slots.push(2 * j + 1);
            }
        }
        slots.sort_unstable();
        slots.dedup();
        if slots.is_empty() || slots.len() > 64 {
            return None;
        }
        let proves =
            |l: &[f64], h: &[f64]| enclosed_bound(p, &y, l, h).is_some_and(|v| v >= cutoff);
        if !proves(&lo, &hi) {
            return None;
        }
        let mut out = Vec::new();
        let budget = (500_000 / p.a_matrix.values.len().max(1)).clamp(1, 32);
        for (k, s) in slots.into_iter().enumerate() {
            let j = s / 2;
            let lower = s % 2 == 0;
            let v = if lower {
                std::mem::replace(&mut lo[j], p.col_lower[j])
            } else {
                -std::mem::replace(&mut hi[j], p.col_upper[j])
            };
            if k < budget && proves(&lo, &hi) {
                continue;
            }
            if lower {
                lo[j] = v;
            } else {
                hi[j] = -v;
            }
            out.push((s, v));
        }
        (!out.is_empty()).then_some(out)
    }
    pub(super) fn restore_parent(&mut self, parent: usize) {
        if self.current_node.take() == Some(parent) {
            return;
        }
        if let Some(tree) = self.tree.get_mut() {
            tree.checkpoints.restore(parent, &mut tree.lp);
        }
    }
    pub(super) fn remember(&mut self, id: usize) {
        self.current_node = Some(id);
        if let Some(tree) = self.tree.get_mut() {
            tree.checkpoints.save(id, &tree.lp);
        }
    }
    // Snapshot the verified parent independently for each direction.
    // Bound changes, pivot histories and witness checks stay local.
    fn probe_from(
        lp: &LpSession,
        b: &[(usize, f64, f64)],
        deadline: Option<Instant>,
        cutoff: Option<f64>,
    ) -> Option<Probe> {
        let p = lp.view();
        // Only changed columns need scratch space. Intersect repeated
        // trail entries before pricing and stream them in column order.
        let mut edits = b.to_vec();
        edits.sort_unstable_by_key(|e| e.0);
        let mut used = 0;
        for k in 0..edits.len() {
            let (j, l, u) = edits[k];
            if j >= p.num_cols() || l.is_nan() || u.is_nan() {
                return None;
            }
            if used == 0 || edits[used - 1].0 != j {
                edits[used] = (j, p.col_lower()[j], p.col_upper()[j]);
                used += 1;
            }
            let (_, lo, hi) = &mut edits[used - 1];
            *lo = lo.max(l);
            *hi = hi.min(u);
            if *lo > *hi {
                return Some(Probe::pruned());
            }
        }
        let edits = &edits[..used];
        let seconds = deadline.map_or(0.03, |d| {
            let remaining = d.saturating_duration_since(Instant::now()).as_secs_f64();
            if super::lookahead::work_budget() {
                remaining
            } else {
                remaining.min(0.03)
            }
        });
        if seconds == 0. {
            return None;
        }

        let r = lp.probe(
            edits,
            SimplexConfig {
                max_iterations: 48,
                time_limit: seconds,
                use_perturbation: false,
                dual_objective_limit: cutoff,
                ..Default::default()
            },
        )?;
        let support = |feasibility| {
            let mut changes = edits.iter().peekable();
            support_on(p, &r.y, feasibility, |j| {
                changes
                    .next_if(|e| e.0 == j)
                    .map_or((p.col_lower()[j], p.col_upper()[j]), |&(_, lo, hi)| {
                        (lo, hi)
                    })
            })
        };
        let bound = match r.status {
            SimplexStatus::Optimal
            | SimplexStatus::DualObjectiveLimit
            | SimplexStatus::IterationLimit => support(false),
            SimplexStatus::Infeasible => {
                let norm = r.y.iter().fold(0f64, |s, v| (s + v.abs()).next_up());
                support(true)
                    .filter(|&v| v > (norm.max(1.) * 1e-7).next_up())
                    .map(|_| f64::INFINITY)
            }
            _ => None,
        };
        let candidate = (r.status == SimplexStatus::Optimal
            && super::heuristics::feasible_view(p, &r.x, 1e-6))
        .then_some(r.x);
        Some(Probe { bound, candidate })
    }

    /// Local multipliers are suggestions only. Rebuild the aggregate
    /// from the global model before adding it to a shared cut pool.
    pub(super) fn global_gmi(
        &self,
        p: &LpProblem,
        csr: &xepa_core::CsrMatrix,
        x: &[f64],
        end: Instant,
    ) -> Vec<Cut> {
        let tree = self.tree.borrow();
        let Some(state) = tree.as_ref() else {
            return vec![];
        };
        let mut candidates = branching::fractional_variables(x, p);
        let order = |&a: &usize, &b: &usize| {
            (x[b] - x[b].round())
                .abs()
                .total_cmp(&(x[a] - x[a].round()).abs())
                .then(a.cmp(&b))
        };
        if candidates.len() > 8 {
            candidates.select_nth_unstable_by(8, order);
            candidates.truncate(8);
        }
        candidates.sort_unstable_by(order);
        let mut cuts = vec![];
        for j in candidates {
            if Instant::now() >= end || xepa_core::execution::cancelled() {
                break;
            }
            if let Some(y) = state.lp.basic_multiplier(j)
                && let Some(c) = tableau::sparse(p, csr, x, &y)
            {
                cuts.push(c);
            }
        }
        cuts
    }

    /// A batch uses a single immutable parent. The caller supplies a
    /// separate propagated domain for every direction, in commit order.
    pub(super) fn probes(
        &self,
        trials: &[Option<Vec<(usize, f64, f64)>>],
        cuts: &[Cut],
        end: Instant,
        parallel: bool,
    ) -> Vec<Probe> {
        use rayon::prelude::*;
        let tree = self.tree.borrow();
        let parent = tree.as_ref().filter(|t| {
            t.cuts.len() == cuts.len() && t.cuts.iter().zip(cuts).all(|(l, r)| same_cut(l, r))
        });
        let deadline = Some(self.deadline.map_or(end, |d| d.min(end)));
        let cutoff = self.cutoff.get();
        let token = xepa_core::execution::token();
        let run = |trial: &Option<Vec<(usize, f64, f64)>>| {
            let Some(b) = trial else {
                return Probe::pruned();
            };
            parent
                .and_then(|t| Self::probe_from(&t.lp, b, deadline, cutoff))
                .unwrap_or_default()
        };
        if parallel {
            trials
                .par_iter()
                .map(|trial| xepa_core::execution::with_stop(token.clone(), || run(trial)))
                .collect()
        } else {
            trials.iter().map(run).collect()
        }
    }

    pub(super) fn fork(&self) -> Self {
        let tree = self.tree.borrow().as_ref().map(|state| TreeSession {
            active: Vec::new(),
            checkpoints: Default::default(),
            base_cmir: state.base_cmir.clone(),
            decimal: state.decimal,
            sparse_objective: state.sparse_objective,
            lp: state.lp.snapshot(),
            cuts: state.cuts.clone(),
            touched: state.touched.clone(),
        });
        Self {
            tree: RefCell::new(tree),
            strict_proof: self.strict_proof,
            deadline: self.deadline,
            ..Default::default()
        }
    }
    /// Fast warm-started LP solve for primal heuristics: no elastic infeasibility
    /// witness or cold retries, and a tight per-call time cap so diving/FP never stalls.
    fn relax_heuristic(
        session: &mut LpSession,
        b: &[(usize, f64, f64)],
        deadline: Option<Instant>,
    ) -> LpRelaxResult {
        for &(j, lo, hi) in b {
            if !session.restrict_col(j, lo, hi) {
                return failed(LpStatus::Infeasible);
            }
        }
        let remaining = deadline.map_or(0.08, |t| {
            t.saturating_duration_since(Instant::now())
                .as_secs_f64()
                .min(0.08)
        });
        if remaining <= 0. {
            return failed(LpStatus::TimeLimit);
        }
        let r = session.solve(SimplexConfig {
            use_crash: false,
            use_perturbation: false,
            max_iterations: 2000,
            time_limit: remaining,
            ..Default::default()
        });
        match r.status {
            SimplexStatus::Optimal => LpRelaxResult {
                solution: r.x,
                objective: r.objective,
                status: LpStatus::Optimal,
            },
            SimplexStatus::Infeasible => failed(LpStatus::Infeasible),
            SimplexStatus::Unbounded => failed(LpStatus::Unbounded),
            SimplexStatus::TimeLimit | SimplexStatus::IterationLimit => failed(LpStatus::TimeLimit),
            _ => failed(LpStatus::Error),
        }
    }

    /// Retire rows only with activity from the exact current cut order.
    /// An interrupted trial, a lifted point or an LP from a different
    /// worker may have no matching basis.
    pub(super) fn age_cuts(&self, pool: &mut CutPool, x: &[f64], reserve: bool) -> usize {
        let tree = self.tree.borrow();
        let active = tree
            .as_ref()
            .filter(|t| {
                t.active.len() == pool.len()
                    && t.cuts.len() == pool.len()
                    && t.cuts.iter().zip(pool.cuts()).all(|(a, b)| same_cut(a, b))
            })
            .map(|t| t.active.as_slice());
        if reserve {
            pool.reserve_tree(x, active)
        } else {
            let before = pool.len();
            pool.retire_inactive(x, active);
            before - pool.len()
        }
    }

    fn relax(
        &self,
        state: &mut TreeSession,
        b: &[(usize, f64, f64)],
        initial: bool,
        cut_count: usize,
    ) -> LpRelaxResult {
        let session = &mut state.lp;
        let active = &mut state.active;
        for &(j, lo, hi) in b {
            if !session.restrict_col(j, lo, hi) {
                return failed(LpStatus::Infeasible);
            }
        }
        let remaining = self.deadline.map_or(f64::INFINITY, |t| {
            t.saturating_duration_since(Instant::now()).as_secs_f64()
        });
        if remaining == 0. {
            return failed(LpStatus::TimeLimit);
        }
        let cutoff = if !b.is_empty() {
            self.cutoff.get()
        } else {
            None
        };
        if let Some(limit) = cutoff
            && let Some(bound) = box_lower_bound(session.view())
            && bound >= limit
        {
            return cutoff_result(bound);
        }
        // On sparse roots perturbing every cost can destroy an inexpensive
        // feasibility phase. Keep perturbation for more connected systems.
        let (m, n) = session.shape();
        let nnz = session.nnz();
        // Extremely wide, sparse covering LPs have many tied pivots.
        let wide = n >= 16384 && n >= 32 * m && nnz <= 16 * n;
        let tolerance = if self.strict_proof { 1e-9 } else { 1e-7 };
        let recovery = if !b.is_empty()
            && *self
                .barrier_recovery
                .get_or_init(|| std::env::var("XEPA_MIP_NODE_BARRIER").as_deref() == Ok("1"))
        {
            super::root_barrier::recovery_budget(session, self.deadline)
        } else {
            None
        };
        // A sparse objective leaves long runs of zero reduced costs.
        // Cold children after a rejected cut batch need the same directed
        // perturbation as the root. Keep short inherited repairs cheap.
        let flat = state.sparse_objective && m > 4096 && nnz > 4 * m.max(n);
        let perturb = flat || (b.is_empty() && ((m > 4096 && nnz > 8 * m.max(n)) || wide));
        let cfg = SimplexConfig {
            use_crash: false,
            // Dense branch repairs make the extra forward solve for
            // exact steepest-edge weights expensive. Keep root pricing.
            pricing: if !b.is_empty() && m >= 1024 && nnz >= 12 * m.max(n) {
                xepa_simplex::pricing::PricingStrategy::Devex
            } else {
                SimplexConfig::default().pricing
            },
            // A cycling repair must not hold an entire parallel epoch
            // until the search deadline. Retry independently from scratch.
            max_iterations: if flat && session.has_basis() {
                (m / 16).clamp(256, 1536)
            } else if b.is_empty() {
                SimplexConfig::default().max_iterations
            } else if recovery.is_some() && m >= 1024 {
                // Give the inherited basis a chance to repair easy bounds.
                // Switch algorithms before paying for a full cold refactor.
                (m / 8).clamp(256, 2048)
            } else {
                (3 * m).max(768)
            },
            use_perturbation: perturb,
            primal_tol: tolerance,
            dual_tol: tolerance,
            time_limit: remaining,
            dual_objective_limit: cutoff,
            ..Default::default()
        };
        // Only the initial root can benefit from row generation. Retain any full basis on
        // subsequent cut rounds and for every child relaxation.
        // Moderately tall, sparse assignment matrices generally factor
        // cheaply as-is. Defer rows for dense or very large systems and
        // for wide relaxations with substantial work per row.
        let generate = initial
            && m >= 4096
            && (m >= 100_000
                || (n <= 3 * m
                    && (nnz > 32 * m || (n >= m && nnz > 12 * m) || (n >= 2 * m && nnz > 8 * m))));
        let mut cfg = cfg;
        // A compressed fractional optimum can be a poor branching seed.
        // Prefer it for large, balanced or dense relaxations and keep sparse,
        // tall mixed models on the basis-producing path.
        // A branch may distinguish a few variables while most of the
        // symmetry survives. Repartition the *current* constrained model.
        let lift = self.lifted.take();
        if (initial || (lift.is_some() && !session.has_basis()))
            && n <= 120_000
            && m <= 160_000
            && nnz <= 3_000_000
            && m >= 1024
            && n >= 1024
            && ((m <= 6 * n
                && n >= 3072
                && (session.model().num_integers() == n || (m <= n && n <= 2 * m)))
                || nnz >= 32 * m.max(n))
        {
            let started = Instant::now();
            if let Some((solution, y, value, _)) = xepa_simplex::quotient::solve(
                session.model(),
                started + Duration::from_secs_f64((remaining * 0.3).min(4.)),
            ) && let Some(bound) = dual_bound(session.model(), &y).or_else(|| {
                // Reprice dyadic multipliers from scratch. They can
                // remove cancellation at one-sided columns.
                let z: Vec<_> = y
                    .iter()
                    .map(|v| (v * 1048576.).round() / 1048576.)
                    .collect();
                dual_bound(session.model(), &z)
            }) && (bound - value).abs() <= 1e-6 * value.abs().max(1.)
            {
                self.lifted.replace(Some((solution.clone(), y)));
                return LpRelaxResult {
                    status: LpStatus::Optimal,
                    solution,
                    objective: value.min(bound),
                };
            }
            cfg.time_limit = (remaining - started.elapsed().as_secs_f64()).max(0.);
        }
        if initial && std::env::var("XEPA_MIP_ROOT_BARRIER").as_deref() == Ok("point") {
            let started = Instant::now();
            if let Some((solution, y, objective)) =
                super::root_barrier::point(session.model(), cfg.time_limit)
            {
                self.lifted.replace(Some((solution.clone(), y)));
                return LpRelaxResult {
                    status: LpStatus::Optimal,
                    solution,
                    objective,
                };
            }
            cfg.time_limit = (cfg.time_limit - started.elapsed().as_secs_f64()).max(0.);
        }
        // Near-network matrices with one or two entries per column
        // have cheap structural starting bases. Avoid denser crash fills.
        if initial
            && m >= 8192
            && n >= m
            && nnz <= 2 * n
            && n <= 4 * m
            && session
                .model()
                .a_matrix
                .col_ptrs
                .windows(2)
                .all(|w| w[1] - w[0] <= 2)
        {
            cfg.use_crash = true;
        }
        // When the partition breaks, build a triangular basis once.
        // New cuts start with zero prices. Normal simplex verification
        // is still required before the solver can use this basis.
        if !session.has_basis()
            && let Some((x, mut y)) = lift
            && y.len() <= m
        {
            let start = Instant::now();
            y.resize(m, 0.);
            session.seed_point(&x, &y);
            cfg.time_limit = (cfg.time_limit - start.elapsed().as_secs_f64()).max(0.);
        }
        let mut r = if initial
            && b.is_empty()
            && let Some(crossed) = super::root_barrier::attempt(session, &mut cfg, generate)
        {
            crossed
        } else if initial
            && b.is_empty()
            && LpSession::prefer_sifting(session.model())
            && !session.has_basis()
        {
            let mut gpu_pricer =
                if session.model().num_cols >= 32_768 && xepa_gpu::metal::available() {
                    xepa_gpu::metal::MetalColumnPricer::new(session.model())
                } else {
                    None
                };
            if let Some(pricer) = gpu_pricer.as_mut() {
                session.solve_with_sifting_pricer(cfg, |lp, y, active, tol, entering| {
                    pricer.price_inactive(lp, y, active, tol, entering)
                })
            } else {
                session.solve_with_sifting(cfg)
            }
        } else if generate {
            session.solve_with_row_generation(cfg)
        } else if !b.is_empty() && session.has_basis() {
            static REUSE_PRICES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let reuse =
                REUSE_PRICES.get_or_init(|| std::env::var("XEPA_NODE_DELTA").as_deref() == Ok("1"));
            session.solve_node_with_prices(cfg, *reuse)
        } else {
            session.solve(cfg)
        };
        self.measure(&r);
        let mut verified_ok = |res: &xepa_simplex::SimplexResult,
                               model: LpView<'_>,
                               gap_tol: f64|
         -> Option<LpRelaxResult> {
            active.clear();
            if cut_count > 0
                && res.status == SimplexStatus::Optimal
                && res.y.len() == model.num_rows()
                && res.basis.var_status.len() == model.num_cols() + model.num_rows()
            {
                let first = model.num_rows() - cut_count;
                active.extend((first..model.num_rows()).map(|i| {
                    let price = res.y[i];
                    !price.is_finite()
                        || price.abs() > 1e-9
                        || res.basis.var_status[model.num_cols() + i]
                            != xepa_simplex::VarStatus::Basic
                }));
            }
            match res.status {
                SimplexStatus::NumericalError if !xepa_core::execution::cancelled() => {
                    let objective = checked_point(model.model(), &res.x, &res.y)?;
                    self.priced_at.set(None);
                    Some(LpRelaxResult {
                        status: LpStatus::Optimal,
                        objective,
                        solution: res.x.clone(),
                    })
                }
                SimplexStatus::Optimal => {
                    // Store verified row dual multipliers separately from column reduced costs
                    // so Witzig–Gleixner dual-proof conflict analysis (`explain_bound`) has true `y`.
                    self.last_row_duals.borrow_mut().clone_from(&res.y);
                    // Symmetry or propagation may already have fixed root
                    // columns. The first prices are still valid hints because
                    // restart recomputes the bound using the global box.
                    if model.num_cols() >= super::restart::MIN_COLUMNS
                        && (b.is_empty() || self.root_prices.borrow().is_empty())
                    {
                        self.root_prices.borrow_mut().capture(&res.y);
                    }
                    let mut prices = self.priced.borrow_mut();
                    prices.clear();
                    let capture = b.is_empty() || cutoff.is_some();
                    if capture {
                        prices.reserve(model.num_cols());
                    }
                    let mut bound = priced_bound(model, &res.y, capture.then_some(&mut *prices));
                    // A nearly zero reduced cost times a finite big-M
                    // endpoint can erase several digits of a valid proof.
                    // Restrict the support calculation to the objective
                    // sublevel set and independently enclose all dot products.
                    // Keep the stronger bound but never reuse conditional
                    // prices for reduced-cost fixings in descendants.
                    let scale = res.objective.abs().max(1.);
                    if bound.is_none_or(|v| res.objective - v > 1e-8 * scale)
                        && let Some(safer) =
                            capped_support(model.model(), &res.y, res.objective + scale)
                        && bound.is_none_or(|v| safer > v)
                    {
                        prices.clear();
                        bound = Some(safer);
                    }
                    let bound = bound?;
                    let scale = res.objective.abs().max(bound.abs()).max(1.);
                    if (res.objective - bound).abs() <= gap_tol * scale {
                        let objective = res.objective.min(bound);
                        if prices.len() == model.num_cols() {
                            self.priced_at.set(Some(objective));
                        }
                        return Some(LpRelaxResult {
                            solution: res.x.clone(),
                            objective,
                            status: LpStatus::Optimal,
                        });
                    }
                    // Perturbed or slightly drifted optimal LP: still accept if primal is
                    // independently verified feasible and dual_bound is within 1e-4 relative gap.
                    if gap_tol > 1e-6
                        && bound <= res.objective + 1e-5 * scale
                        && (res.objective - bound).abs() <= 1e-4 * scale
                        && xepa_simplex::session::check_solution(model.model(), &res.x, &res.y)
                            .is_some_and(|chk| chk.primal <= 1e-6)
                    {
                        let objective = res.objective.min(bound);
                        if prices.len() == model.num_cols() {
                            self.priced_at.set(Some(objective));
                        }
                        return Some(LpRelaxResult {
                            solution: res.x.clone(),
                            objective,
                            status: LpStatus::Optimal,
                        });
                    }
                    None
                }
                SimplexStatus::DualObjectiveLimit => {
                    let bound = priced_bound(model, &res.y, None)?;
                    if cutoff.is_some_and(|c| bound >= c) {
                        return Some(cutoff_result(bound));
                    }
                    None
                }
                _ => None,
            }
        };

        if let Some(ok) = verified_ok(&r, session.view(), 1e-6) {
            return ok;
        }
        // An infeasible basis can already carry a separating combination.
        // Check it against the node box with a zero objective before solving
        // a separate elastic relaxation. Never trust the status alone.
        if matches!(
            r.status,
            SimplexStatus::Infeasible | SimplexStatus::NumericalError
        ) && sparse_contradiction(session.model(), &r.y)
        {
            self.ray.replace(Some(r.y));
            return failed(LpStatus::Infeasible);
        }
        if !b.is_empty()
            && !matches!(
                r.status,
                SimplexStatus::TimeLimit | SimplexStatus::Infeasible
            )
            && let Some(allowance) = recovery
            && let Some(end) = self.deadline
            && let Some(crossed) =
                super::root_barrier::cross(session, end.min(Instant::now() + allowance))
        {
            self.measure(&crossed);
            if let Some(ok) = verified_ok(&crossed, session.view(), 1e-6) {
                return ok;
            }
        }
        // Retry on a fresh LpSession if warm solve drifted or hit numerical error:
        // (1) with perturbation enabled; (2) with crash basis + no perturbation.
        if matches!(
            r.status,
            SimplexStatus::Optimal
                | SimplexStatus::IterationLimit
                | SimplexStatus::NumericalError
                | SimplexStatus::DualObjectiveLimit
                | SimplexStatus::Infeasible
        ) {
            for (use_pert, use_crash) in [(true, false), (false, true)] {
                if r.status == SimplexStatus::Infeasible && use_pert {
                    // For infeasible, check cheap interval/elastic witness first before retrying
                    if elastic_witness(session.model(), self.deadline, &self.ray) {
                        return failed(LpStatus::Infeasible);
                    }
                }
                let rem2 = self.deadline.map_or(f64::INFINITY, |t| {
                    t.saturating_duration_since(Instant::now()).as_secs_f64()
                });
                if rem2 <= 0. {
                    return failed(LpStatus::TimeLimit);
                }
                let mut fresh = LpSession::new(session.model().clone());
                let r2 = fresh.solve(SimplexConfig {
                    use_crash,
                    use_perturbation: use_pert,
                    primal_tol: tolerance,
                    dual_tol: tolerance,
                    max_iterations: if b.is_empty() {
                        SimplexConfig::default().max_iterations
                    } else {
                        (12 * m).max(4096)
                    },
                    time_limit: rem2,
                    ..Default::default()
                });
                self.measure(&r2);
                if let Some(ok) = verified_ok(&r2, fresh.view(), 1e-5) {
                    // Keep the verified basis for child LPs and tableau separation.
                    *session = fresh;
                    return ok;
                }
                if matches!(
                    r2.status,
                    SimplexStatus::Infeasible | SimplexStatus::NumericalError
                ) && sparse_contradiction(fresh.model(), &r2.y)
                {
                    self.ray.replace(Some(r2.y));
                    return failed(LpStatus::Infeasible);
                }
                r = r2;
                if r.status == SimplexStatus::TimeLimit {
                    break;
                }
            }
        }
        match r.status {
            SimplexStatus::TimeLimit => {
                if b.is_empty() {
                    self.stopped.replace(Some((r.x, r.y)));
                }
                failed(LpStatus::TimeLimit)
            }
            SimplexStatus::Unbounded => failed(LpStatus::Unbounded),
            SimplexStatus::Infeasible | SimplexStatus::NumericalError
                if elastic_witness(session.model(), self.deadline, &self.ray) =>
            {
                failed(LpStatus::Infeasible)
            }
            _ if self.deadline.is_some_and(|t| Instant::now() >= t) => failed(LpStatus::TimeLimit),
            _ => failed(LpStatus::Error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_cut_prices_and_probe_bounds_match_the_packed_relaxation() {
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N cost\n G r\nCOLUMNS\n x cost 2 r 1\n y cost 5 r 1\nRHS\n b r 2\nBOUNDS\n UP b x 4\n UP b y 4\nENDATA\n"
        ).unwrap());
        p.offset = 3.;
        p.integrality.fill(xepa_core::Integrality::Integer);
        let mut lp = LpSession::new(p);
        assert_eq!(lp.solve(Default::default()).objective, 7.);
        let cut = xepa_core::CscMatrix::from_coo(&[0, 0], &[0, 1], &[1., 2.], 1, 2);
        lp.append_rows(&cut, &[4.], &[f64::INFINITY]);
        let parent = lp.solve_node(Default::default());
        assert_eq!(parent.objective, 11.);
        let edits = [(1, 0., 3.), (0, 0., 2.), (1, 1., 4.), (0, 1., 4.)];
        let trial = NodeLp::probe_from(&lp, &edits, None, None).unwrap();
        assert!((12. - 1e-9..=12.).contains(&trial.bound.unwrap()));
        assert_eq!(trial.candidate.unwrap(), [2., 1.]);
        let conflict = [(0, 3., 4.), (1, 0., 4.), (0, 0., 2.)];
        let pruned = NodeLp::probe_from(&lp, &conflict, None, None).unwrap();
        assert_eq!(pruned.bound, Some(f64::INFINITY));
        assert!(pruned.candidate.is_none());
        assert_eq!(lp.solve_node(Default::default()).objective, 11.);

        let live = lp.view();
        let packed = live.model();
        for y in [parent.y.as_slice(), &[0.5, 1.25], &[-1., -1.]] {
            let (mut a, mut b) = (vec![], vec![]);
            let x = priced_bound(live, y, Some(&mut a));
            let z = priced_bound(packed.into(), y, Some(&mut b));
            assert_eq!((x, a), (z, b));
            for ray in [true, false] {
                let value =
                    support_on(live, y, ray, |j| (live.col_lower()[j], live.col_upper()[j]));
                assert_eq!(
                    value,
                    support(packed, y, &packed.col_lower, &packed.col_upper, ray)
                );
            }
        }
        assert!(!super::super::heuristics::feasible_view(
            live,
            &[2., 0.],
            1e-6
        ));
    }

    #[test]
    fn basis_free_bound_needs_an_independent_primal_and_support() {
        let mut p = LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME t\nROWS\n N obj\n G demand\nCOLUMNS\n x obj 3 demand 1\n y obj 5 demand 1\nRHS\n rhs demand 2\nENDATA\n",
            ).unwrap(),
        );
        p.offset = 11.;
        let good = checked_point(&p, &[2., 0.], &[3.]).unwrap();
        assert!((17. - 1e-10..=17.).contains(&good));
        // Matching the optimal objective with an infeasible dispatch
        // must fail, as must a feasible point with a weak lower bound.
        assert!(checked_point(&p, &[0., 1.2], &[3.]).is_none());
        assert!(checked_point(&p, &[0., 2.], &[3.]).is_none());
        assert!(checked_point(&p, &[2., 0.], &[1.]).is_none());
        assert!(checked_point(&p, &[2., 0.], &[f64::NAN]).is_none());
        assert!(checked_point(&p, &[2.], &[3.]).is_none());
        assert!(checked_point(&p, &[2., 0.], &[]).is_none());
        // A truly free direction with improving cost cannot be
        // dismissed by imposing an artificial finite endpoint.
        p.cost[1] = -1.;
        assert!(checked_point(&p, &[2., 0.], &[3.]).is_none());
    }

    #[test]
    fn propagated_box_cutoff_does_not_claim_a_primal_or_learn_a_conflict() {
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N cost\n G r\nCOLUMNS\n x cost 2 r 1\n y cost -3 r 1\n z r 1\nRHS\n b r 2\nENDATA\n"
        ).unwrap());
        p.offset = 1.;
        assert_eq!(box_lower_bound((&p).into()), None);
        let lp = NodeLp::default();
        lp.set_cutoff(Some(4.));
        let b = [(0, 5., 10.), (1, 0., 2.)];
        let r = lp.solve_node(&p, &b, &[]);
        assert_eq!(r.status, LpStatus::Cutoff);
        assert!(r.solution.is_empty() && (4.99..=5.).contains(&r.objective));
        assert!(lp.ray.borrow().is_none());
        lp.set_cutoff(Some(6.));
        let r = lp.solve_node(&p, &b, &[]);
        assert_eq!(r.status, LpStatus::Optimal);
        assert!((r.objective - 5.).abs() < 1e-9);
    }

    #[test]
    fn separating_prices_require_a_contradiction_on_the_node_box() {
        // The two rows force x >= 2 and x <= 1. A slightly perturbed
        // multiplier has infinite support before propagating the upper bound.
        let mut p = LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME t\nROWS\n N obj\n G a\n L b\nCOLUMNS\n x a 1 b 1\nRHS\n rhs a 2 b 1\nENDATA\n",
            ).unwrap(),
        );
        let y = [1., -0.9999];
        assert!(support(&p, &y, &p.col_lower, &p.col_upper, true).is_none());
        // Propagation retains a consistent interval. Put the upper row first
        // so it supplies the finite endpoint even when the lower row conflicts.
        p.row_lower = vec![f64::NEG_INFINITY, 2.];
        p.row_upper = vec![1., f64::INFINITY];
        let prices = [y[1], y[0]];
        assert!(sparse_contradiction(&p, &prices));
        p.row_upper[0] = 2.;
        assert!(!sparse_contradiction(&p, &prices));
        assert!(!sparse_contradiction(&p, &[f64::NAN, 1.]));
    }

    #[test]
    fn nearby_price_restores_finite_support_but_never_hides_an_unbounded_ray() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n G demand\nCOLUMNS\n x obj 1 demand 1\nRHS\n rhs demand 3\nENDATA\n").unwrap());
        let price = 1f64.next_up();
        let lower = dual_bound(&p, &[price]).unwrap();
        assert!((3. - 1e-8..=3.).contains(&lower));
        p.cost[0] = -1.;
        assert!(dual_bound(&p, &[price]).is_none());
    }

    #[test]
    fn sparse_certificate_excludes_costs_and_respects_residuals() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n G a\n L b\n G c\nCOLUMNS\n x obj 100 a 1\n x b 1 c 1\nRHS\n rhs a 1.00001 b 1\nBOUNDS\n UP b x 2\nENDATA\n").unwrap());
        p.offset = 100.;
        assert!(sparse_contradiction(&p, &[1., -1., -1e-16]));
        assert!(!sparse_contradiction(&p, &[-1., 1., 0.]));
        assert!(!sparse_contradiction(&p, &[f64::NAN, -1., 0.]));
        assert!(!sparse_contradiction(&p, &[1., -1.]));
        p.row_lower[0] = 1.00000015;
        assert!(!sparse_contradiction(&p, &[1., -1., 0.]));
        p.row_lower[0] = 1.;
        assert!(!sparse_contradiction(&p, &[1., -1., 0.]));
    }

    #[test]
    fn elastic_witness_needs_positive_lower_bound() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n G a\n L b\nCOLUMNS\n x a 1 b 1\nRHS\n rhs a 2 b 1\nENDATA\n").unwrap());
        assert!(infeasibility_witness(&p, None));
        p.row_upper[1] = 3.;
        assert!(!infeasibility_witness(&p, None));
        assert!(dual_bound(&p, &[1e-12, 0.]).is_some_and(|v| v <= 0.));
        p.row_upper[1] = f64::INFINITY;
        assert!(dual_bound(&p, &[1e-12, 0.]).is_none());
    }

    #[test]
    fn objective_box_tightens_finite_big_m_without_mutating_the_node() {
        let mut p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G need\nCOLUMNS\n t obj 1 need 1\nRHS\n r need 40000\nENDATA\n"
        ).unwrap());
        p.col_upper[0] = 1e12;
        let y = [1. + 1e-13];
        assert!(dual_bound(&p, &y).unwrap() < 39999.99);
        let v = capped_support(&p, &y, 80000.).unwrap();
        assert!((39999.99999..=40000.).contains(&v));
        assert_eq!(p.col_upper[0], 1e12);
    }

    #[test]
    fn objective_box_certifies_unbounded_recourse_without_clipping_prices() {
        // min t, t >= s and s >= 1. The price of the second row is
        // slightly large, leaving an unbounded wrong-sign residual on s.
        let mut p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G link\n G need\nCOLUMNS\n t obj 1 link 1\n s link -1 need 1\nRHS\n r need 1\nENDATA\n"
        ).unwrap());
        let y = [1., 1. + 1e-8];
        for sign in [1., -1.] {
            // Reflect t to exercise a finite upper rather than lower endpoint.
            p.cost[0] = sign;
            p.a_matrix.values[0] = sign;
            if sign < 0. {
                p.col_lower[0] = f64::NEG_INFINITY;
                p.col_upper[0] = 0.;
            }
            assert!(dual_bound(&p, &y).is_none());
            let before = p.col_upper.clone();
            for cap in [0.5, 1., 2., 100.] {
                let value = capped_support(&p, &y, cap).unwrap();
                assert!(value <= cap && value <= 1. && value >= cap.min(1.) - 2e-6);
                assert_eq!(p.col_upper, before);
            }
            assert!(capped_support(&p, &y, f64::INFINITY).is_none());
        }
        p.cost[0] = 0.;
        assert!(capped_support(&p, &y, 2.).is_none());
    }

    #[test]
    fn heuristic_snapshot_checks_rows_matrix_and_both_deadlines() {
        let p = LpProblem::from_owned_mps(
            xepa_core::mps::parse_mps_str(
                "NAME t\nROWS\n N obj\n G r\nCOLUMNS\n x obj 1 r 1\nRHS\n rhs r 1\nENDATA\n",
            )
            .unwrap(),
        );
        let mut solver = NodeLp::default();
        assert_eq!(solver.solve_node(&p, &[], &[]).solution, [1.]);
        let mut q = p.clone();
        q.a_matrix.values[0] = 2.;
        assert_eq!(solver.solve_lp(&q, &[], &[]).solution, [0.5]);
        q.row_lower[0] = 6.;
        assert_eq!(solver.solve_lp(&q, &[], &[]).solution, [3.]);
        assert_eq!(solver.solve_lp(&q, &[(0, 4., 4.)], &[]).solution, [4.]);
        assert_eq!(solver.solve_lp(&q, &[], &[]).solution, [3.]);
        let future = Some(Instant::now() + Duration::from_secs(2));
        solver.set_deadline(future);
        assert_eq!(
            solver
                .solve_lp_until(&q, &[], &[], Some(Instant::now()))
                .status,
            LpStatus::TimeLimit
        );
        assert_eq!(solver.solve_node(&p, &[], &[]).solution, [1.]);
        solver.set_deadline(Some(Instant::now()));
        assert_eq!(
            solver.solve_lp_until(&q, &[], &[], future).status,
            LpStatus::TimeLimit
        );
    }

    #[test]
    fn temporary_cut_deadline_never_extends_search_and_is_restorable() {
        let mut lp = NodeLp::default();
        let soon = Instant::now() + Duration::from_secs(1);
        let late = soon + Duration::from_secs(3);
        assert_eq!(lp.limit_deadline(soon), None);
        assert_eq!(lp.limit_deadline(late), Some(soon));
        assert_eq!(lp.deadline, Some(soon));
        lp.set_deadline(Some(late));
        let old = lp.limit_deadline(soon);
        assert_eq!(lp.deadline, Some(soon));
        lp.set_deadline(old);
        assert_eq!(lp.deadline, Some(late));
    }

    #[test]
    fn stale_or_unverified_basis_prices_never_drive_child_fixings() {
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G r\nCOLUMNS\n x obj 1 r 1\n y obj 7 r 1\nRHS\n rhs r 1\nENDATA\n"
        ).unwrap());
        let mut lp = NodeLp::default();
        let r = lp.solve_node(&p, &[], &[]);
        assert_eq!(r.status, LpStatus::Optimal);
        assert!(lp.reduced_cost_hint().is_some());
        assert_eq!(lp.node_reduced_costs(r.objective).unwrap()[1], 6.);
        assert!(lp.node_reduced_costs(r.objective).is_none());
        lp.solve_node(&p, &[], &[]);
        assert!(lp.node_reduced_costs(r.objective + 1.).is_none());
        lp.solve_node(&p, &[], &[]);
        lp.discard_prices();
        assert!(lp.reduced_cost_hint().is_some());
        assert!(lp.node_reduced_costs(r.objective).is_none());
        lp.solve_node(&p, &[], &[]);
        lp.set_deadline(Some(Instant::now()));
        assert_eq!(lp.solve_node(&p, &[], &[]).status, LpStatus::TimeLimit);
        assert!(lp.node_reduced_costs(r.objective).is_none());
    }

    #[test]
    fn siblings_restore_bounds_and_replace_or_retract_cuts() {
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G r\nCOLUMNS\n x obj 1 r 1\n y obj 2 r 1\nRHS\n rhs r 2\nBOUNDS\n UP b x 5\n UP b y 5\nENDATA\n"
        ).unwrap());
        let lp = NodeLp::default();
        let cut = |j, rhs| Cut {
            indices: vec![j],
            coefficients: vec![1.],
            rhs,
            sense: CutSense::Ge,
            efficacy: 0.,
            cut_type: cuts::CutType::MIR,
            age: 0,
        };
        let check = |b: &[(usize, f64, f64)], c: &[Cut], expected: f64| {
            let r = lp.solve_node(&p, b, c);
            assert_eq!(r.status, LpStatus::Optimal);
            assert!((r.objective - expected).abs() < 1e-7);
        };
        check(&[], &[], 2.);
        check(&[(0, 0., 0.)], &[cut(1, 1.)], 4.);
        {
            let trial = lp.primal(&p);
            // The parent bound x=0 must be released. The cut y>=1 stays.
            assert_eq!(trial.solve_lp(&p, &[], &[]).solution, [1., 1.]);
            assert_eq!(
                trial.solve_lp(&p, &[(1, 0., 0.)], &[]).status,
                LpStatus::Infeasible
            );
            assert_eq!(trial.solve_lp(&p, &[(0, 2., 2.)], &[]).solution, [2., 1.]);
            assert_eq!(trial.solve_lp(&p, &[], &[]).solution, [1., 1.]);
            assert_eq!(trial.solve_lp(&p.clone(), &[], &[]).solution, [2., 0.]);
            assert_eq!(trial.projection_start(&p).unwrap().shape(), (2, 2));
            assert!(trial.projection_start(&p.clone()).is_none());
        }
        check(&[(0, 0., 0.)], &[cut(1, 1.)], 4.);
        check(&[], &[cut(1, 1.)], 3.);
        check(&[(1, 2., 5.)], &[cut(1, 1.), cut(0, 2.)], 6.);
        check(&[], &[cut(1, 1.), cut(0, 3.)], 5.);
        check(&[], &[cut(1, 1.)], 3.);
        assert_eq!(
            lp.solve_node(&p, &[(0, 0., 0.), (0, 1., 1.)], &[]).status,
            LpStatus::Infeasible
        );
        check(&[], &[], 2.);
    }

    #[test]
    fn lifted_child_repartitions_bounds_and_does_not_leak_to_siblings() {
        let (m, n) = (1024, 3072);
        let js: Vec<_> = (0..n).collect();
        let is: Vec<_> = js.iter().map(|j| j / 3).collect();
        let p = LpProblem {
            name: String::new(),
            num_rows: m,
            num_cols: n,
            a_matrix: xepa_core::CscMatrix::from_coo(&is, &js, &vec![1.; n], m, n),
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: vec![1.; m],
            row_upper: vec![f64::INFINITY; m],
            cost: vec![1.; n],
            offset: 0.,
            sense: ObjSense::Minimize,
            integrality: vec![Integrality::Binary; n],
            row_names: vec![],
            col_names: vec![],
        };
        let lp = NodeLp::default();
        for (bounds, want) in [
            (vec![], 1024.),
            (vec![(0, 1., 1.), (1, 1., 1.)], 1025.),
            (vec![(0, 0., 0.)], 1024.),
            (vec![], 1024.),
        ] {
            let r = lp.solve_node(&p, &bounds, &[]);
            assert_eq!(r.status, LpStatus::Optimal);
            assert!((r.objective - want).abs() < 1e-6);
            for (j, l, u) in bounds {
                assert!(r.solution[j] >= l - 1e-7 && r.solution[j] <= u + 1e-7);
            }
            assert!(lp.lifted.borrow().is_some());
            assert!(lp.reduced_cost_hint().is_none());
        }
    }
    #[test]
    fn activation_repair_keeps_root_fractional_and_unchanged() {
        let mut mps = String::from("NAME t\nROWS\n N obj\n L link\n G demand\nCOLUMNS\n");
        for j in 0..32 {
            mps.push_str(&format!(" x{j} obj 1 link -2\n"));
        }
        mps.push_str(" flow demand 1 link 1\nRHS\n rhs demand 1\nBOUNDS\n");
        for j in 0..32 {
            mps.push_str(&format!(" BV b x{j}\n"));
        }
        mps.push_str("ENDATA\n");
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(&mps).unwrap());
        let lp = NodeLp::default();
        let root = lp.solve_node(&p, &[], &[]);
        assert_eq!(root.status, LpStatus::Optimal);
        assert!((root.objective - 0.5).abs() < 1e-7);
        assert!(lp.activation_seed(&root.solution, Duration::ZERO).is_none());
        let seed = lp
            .activation_seed(&root.solution, Duration::from_secs(1))
            .unwrap();
        assert!(is_integer_feasible(&p, &seed));
        assert!((compute_objective(&p, &seed) - 1.).abs() < 1e-7);
        assert!((lp.solve_node(&p, &[], &[]).objective - 0.5).abs() < 1e-7);
    }
}
#[cfg(test)]
mod explanation_tests {
    use super::*;
    #[test]
    fn augmented_ray_survives_certification_and_drops_unrelated_branches() {
        let mut rows = crate::decomposition::Rows::default();
        rows.add([(0, 1.), (1, 1.)], 0.5, f64::INFINITY);
        let mut p = rows.model(vec![0.; 3], vec![0.; 3], vec![1.; 3]);
        p.integrality.fill(xepa_core::Integrality::Binary);
        let cuts = [Cut {
            indices: vec![0, 1],
            coefficients: vec![1., 1.],
            rhs: 1.,
            sense: CutSense::Ge,
            cut_type: crate::cuts::CutType::MIR,
            efficacy: 0.,
            age: 0,
        }];
        let mut lp = NodeLp::default();
        let b = [(0, 0., 0.), (1, 0., 0.), (2, 1., 1.)];
        let _ = lp.solve_node(&p, &b, &cuts);
        lp.ray.replace(Some(vec![0., 1.]));
        let mut stale = cuts.clone();
        stale[0].rhs = 0.;
        assert!(!lp.certify_cut_ray(&stale));
        assert!(lp.ray_model(&p, &stale).is_none());
        assert!(lp.certify_cut_ray(&cuts));
        let scope = lp.ray_model(&p, &cuts).unwrap();
        assert_eq!(scope.col_upper, p.col_upper);
        assert_eq!(lp.explain(&scope, &b), Some(vec![(1, 0.), (3, 0.)]));
        assert!(!lp.certify_cut_ray(&cuts));
    }

    #[test]
    fn separating_ray_drops_irrelevant_decision_and_rejects_cut_or_wrong_sign() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N z\n G a\nCOLUMNS\n x a 1\n y a 1\n w z 1\nRHS\n r a 1\nBOUNDS\n BV p x\n BV p y\n BV p w\nENDATA\n").unwrap());
        let mut lp = NodeLp::default();
        let b = [(0, 0., 0.), (1, 0., 0.), (2, 1., 1.)];
        lp.ray.replace(Some(vec![1.]));
        assert_eq!(lp.explain(&p, &b), Some(vec![(1, 0.), (3, 0.)]));
        for v in [vec![-1.], vec![1., 1.], vec![f64::NAN]] {
            lp.ray.replace(Some(v));
            assert!(lp.explain(&p, &b).is_none());
        }
        lp.ray.replace(Some(vec![1.]));
        assert!(lp.explain(&p, &b[..1]).is_none());
    }
}
