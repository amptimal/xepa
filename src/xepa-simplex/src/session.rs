//! Persistent LP solves on a fixed matrix. Reuse an optimal basis only when
//! primal feasibility and reduced costs justify it in the original units.
use crate::{
    DualSimplexSolver, SimplexBasis, SimplexConfig, SimplexResult, SimplexStatus, VarStatus,
    data::SimplexData, lu::SparseLU, solve::SimplexTiming,
};
use std::time::Instant;
use xepa_core::{LpProblem, ObjSense, certificate::dot};
mod active_rows;
pub mod reload;
mod sifting;
mod view;
pub use view::LpView;

/// The row prices that identify a vertex can come from an auxiliary
/// objective. Dual pushes must always use the original row prices.
struct PushPoint<'a> {
    x: &'a [f64],
    y: &'a [f64],
    ranking: Option<&'a [f64]>,
    prices: Option<(&'a [f64], &'a [f64])>,
}

#[derive(Clone, Copy, Debug)]
pub struct Residuals {
    pub primal: f64,
    pub dual: f64,
    pub relative_gap: f64,
    pub infinite_bound_violation: f64,
    pub objective: f64,
}
impl Residuals {
    pub(crate) fn satisfies(&self, cfg: &SimplexConfig) -> bool {
        self.primal <= cfg.primal_tol
            && self.dual <= cfg.dual_tol
            && self.acceptable(cfg.primal_tol.max(cfg.dual_tol).min(1e-7))
    }

    pub fn acceptable(&self, tol: f64) -> bool {
        self.primal <= tol
            && self.dual <= tol
            && self.relative_gap <= tol
            && self.infinite_bound_violation <= tol.min(1e-9)
            && self.objective.is_finite()
    }
}

/// Compensated c_j - A_j' y for final certification and basis refinement.
/// FMA recovers the multiplication error, TwoSum the addition error. This
/// matters when a zero-cost column balances several large opposing prices.
pub(crate) fn price(p: &LpProblem, j: usize, y: &[f64]) -> f64 {
    let (rows, vals) = p.a_matrix.col_slice(j);
    compensated_price(p.cost[j], rows.iter().copied().zip(vals.iter().copied()), y)
}

pub(crate) fn compensated_price(
    sum: f64,
    column: impl Iterator<Item = (usize, f64)>,
    y: &[f64],
) -> f64 {
    dot(sum, column.map(|(i, a)| (-a, y[i])))
}

/// Independently recompute primal activity, reduced costs, complementary
/// slackness and objective. Avoid multiplying an infinite bound by zero.
pub fn check_solution(p: &LpProblem, x: &[f64], y: &[f64]) -> Option<Residuals> {
    if x.len() != p.num_cols || y.len() != p.num_rows || x.iter().chain(y).any(|v| !v.is_finite()) {
        return None;
    }
    let activity = p.a_matrix.checked_activity(x);
    check_prices(p, x, y, &activity, |j| price(p, j, y))
}

/// A compressed solution repeats values across whole groups of columns.
/// In long rows, summing those repetitions in storage order can lose more
/// than the feasibility tolerance. Reuse the grouping pass's row view.
pub(crate) fn check_grouped(
    p: &LpProblem,
    rows: &xepa_core::CsrMatrix,
    x: &[f64],
    y: &[f64],
) -> Option<Residuals> {
    if x.len() != p.num_cols || y.len() != p.num_rows || x.iter().chain(y).any(|v| !v.is_finite()) {
        return None;
    }
    let activity: Vec<_> = (0..p.num_rows)
        .map(|i| {
            let (cols, vals) = rows.row_slice(i);
            -compensated_price(0., cols.iter().copied().zip(vals.iter().copied()), x)
        })
        .collect();
    check_prices(p, x, y, &activity, |j| price(p, j, y))
}

pub(crate) fn check_prices(
    p: &LpProblem,
    x: &[f64],
    y: &[f64],
    activity: &[f64],
    mut reduced: impl FnMut(usize) -> f64,
) -> Option<Residuals> {
    let sign = if p.sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut r = Residuals {
        primal: 0.,
        dual: 0.,
        relative_gap: 0.,
        infinite_bound_violation: 0.,
        objective: p.objective_at(x),
    };
    let mut gap = 0.;
    let mut check = |v: f64, lo: f64, hi: f64, d: f64| -> Option<()> {
        if !v.is_finite() || !d.is_finite() || lo.is_nan() || hi.is_nan() || lo > hi {
            return None;
        }
        r.primal = r.primal.max(lo - v).max(v - hi);
        let bound = if d >= 0. { lo } else { hi };
        if !bound.is_finite() || (v - bound).abs() > 1e-7 {
            r.dual = r.dual.max(d.abs());
        }
        if !bound.is_finite() {
            r.infinite_bound_violation = r.infinite_bound_violation.max(d.abs());
        }
        if bound.is_finite() {
            gap += (d * (v - bound)).abs();
        }
        Some(())
    };
    for j in 0..p.num_cols {
        let d = reduced(j);
        check(x[j], p.col_lower[j], p.col_upper[j], sign * d)?;
    }
    for i in 0..p.num_rows {
        check(activity[i], p.row_lower[i], p.row_upper[i], sign * y[i])?;
    }
    r.relative_gap = gap / r.objective.abs().max(1.);
    Some(r)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SolvePurpose {
    Session,
    Node { reuse_prices: bool },
    Crossover,
    Sifting,
    DelayedRows,
}

impl SolvePurpose {
    fn use_primal_repair(self, edits: usize, columns: usize) -> bool {
        // A crash basis can be primal feasible without any cost edits.
        // For ordinary edits, prefer a dual restart when a distance
        // projection replaces many coefficients in the objective.
        match self {
            Self::Session => edits > 0 && edits <= columns.isqrt(),
            // Appending nonbasic columns at zero preserves primal feasibility.
            Self::Crossover | Self::Sifting => true,
            // The active-row relaxation can have a much larger optimal
            // face. A primal-feasible seed may spend thousands of pivots
            // moving on that face. Rebuild dual feasibility here, as for
            // later rounds that add the omitted violated inequalities.
            Self::DelayedRows | Self::Node { .. } => false,
        }
    }
}

pub struct LpSession {
    // Dense model vectors remain authoritative after edits. Discard the
    // packed matrix on structural changes. Only consumers that request
    // an external LP need a frozen copy of the current two-way matrix.
    problem: LpProblem,
    frozen: std::sync::OnceLock<LpProblem>,
    data: SimplexData,
    state: Option<(SimplexBasis, SparseLU)>,
    extended: Option<SimplexResult>,
    workspace: Option<Box<crate::solve::SolveWorkspace>>,
    point: Option<std::sync::Arc<crate::solve::NodePoint>>,
    cost_edits: usize,
    pub basis_hits: usize,
    pub repairs: usize,
}
impl LpSession {
    pub fn new(problem: LpProblem) -> Self {
        let mut data = SimplexData::from_lp(&problem);
        if problem.sense == ObjSense::Maximize {
            for v in &mut data.cost {
                *v = -*v;
            }
        }
        Self {
            problem,
            frozen: Default::default(),
            data,
            state: None,
            extended: None,
            workspace: None,
            point: None,
            cost_edits: 0,
            basis_hits: 0,
            repairs: 0,
        }
    }
    /// Sparse layouts and triangular factors are immutable. Only the update
    /// stack, basis and mutable model vectors need to be private.
    pub fn snapshot(&self) -> Self {
        Self {
            problem: self.problem.clone(),
            frozen: Default::default(),
            data: self.data.clone(),
            state: self.state.clone(),
            extended: self.extended.clone(),
            workspace: None,
            point: self.point.clone(),
            cost_edits: self.cost_edits,
            basis_hits: 0,
            repairs: 0,
        }
    }
    pub fn checkpoint(&self) -> Option<BasisCheckpoint> {
        Some(BasisCheckpoint(
            self.data.matrix.clone(),
            self.state.clone()?,
        ))
    }
    pub fn restore(&mut self, c: &BasisCheckpoint) -> bool {
        if !std::sync::Arc::ptr_eq(&self.data.matrix, &c.0) {
            return false;
        }
        self.extended = None;
        self.state = Some(c.1.clone());
        true
    }
    /// The caller independently certifies the returned dual or ray using
    /// the trial box. A failed repair never changes the parent session.
    pub fn probe(
        &self,
        bounds: &[(usize, f64, f64)],
        mut cfg: SimplexConfig,
    ) -> Option<SimplexResult> {
        let (basis, lu) = self.state.as_ref()?;
        type Scratch = (SimplexData, Option<Box<crate::solve::SolveWorkspace>>);
        thread_local! {static SCRATCH:std::cell::RefCell<Option<Scratch>>=const{std::cell::RefCell::new(None)};}
        SCRATCH.with_borrow_mut(|slot| {
            let (data, workspace) = slot.get_or_insert_with(|| (self.data.clone(), None));
            if !std::sync::Arc::ptr_eq(&self.data.matrix, &data.matrix) {
                *data = self.data.clone();
            }
            data.lower.copy_from_slice(&self.data.lower);
            data.upper.copy_from_slice(&self.data.upper);
            data.cost.copy_from_slice(&self.data.cost);
            for &(j, l, u) in bounds {
                if j >= data.num_cols {
                    return None;
                }
                data.lower[j] = data.lower[j].max(l);
                data.upper[j] = data.upper[j].min(u);
                if data.lower[j] > data.upper[j] {
                    return None;
                }
            }
            cfg.use_perturbation = false;
            let solver = DualSimplexSolver::new(cfg);
            let warm = solver.validate_warm_basis(data, basis);
            let seed = self.node_start();
            let mut r = solver.repair_cached(data, warm, &mut Some(lu.clone()), seed, workspace);
            if self.problem.sense == ObjSense::Maximize {
                r.objective = -r.objective;
                for v in &mut r.y {
                    *v = -*v
                }
            }
            r.objective += self.problem.offset;
            Some(r)
        })
    }
    fn capture_node(
        &self,
        r: &SimplexResult,
        (mut reduced, activity): (Vec<f64>, Vec<f64>),
    ) -> Option<std::sync::Arc<crate::solve::NodePoint>> {
        let d = &self.data;
        let mut y = r.y.clone();
        if self.problem.sense == ObjSense::Maximize {
            for v in y.iter_mut().chain(&mut reduced) {
                *v = -*v;
            }
        }
        reduced.extend(y.iter().map(|v| -v));
        let mut x = r.x.clone();
        // Only logical basics need an activity. A nonbasic must stay
        // exactly on its named bound, including a zero fixed slack.
        for i in 0..d.num_rows {
            let j = d.num_cols + i;
            x.push(match r.basis.var_status[j] {
                VarStatus::Basic => -activity[i],
                VarStatus::Fixed | VarStatus::AtLower => d.lower[j],
                VarStatus::AtUpper => d.upper[j],
                VarStatus::FreeNonbasic => 0.,
            });
        }
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some(std::sync::Arc::new(crate::solve::NodePoint {
            matrix: std::sync::Arc::downgrade(&d.matrix),
            basic: r.basis.basic_vars.clone(),
            x,
            y,
            reduced,
        }))
    }
    fn node_start(&self) -> crate::solve::RepairStart {
        crate::solve::RepairStart::Node(self.point.clone())
    }
    fn install(&mut self, basis: SimplexBasis) -> bool {
        self.extended = None;
        self.state = DualSimplexSolver::new(SimplexConfig::default())
            .factorize_basis(&self.data, &basis)
            .map(|lu| (basis, lu));
        self.state.is_some()
    }
    /// Export a warm start in model order. Appended logical columns can
    /// be exported without materializing the packed matrix or factoring it.
    pub fn export_basis(&self) -> Option<(Vec<VarStatus>, Vec<VarStatus>)> {
        let d = &self.data;
        let b = match &self.extended {
            Some(r) => &r.basis,
            None => &self.state.as_ref()?.0,
        };
        if b.var_status.len() != d.num_total || b.basic_vars.len() != d.num_rows {
            return None;
        }
        let status = |j: usize| b.var_status[j].with_bounds(d.lower[j], d.upper[j]);
        let cols = (0..d.num_cols).map(status).collect();
        let rows = (d.num_cols..d.num_total)
            .map(|j| status(j).negated())
            .collect();
        Some((cols, rows))
    }

    /// Install an external basis in model order. Row statuses refer to Ax,
    /// while the internal slack is -Ax. Reject a singular or incomplete basis.
    pub fn import_basis(&mut self, cols: &[VarStatus], rows: &[VarStatus]) -> bool {
        let d = &self.data;
        if cols.len() != d.num_cols || rows.len() != d.num_rows || rows.is_empty() {
            return false;
        }
        let mut b = SimplexBasis::new(d.num_total, d.num_rows);
        b.var_status[..d.num_cols].copy_from_slice(cols);
        for (i, &status) in rows.iter().enumerate() {
            b.var_status[d.num_cols + i] = status.negated();
        }
        for (j, &v) in b.var_status.iter().enumerate() {
            let (lo, hi) = (d.lower[j], d.upper[j]);
            match v {
                VarStatus::Basic => b.basic_vars.push(j),
                VarStatus::Fixed if lo != hi => return false,
                VarStatus::AtLower if !lo.is_finite() => return false,
                VarStatus::AtUpper if !hi.is_finite() => return false,
                VarStatus::FreeNonbasic if lo.is_finite() || hi.is_finite() => return false,
                _ => {}
            }
        }
        if b.basic_vars.len() != d.num_rows {
            return false;
        }
        b.rebuild_index();
        // External imports are transactional. A singular suggestion must
        // not discard a previously usable factorization or pending rows.
        let Some(lu) = DualSimplexSolver::with_defaults().factorize_basis(d, &b) else {
            return false;
        };
        self.state = Some((b, lu));
        self.extended = None;
        true
    }
    /// Factor a proposed lifting in original coordinates. A rejected
    /// proposal must leave the cold session available for normal crossover.
    pub(crate) fn try_basis_candidate(
        &mut self,
        columns: &[VarStatus],
        rows: &[VarStatus],
        tol: f64,
        objective: f64,
        end: Instant,
    ) -> Option<SimplexResult> {
        if self.has_basis() || self.extended.is_some() || !self.import_basis(columns, rows) {
            return None;
        }
        let candidate = self.reuse(&DualSimplexSolver::with_defaults()).filter(|r| {
            !xepa_core::execution::cancelled()
                && Instant::now() < end
                && (r.objective - objective).abs() <= 1e-7 * objective.abs().max(1.)
                && check_solution(self.model(), &r.x, &r.y)
                    .is_some_and(|v| v.acceptable(tol.min(1e-7)))
        });
        if candidate.is_none() {
            self.state = None;
        }
        candidate
    }
    /// Remove a sorted set of rows. Pivot their logicals into the basis,
    /// then delete the corresponding unit columns and compress row IDs.
    /// A singular/unstable pivot discards the warm start, never the edit.
    pub fn remove_rows(&mut self, rows: &[usize]) {
        if rows.is_empty() {
            return;
        }
        let (n, m) = (self.problem.num_cols, self.problem.num_rows);
        assert!(rows.windows(2).all(|w| w[0] < w[1]) && rows[rows.len() - 1] < m);
        let mut map = vec![usize::MAX; m];
        let mut kept = vec![];
        let mut deleted = rows.iter().copied().peekable();
        for (i, target) in map.iter_mut().enumerate() {
            if deleted.next_if_eq(&i).is_none() {
                *target = kept.len();
                kept.push(i)
            }
        }
        self.materialize();
        let basis = self.state.take().and_then(|(mut b, mut lu)| {
            let (mut e, mut v) = (vec![0.; m], vec![0.; m]);
            for &i in rows {
                if b.is_basic(n + i) {
                    continue;
                }
                e[i] = 1.;
                lu.ftran(&e, &mut v);
                e[i] = 0.;
                let pos = (0..m)
                    .filter(|&k| {
                        let j = b.basic_vars[k];
                        (j < n || map[j - n] != usize::MAX) && v[k].is_finite() && v[k].abs() > 1e-9
                    })
                    .max_by(|&l, &r| v[l].abs().total_cmp(&v[r].abs()))?;
                let support: Vec<_> = (0..m).filter(|&k| v[k] != 0.).collect();
                if !lu.update_entering(&self.data, n + i, pos, &v, &support) {
                    return None;
                }
                let j = b.basic_vars[pos];
                b.pivot(
                    n + i,
                    pos,
                    if self.data.lower[j].is_finite() {
                        VarStatus::AtLower
                    } else if self.data.upper[j].is_finite() {
                        VarStatus::AtUpper
                    } else {
                        VarStatus::FreeNonbasic
                    },
                );
            }
            let mut new = SimplexBasis::new(n + kept.len(), kept.len());
            new.var_status[..n].copy_from_slice(&b.var_status[..n]);
            for (k, &i) in kept.iter().enumerate() {
                new.var_status[n + k] = b.var_status[n + i];
            }
            for j in b.basic_vars {
                if j < n {
                    new.basic_vars.push(j)
                } else if map[j - n] != usize::MAX {
                    new.basic_vars.push(n + map[j - n]);
                }
            }
            new.rebuild_index();
            Some(new)
        });
        self.frozen.take();
        let p = &mut self.problem;
        let d = &mut self.data;
        std::sync::Arc::make_mut(&mut d.matrix)
            .remove_rows(rows)
            .expect("validated row deletion");
        // Keep model export lazy, including after deletion of pending cuts.
        // With no rows the empty matrix itself must carry the column count.
        p.a_matrix = xepa_core::CscMatrix::empty(0, if kept.is_empty() { n } else { 0 });
        for (k, &i) in kept.iter().enumerate() {
            p.row_lower[k] = p.row_lower[i];
            p.row_upper[k] = p.row_upper[i];
            d.lower[n + k] = d.lower[n + i];
            d.upper[n + k] = d.upper[n + i];
            if p.row_names.len() == m {
                p.row_names.swap(k, i);
            }
        }
        if p.row_names.len() != m {
            p.row_names.clear();
        }
        p.num_rows = kept.len();
        p.row_names.truncate(p.num_rows);
        p.row_lower.truncate(p.num_rows);
        p.row_upper.truncate(p.num_rows);
        d.num_rows = p.num_rows;
        d.num_total = n + p.num_rows;
        d.lower.truncate(d.num_total);
        d.upper.truncate(d.num_total);
        d.cost.truncate(d.num_total);
        if let Some(b) = basis
            && !kept.is_empty()
        {
            self.install(b);
        }
    }
    /// Append security constraints in one CSC batch. The previous columns
    /// retain their indices and each new row gets a basic slack.
    pub fn append_rows(&mut self, a: &xepa_core::CscMatrix, lo: &[f64], hi: &[f64]) {
        assert_eq!(a.ncols, self.problem.num_cols);
        assert_eq!(lo.len(), a.nrows);
        assert_eq!(hi.len(), a.nrows);
        assert!(
            lo.iter()
                .zip(hi)
                .all(|(&l, &h)| l <= h && l < f64::INFINITY && h > f64::NEG_INFINITY)
        );
        if lo.is_empty() {
            return;
        }
        // If the current optimum satisfies the new rows, zero new dual
        // multipliers and basic slacks give an optimal extended basis.
        let candidate = self
            .extended
            .take()
            .or_else(|| self.reuse(&DualSimplexSolver::with_defaults()));
        let p = &mut self.problem;
        assert!(
            p.num_rows
                .checked_add(a.nrows)
                .is_some_and(|m| m <= u32::MAX as usize)
        );
        // Validate the entire batch before changing either orientation.
        std::sync::Arc::make_mut(&mut self.data.matrix)
            .append_rows(a)
            .expect("invalid constraint batch");
        self.frozen.take();
        if p.a_matrix.nrows != 0 {
            p.a_matrix = xepa_core::CscMatrix::empty(0, 0);
        }
        let first = p.num_cols + p.num_rows;
        if p.row_names.len() != p.num_rows {
            p.row_names.clear();
        }
        if !p.row_names.is_empty() {
            p.row_names
                .extend((p.num_rows..p.num_rows + a.nrows).map(|i| format!("row_{i}")));
        }
        p.row_lower.extend_from_slice(lo);
        p.row_upper.extend_from_slice(hi);
        p.num_rows += a.nrows;
        self.data.num_rows = p.num_rows;
        self.data.num_total += a.nrows;
        self.data.cost.resize(self.data.num_total, 0.);
        self.data.lower.extend(hi.iter().map(|v| -v));
        self.data.upper.extend(lo.iter().map(|v| -v));
        if let Some((basis, lu)) = &mut self.state {
            lu.append_slacks(a, &basis.basic_index);
            basis.basic_index.extend(first - p.num_cols..p.num_rows);
            basis.basic_vars.extend(first..first + a.nrows);
            basis.var_status.resize(first + a.nrows, VarStatus::Basic);
            if let Some(mut r) = candidate {
                r.y.resize(p.num_rows, 0.);
                r.basis = basis.clone();
                r.iterations = 0;
                r.timing = Default::default();
                self.extended = Some(r);
            }
        }
    }

    /// Attempt a sparse flow basis without disturbing existing warm state.
    /// Accept only after refactoring and checking both sides of the LP.
    pub fn try_linked(&mut self, seconds: f64) -> Option<SimplexResult> {
        if seconds <= 0.
            || seconds.is_nan()
            || self.state.is_some()
            || self.extended.is_some()
            || !crate::linked::candidate(self.model())
        {
            return None;
        }
        let start = Instant::now();
        let end = start + std::time::Duration::from_secs_f64(seconds.min(3.));
        let basis = crate::linked::basis(self.model(), &self.data, end)?;
        if !self.install(basis) {
            return None;
        }
        if let Some(mut result) = self.reuse(&DualSimplexSolver::with_defaults()) {
            result.solve_time = start.elapsed();
            return Some(result);
        }
        self.state = None;
        None
    }

    /// Crash from an approximate point. Select a triangular structural
    /// minor, retaining basic slacks in all other rows. No fixings are imposed.
    pub fn seed_point(&mut self, x: &[f64], y: &[f64]) -> usize {
        self.crash_point(x, y, None)
    }

    fn try_push(
        &mut self,
        x: &[f64],
        y: &[f64],
        prices: Option<(&[f64], &[f64])>,
        start: Instant,
        end: Instant,
        purpose: SolvePurpose,
    ) -> Option<(usize, SimplexResult)> {
        self.push_point(
            PushPoint {
                x,
                y,
                ranking: None,
                prices,
            },
            start,
            end,
            purpose,
        )
    }

    /// Try an auxiliary vertex without installing its objective or using
    /// it to certify the answer. Failed attempts leave the session intact.
    pub fn try_face_crossover(
        &mut self,
        x: &[f64],
        y: &[f64],
        ranking: &[f64],
        prices: Option<(&[f64], &[f64])>,
        end: Instant,
    ) -> Option<(usize, SimplexResult)> {
        let start = Instant::now();
        if start >= end
            || xepa_core::execution::cancelled()
            || self.has_basis()
            || self.extended.is_some()
            || x.len() != self.data.num_cols
            || y.len() != self.data.num_rows
            || ranking.len() != y.len()
            || !x.iter().chain(y).chain(ranking).all(|v| v.is_finite())
        {
            return None;
        }
        self.push_point(
            PushPoint {
                x,
                y,
                ranking: Some(ranking),
                prices,
            },
            start,
            end,
            SolvePurpose::Crossover,
        )
    }

    fn push_point(
        &mut self,
        point: PushPoint<'_>,
        start: Instant,
        end: Instant,
        purpose: SolvePurpose,
    ) -> Option<(usize, SimplexResult)> {
        let PushPoint {
            x,
            y,
            ranking,
            prices,
        } = point;
        let maximize = self.problem.sense == ObjSense::Maximize;
        let negate = |v: &[f64]| v.iter().map(|a| -a).collect::<Vec<_>>();
        let flipped = maximize.then(|| negate(y));
        let y = flipped.as_deref().unwrap_or(y);
        let flipped_rank = ranking.filter(|_| maximize).map(negate);
        let rank_y = flipped_rank.as_deref().or(ranking).unwrap_or(y);
        let moved = crate::crossover::face::candidate(&self.data, x, end);
        let solver = DualSimplexSolver::with_defaults();
        // A weak pivot can lose rank during a push, final refactor or
        // cleanup. Retry from the original point after a speculative walk.
        // On compact LPs also try wider candidate sets. This changes
        // only the crash basis, never the acceptance tolerances.
        let compact = self.problem.num_rows <= 4096 && self.data.nnz() <= 200_000;
        let attempts = crate::crossover::Attempt::sequence(
            compact,
            crate::crossover::large(&self.data),
            self.data.num_total,
        );
        let mut skip_stronger_floor = false;
        for (trial, attempt) in attempts.enumerate() {
            if skip_stronger_floor && attempt.floor > 1e-8 {
                continue;
            }
            if xepa_core::execution::cancelled() || Instant::now() >= end {
                return None;
            }
            let d = &self.data;
            let x = if trial == 0 {
                moved.as_deref().unwrap_or(x)
            } else {
                x
            };
            let proposed = crate::crossover::identify(d, x, rank_y, prices, end, attempt).and_then(
                |(basis, count)| {
                    if xepa_core::execution::cancelled() || Instant::now() >= end {
                        return None;
                    }
                    let lu = solver.factorize_basis(d, &basis)?;
                    Some((basis, count, lu))
                },
            );
            let Some((mut basis, count, mut lu)) = proposed else {
                skip_stronger_floor = attempt.width == 1e-7 && (trial != 0 || moved.is_none());
                continue;
            };
            if trial == 0
                && crate::crossover::WidePricing::for_model(d)
                    == crate::crossover::WidePricing::Sift
                && let Some(mut result) = self.sift_seeded(
                    SimplexConfig {
                        time_limit: end.saturating_duration_since(Instant::now()).as_secs_f64()
                            * 0.5,
                        max_iterations: self.problem.num_rows.saturating_mul(2).max(128),
                        ..Default::default()
                    },
                    &mut 0,
                    Some((&basis, y)),
                )
            {
                result.solve_time = start.elapsed();
                return Some((count, result));
            }
            let d = &self.data;
            let Some((dual, primal)) =
                crate::crossover::push(d, &mut basis, &mut lu, x, y, end, attempt)
            else {
                continue;
            };
            if xepa_core::execution::cancelled() || Instant::now() >= end {
                return None;
            }
            if dual + primal != 0 {
                drop(lu);
                let Some(fresh) = solver.factorize_basis(d, &basis) else {
                    continue;
                };
                lu = fresh;
            }
            if let Some(mut result) = self.certify_push(&solver, basis, lu, end, purpose) {
                result.solve_time = start.elapsed();
                result.timing.dual_pushes = dual;
                result.timing.primal_pushes = primal;
                return Some((count, result));
            }
            // A stronger floor affects only the primal pass. Without a
            // primal exchange the same failed basis would be tried twice.
            skip_stronger_floor =
                attempt.width == 1e-7 && primal == 0 && (trial != 0 || moved.is_none());
        }
        None
    }

    /// Recover the basis from a crossover on a presolved subproblem.
    /// Keep sparse factors for incremental cleanup and restore the prior
    /// session if refactorization or verification fails.
    pub fn lift_crossover(
        &mut self,
        ps: &xepa_presolve::PresolveResult,
        reduced: &SimplexResult,
        end: Instant,
    ) -> Option<SimplexResult> {
        if self.has_basis()
            || ps.orig_ncols != self.problem.num_cols
            || ps
                .row_mapping
                .iter()
                .any(|&row| row >= self.problem.num_rows)
            || Instant::now() >= end
            || xepa_core::execution::cancelled()
        {
            return None;
        }
        let lift = crate::recover::lift(self.model(), ps, reduced, end)?;
        let solver = DualSimplexSolver::with_defaults();
        let mut result = std::iter::once(lift.basis)
            .chain(lift.alternate)
            .find_map(|basis| {
                if Instant::now() >= end || xepa_core::execution::cancelled() {
                    return None;
                }
                let lu = solver.factorize_basis(&self.data, &basis)?;
                self.certify_push(&solver, basis, lu, end, SolvePurpose::Crossover)
            })?;
        result.iterations += reduced.iterations;
        result.timing.primal_pushes += reduced.timing.primal_pushes;
        result.timing.dual_pushes += reduced.timing.dual_pushes;
        Some(result)
    }

    fn certify_push(
        &mut self,
        solver: &DualSimplexSolver,
        basis: SimplexBasis,
        lu: SparseLU,
        end: Instant,
        purpose: SolvePurpose,
    ) -> Option<SimplexResult> {
        if xepa_core::execution::cancelled() || Instant::now() >= end {
            return None;
        }
        let old = self.state.replace((basis, lu));
        let extended = self.extended.take();
        // Never publish a speculative basis or trust the push arithmetic.
        let mut result = self.reuse(solver);
        if result.is_none() && !xepa_core::execution::cancelled() && Instant::now() < end {
            // Keep the verified factorization warm and charge simplex
            // cleanup to the same deadline as identification and pushes.
            // A failed push can cycle on a degenerate face. Leave a
            // bounded number of exchanges per basic variable before
            // discarding this trial and trying the stronger pivot floor.
            let trial = self.solve_internal(
                SimplexConfig {
                    max_iterations: self.problem.num_rows.saturating_mul(2).max(128),
                    max_ft_updates: if crate::crossover::large(&self.data) {
                        4096
                    } else {
                        SimplexConfig::default().max_ft_updates
                    },
                    time_limit: end.saturating_duration_since(Instant::now()).as_secs_f64(),
                    ..Default::default()
                },
                purpose,
            );
            // A final residual rejection can leave a useful basis.
            // Recompute both vectors and refine prices from its factors.
            // Never accept the rejected point or override a stop.
            if matches!(
                trial.status,
                SimplexStatus::Optimal | SimplexStatus::NumericalError
            ) && Instant::now() < end
                && !xepa_core::execution::cancelled()
            {
                if self.state.as_ref().is_some_and(|(b, _)| {
                    b.basic_vars == trial.basis.basic_vars && b.var_status == trial.basis.var_status
                }) || self.install(trial.basis)
                {
                    result = self.reuse(solver);
                    if let Some(r) = &mut result {
                        r.iterations = trial.iterations;
                    }
                }
            }
        }
        if result.is_none() {
            self.state = old;
            self.extended = extended;
        }
        result
    }

    /// Attempt sparse basis recovery without a cold simplex fallback.
    /// A caller with a second interior point can retry when this fails.
    pub fn try_crossover(
        &mut self,
        x: &[f64],
        y: &[f64],
        deadline: Instant,
    ) -> Option<(usize, SimplexResult)> {
        let start = Instant::now();
        let seconds = deadline.checked_duration_since(start)?.as_secs_f64();
        self.sparse_crossover(x, y, None, start, seconds)
    }

    fn sparse_crossover(
        &mut self,
        x: &[f64],
        y: &[f64],
        prices: Option<(&[f64], &[f64])>,
        start: Instant,
        seconds: f64,
    ) -> Option<(usize, SimplexResult)> {
        if let Some(r) = self.try_linked(seconds * 0.5) {
            let count = r
                .basis
                .basic_vars
                .iter()
                .filter(|&&j| j < self.problem.num_cols)
                .count();
            return Some((count, r));
        }
        if seconds > 0.
            && self.problem.num_rows >= 64
            && let Some(end) =
                start.checked_add(std::time::Duration::from_secs_f64(seconds.min(1e9)))
            && let Some(result) = self
                .try_active_rows(x, y, prices, start, end)
                .or_else(|| self.try_push(x, y, prices, start, end, SolvePurpose::Crossover))
        {
            return Some(result);
        }
        None
    }

    /// Try a linked flow basis, sparse pushes, then a triangular crash. The
    /// returned count is the number of structural columns in the chosen seed.
    pub fn crossover(&mut self, x: &[f64], y: &[f64], seconds: f64) -> (usize, SimplexResult) {
        self.crossover_with_prices(x, y, None, seconds)
    }

    /// Use nonnegative lower and upper bound multipliers in model units
    /// to rank columns for sparse crossover. The prices are hints only.
    /// Every accepted basis still goes through simplex certification.
    pub fn crossover_with_prices(
        &mut self,
        x: &[f64],
        y: &[f64],
        prices: Option<(&[f64], &[f64])>,
        seconds: f64,
    ) -> (usize, SimplexResult) {
        self.crossover_with_retry(x, y, prices, seconds, |_, _| None)
    }

    /// Consult one alternate seed only when both push and short crash
    /// attempts fail. A proposal cannot edit the model or replace the
    /// objective. The original seed remains available for the cold solve.
    pub fn crossover_with_retry(
        &mut self,
        x: &[f64],
        y: &[f64],
        prices: Option<(&[f64], &[f64])>,
        seconds: f64,
        retry: impl FnOnce(&LpProblem, f64) -> Option<(Vec<f64>, Vec<f64>)>,
    ) -> (usize, SimplexResult) {
        let start = Instant::now();
        if let Some(r) = self.sparse_crossover(x, y, prices, start, seconds) {
            return r;
        }
        let mut spent = 0;
        let trial = (seconds * 0.05).min(0.15);
        if trial >= 0.001
            && self.problem.num_rows <= 4096
            && self.problem.num_cols <= 8192
            && self.data.nnz() <= 200_000
        {
            let end = start + std::time::Duration::from_secs_f64(trial);
            let count = self.crash_point(x, y, Some(end));
            if count > 0 && !xepa_core::execution::cancelled() && Instant::now() < end {
                let r = self.solve(SimplexConfig {
                    max_iterations: 128,
                    time_limit: end.saturating_duration_since(Instant::now()).as_secs_f64(),
                    ..Default::default()
                });
                if r.status == SimplexStatus::Optimal && self.has_basis() {
                    return (count, r);
                }
                spent = r.iterations;
            }
            // Never let a failed speculative basis leak into the fallback.
            self.state = None;
            self.extended = None;
        }
        // Spend at most a quarter of the remaining time on a second
        // point and pushes together. Keep the original fallback budget.
        let remaining = seconds - start.elapsed().as_secs_f64();
        if remaining >= 0.1 && !self.has_basis() && !xepa_core::execution::cancelled() {
            let budget = (remaining * 0.25).min(2.);
            let end = Instant::now() + std::time::Duration::from_secs_f64(budget);
            if let Some((other_x, other_y)) = retry(self.model(), budget * 0.5)
                && other_x.len() == self.problem.num_cols
                && other_y.len() == self.problem.num_rows
                && other_x.iter().chain(&other_y).all(|v| v.is_finite())
                && let Some((count, mut result)) = self.try_crossover(&other_x, &other_y, end)
            {
                result.iterations += spent;
                result.solve_time = start.elapsed();
                return (count, result);
            }
        }
        let count = if start.elapsed().as_secs_f64() < seconds {
            self.seed_point(x, y)
        } else {
            0
        };
        let mut result = self.solve(SimplexConfig {
            time_limit: (seconds - start.elapsed().as_secs_f64()).max(0.),
            ..Default::default()
        });
        result.iterations += spent;
        (count, result)
    }

    fn crash_point(&mut self, x: &[f64], y: &[f64], deadline: Option<Instant>) -> usize {
        let p = self.model();
        if x.len() != p.num_cols
            || y.len() != p.num_rows
            || x.iter().chain(y).any(|v| !v.is_finite())
        {
            return 0;
        }
        let d = &self.data;
        let nearest = |j: usize, v: f64| {
            if d.lower[j] == d.upper[j] {
                VarStatus::Fixed
            } else if d.lower[j].is_finite() && (v - d.lower[j]).abs() <= (v - d.upper[j]).abs() {
                VarStatus::AtLower
            } else if d.upper[j].is_finite() {
                VarStatus::AtUpper
            } else {
                VarStatus::FreeNonbasic
            }
        };
        let mut b = crate::crash::slack_basis(d);
        let mut activity = vec![0.; p.num_rows];
        p.a_matrix.matvec(x, &mut activity);
        let mut order = Vec::new();
        for (j, &v) in x.iter().enumerate() {
            b.var_status[j] = nearest(j, v);
            let dist = (v - d.lower[j]).min(d.upper[j] - v);
            if dist <= 1e-8 {
                continue;
            }
            let (rows, vals) = p.a_matrix.col_slice(j);
            let rc = p.cost[j] - rows.iter().zip(vals).map(|(&i, &a)| y[i] * a).sum::<f64>();
            order.push((
                j,
                dist.min(1e8) / ((1. + rc.abs()) * rows.len().max(1) as f64),
            ));
        }
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        // A nondegenerate barrier optimum reveals both sides of the basis.
        // Try the active rows as a block, without requiring triangularity.
        // A failed factorization or residual check falls through to crash.
        if let Some(end) = deadline {
            if order.is_empty() {
                return 0;
            }
            let mut tight = Vec::new();
            for (i, &v) in activity.iter().enumerate() {
                let gap = (v - p.row_lower[i]).min(p.row_upper[i] - v);
                if gap <= 1e-6 {
                    let strength = if p.row_lower[i] == p.row_upper[i] {
                        f64::INFINITY
                    } else {
                        y[i].abs()
                    };
                    tight.push((i, strength));
                }
            }
            if !tight.is_empty() {
                tight.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut candidate = b.clone();
                for (&(j, _), &(i, _)) in order.iter().zip(&tight) {
                    candidate.pivot(j, i, nearest(p.num_cols + i, -activity[i]));
                }
                let solver = DualSimplexSolver::with_defaults();
                for attempt in 0..3 {
                    if xepa_core::execution::cancelled() || Instant::now() >= end {
                        return 0;
                    }
                    if let Some(factors) = solver.factorize_basis(d, &candidate) {
                        let nb = candidate
                            .basic_vars
                            .iter()
                            .filter(|&&j| j < p.num_cols)
                            .count();
                        self.state = Some((candidate, factors));
                        self.extended = None;
                        return nb;
                    }
                    if attempt == 2
                        || Instant::now() >= end
                        || solver
                            .factorize_basis_with_repair(d, &mut candidate)
                            .is_none()
                    {
                        break;
                    }
                }
            }
            return 0;
        }
        let mut count = 0;
        let mut covered = vec![false; p.num_rows];
        for (j, _) in order {
            let (rows, vals) = p.a_matrix.col_slice(j);
            // Every earlier structural column is zero on an uncovered row.
            // Prefer active rows, then large pivots, to limit cleanup work.
            let mut best = None;
            let mut score = 0.;
            for (&i, &a) in rows.iter().zip(vals) {
                if covered[i] || a.abs() <= 1e-8 {
                    continue;
                }
                let distance = (activity[i] - p.row_lower[i])
                    .min(p.row_upper[i] - activity[i])
                    .max(0.);
                let merit = a.abs() / (1. + distance);
                if merit > score {
                    best = Some(i);
                    score = merit;
                }
            }
            if let Some(i) = best {
                b.pivot(j, i, nearest(p.num_cols + i, -activity[i]));
                count += 1;
                for &r in rows {
                    covered[r] = true;
                }
            }
        }
        if count > 0 && self.install(b) {
            count
        } else {
            0
        }
    }

    /// The latest solve retained a nonsingular basis for reoptimization.
    pub fn has_basis(&self) -> bool {
        self.state.is_some()
    }

    // Correct B x_B = -N x_N without changing any nonbasic side.
    // The stored slacks are signed (s = -Ax). For a basic slack the
    // corresponding RHS entry can be set to zero since its column is
    // the unit vector in that row. It changes only the slack correction.
    fn refine_basic_values(
        &self,
        r: &SimplexResult,
        lu: &SparseLU,
        y: &[f64],
        reduced: &[f64],
        tol: f64,
    ) -> Option<(Vec<f64>, Residuals)> {
        let p = self.model();
        let d = &self.data;
        let mut x = r.x.clone();
        for (j, v) in x.iter_mut().enumerate() {
            *v = match r.basis.var_status[j] {
                VarStatus::AtLower | VarStatus::Fixed => d.lower[j],
                VarStatus::AtUpper => d.upper[j],
                VarStatus::FreeNonbasic => 0.,
                VarStatus::Basic => continue,
            };
            if !v.is_finite() {
                return None;
            }
        }
        let mut rhs = vec![0.; p.num_rows];
        let mut dx = vec![0.; p.num_rows];
        for _ in 0..3 {
            if xepa_core::execution::cancelled() {
                return None;
            }
            for (i, v) in rhs.iter_mut().enumerate() {
                let j = p.num_cols + i;
                let target = match r.basis.var_status[j] {
                    VarStatus::AtLower | VarStatus::Fixed => -d.lower[j],
                    VarStatus::AtUpper => -d.upper[j],
                    VarStatus::FreeNonbasic => 0.,
                    VarStatus::Basic => {
                        *v = 0.;
                        continue;
                    }
                };
                *v = compensated_price(target, d.row(i), &x);
                if !v.is_finite() {
                    return None;
                }
            }
            lu.ftran(&rhs, &mut dx);
            for (&j, &v) in r.basis.basic_vars.iter().zip(&dx) {
                if j < p.num_cols {
                    x[j] += v;
                    if !x[j].is_finite() {
                        return None;
                    }
                }
            }
            for (i, v) in rhs.iter_mut().enumerate() {
                *v = -compensated_price(0., d.row(i), &x);
            }
            let checked = check_prices(p, &x, y, &rhs, |j| reduced[j])?;
            if checked.acceptable(tol) {
                return Some((x, checked));
            }
        }
        None
    }

    /// Refine an optimal basis when rounding the prices to single f64s
    /// loses accuracy in A' y. Retain the low part through the reduced-cost
    /// and gap checks. Only the returned row prices are rounded to f64.
    pub fn refine_prices(&self, r: &mut SimplexResult, tol: f64) -> Option<(Residuals, Vec<f64>)> {
        let p = self.model();
        let basis = &r.basis;
        if !matches!(
            r.status,
            SimplexStatus::Optimal | SimplexStatus::NumericalError
        ) || r.x.len() != p.num_cols
            || r.y.len() != p.num_rows
            || basis.basic_vars.len() != p.num_rows
            || basis.var_status.len() != self.data.num_total
            || basis.basic_vars.iter().any(|&j| j >= self.data.num_total)
        {
            return None;
        }
        // A strict price check can reject the rounded solution before
        // the session has retained its factors. Rebuild locally and let
        // the compensated original-space check decide. Never reuse an
        // unrelated warm basis or publish a speculative state.
        let fresh;
        let lu = if let Some((saved, lu)) = &self.state
            && saved.basic_vars == basis.basic_vars
        {
            lu
        } else {
            fresh = DualSimplexSolver::with_defaults().factorize_basis(&self.data, basis)?;
            &fresh
        };
        let mut rhs = vec![0.; p.num_rows];
        let mut low = vec![0.; p.num_rows];
        for (v, &j) in rhs.iter_mut().zip(&basis.basic_vars) {
            *v = if j < p.num_cols {
                price(p, j, &r.y)
            } else {
                -r.y[j - p.num_cols]
            };
        }
        lu.btran(&rhs, &mut low);
        let y: Vec<_> = r.y.iter().zip(&low).map(|(hi, lo)| hi + lo).collect();
        let mut reduced = vec![0.; p.num_cols];
        p.a_matrix.matvec_transpose(&low, &mut reduced);
        for (j, v) in reduced.iter_mut().enumerate() {
            *v = price(p, j, &r.y) - *v;
        }
        let activity = p.a_matrix.checked_activity(&r.x);
        let mut check = check_prices(p, &r.x, &y, &activity, |j| reduced[j])?;
        if check.primal > tol.min(1e-10)
            && let Some((x, corrected)) = self.refine_basic_values(r, lu, &y, &reduced, tol)
            && (corrected.primal < check.primal || !check.acceptable(tol))
        {
            r.x = x;
            r.objective = corrected.objective;
            check = corrected;
        }
        if !check.acceptable(tol) {
            return None;
        }
        r.y = y;
        Some((check, reduced))
    }

    /// Recompute structural reduced costs from the current basis for search
    /// ordering. This does not check dual feasibility or certify a bound.
    pub fn reduced_cost_hint(&self) -> Option<Vec<f64>> {
        let (basis, lu) = self.state.as_ref()?;
        let cb: Vec<_> = basis
            .basic_vars
            .iter()
            .map(|&j| self.problem.cost.get(j).copied().unwrap_or(0.))
            .collect();
        let mut y = vec![0.; cb.len()];
        lu.btran(&cb, &mut y);
        let mut rc = vec![0.; self.problem.num_cols];
        for (j, v) in rc.iter_mut().enumerate() {
            *v = self.data.column_dot(j, &y);
        }
        for (r, &c) in rc.iter_mut().zip(&self.problem.cost) {
            *r = c - *r;
        }
        Some(rc)
    }

    /// Suggest a tableau aggregation from a basic structural variable.
    /// Consumers must reconstruct the aggregation from the matrix.
    pub fn basic_multiplier(&self, j: usize) -> Option<Vec<f64>> {
        let (basis, lu) = self.state.as_ref()?;
        let k = *basis.basic_index.get(j)?;
        let mut e = vec![0.; self.problem.num_rows];
        *e.get_mut(k)? = 1.;
        let mut y = vec![0.; e.len()];
        lu.btran(&e, &mut y);
        Some(y)
    }
    /// Export a compact CSC only on demand. Incremental solves read the
    /// editable matrix directly, including all residual and price checks.
    pub fn model(&self) -> &LpProblem {
        if self.problem.num_rows == self.problem.a_matrix.nrows {
            return &self.problem;
        }
        self.frozen.get_or_init(|| {
            let mut p = self.problem.clone();
            p.a_matrix = self.data.to_csc();
            p
        })
    }
    /// Row and column counts without exporting a packed model.
    pub fn shape(&self) -> (usize, usize) {
        self.data.shape()
    }

    /// Check whether this session's matrix and objective match `p` without
    /// forcing a lazy `to_csc()` export.
    pub fn matches_base_problem(&self, p: &LpProblem) -> bool {
        if self.problem.num_cols != p.num_cols
            || self.problem.num_rows != p.num_rows
            || self.problem.cost != p.cost
            || self.problem.sense != p.sense
            || self.problem.offset != p.offset
            || self.problem.row_lower != p.row_lower
            || self.problem.row_upper != p.row_upper
        {
            return false;
        }
        let mut expected = Vec::new();
        for j in 0..p.num_cols {
            let (rows, vals) = p.a_matrix.col_slice(j);
            for (r, v) in self.data.column(j) {
                expected.push((r, v));
            }
            if expected.len() != rows.len() {
                return false;
            }
            if expected.windows(2).any(|w| w[0].0 > w[1].0) {
                expected.sort_unstable_by_key(|&(r, _)| r);
            }
            if expected
                .iter()
                .zip(rows.iter().copied().zip(vals.iter().copied()))
                .any(|(&(r1, v1), (r2, v2))| r1 != r2 || v1 != v2)
            {
                return false;
            }
            expected.clear();
        }
        true
    }

    /// Stored nonzeros, including appended rows, without exporting CSC.
    pub fn nnz(&self) -> usize {
        self.data.nnz()
    }

    /// Validate and return reduced costs in caller units in one column scan.
    pub fn prices(&self, x: &[f64], y: &[f64]) -> Option<(Residuals, Vec<f64>)> {
        let mut prices = Vec::with_capacity(self.data.num_cols);
        let residual = self.verify_with(x, y, |v| prices.push(v))?;
        Some((residual, prices))
    }
    fn verify(&self, x: &[f64], y: &[f64]) -> Option<Residuals> {
        self.verify_with(x, y, |_| {})
    }
    fn verify_with(&self, x: &[f64], y: &[f64], record: impl FnMut(f64)) -> Option<Residuals> {
        self.verify_activity(x, y, record).map(|(v, _)| v)
    }
    fn verify_activity(
        &self,
        x: &[f64],
        y: &[f64],
        mut record: impl FnMut(f64),
    ) -> Option<(Residuals, Vec<f64>)> {
        let p = &self.problem;
        if x.len() != p.num_cols
            || y.len() != p.num_rows
            || x.iter().chain(y).any(|v| !v.is_finite())
        {
            return None;
        }
        // The live matrix can have rows absent from the packed snapshot.
        let activity: Vec<_> = (0..p.num_rows)
            .map(|i| -compensated_price(0., self.data.row(i), x))
            .collect();
        check_prices(p, x, y, &activity, |j| {
            let v = compensated_price(p.cost[j], self.data.column(j), y);
            record(v);
            v
        })
        .map(|v| (v, activity))
    }
    fn materialize(&mut self) {
        // Row extension keeps the updated basis and its factors live.
        self.extended = None;
    }
    /// Intersect a node domain without requesting packed CSC export.
    /// A contradiction leaves the previous domain intact.
    pub fn restrict_col(&mut self, j: usize, lo: f64, hi: f64) -> bool {
        let lower = lo.max(self.problem.col_lower[j]);
        let upper = hi.min(self.problem.col_upper[j]);
        if lo.is_nan()
            || hi.is_nan()
            || lower > upper
            || lower == f64::INFINITY
            || upper == f64::NEG_INFINITY
        {
            return false;
        }
        self.set_col_bounds(j, lower, upper);
        true
    }

    pub fn set_col_bounds(&mut self, j: usize, lo: f64, hi: f64) {
        assert!(lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY);
        if self.problem.col_lower[j] == lo && self.problem.col_upper[j] == hi {
            return;
        }
        self.materialize();
        if let Some(model) = self.frozen.get_mut() {
            model.col_lower[j] = lo;
            model.col_upper[j] = hi;
        }
        self.problem.col_lower[j] = lo;
        self.problem.col_upper[j] = hi;
        self.data.lower[j] = lo;
        self.data.upper[j] = hi;
    }
    pub fn set_row_bounds(&mut self, i: usize, lo: f64, hi: f64) {
        assert!(lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY);
        if self.problem.row_lower[i] == lo && self.problem.row_upper[i] == hi {
            return;
        }
        self.materialize();
        if let Some(model) = self.frozen.get_mut() {
            model.row_lower[i] = lo;
            model.row_upper[i] = hi;
        }
        self.problem.row_lower[i] = lo;
        self.problem.row_upper[i] = hi;
        self.data.lower[self.data.num_cols + i] = -hi;
        self.data.upper[self.data.num_cols + i] = -lo;
    }
    pub fn set_cost(&mut self, j: usize, c: f64) {
        assert!(c.is_finite());
        if self.problem.cost[j] == c {
            return;
        }
        self.materialize();
        if let Some(model) = self.frozen.get_mut() {
            model.cost[j] = c;
        }
        self.point = None;
        self.cost_edits = self.cost_edits.saturating_add(1);
        self.problem.cost[j] = c;
        self.data.cost[j] = if self.problem.sense == ObjSense::Minimize {
            c
        } else {
            -c
        };
    }
    /// Recompute basic values and multipliers with the saved factors. Only
    /// return a zero-pivot solve if the updated basis is still optimal.
    fn reuse(&self, solver: &DualSimplexSolver) -> Option<SimplexResult> {
        self.check_basis(solver, &mut None)
    }

    // Keep a feasible point even when a changed objective invalidates its prices.
    fn check_basis(
        &self,
        solver: &DualSimplexSolver,
        primal: &mut Option<Vec<f64>>,
    ) -> Option<SimplexResult> {
        let (basis, lu) = self.state.as_ref()?;
        let d = &self.data;
        let mut basis = solver.validate_warm_basis(d, basis);
        let mut x = vec![0.; d.num_total];
        for (j, v) in x.iter_mut().enumerate() {
            if basis.is_basic(j) {
                continue;
            }
            if d.lower[j] == d.upper[j] {
                basis.var_status[j] = VarStatus::Fixed;
            }
            if basis.var_status[j] == VarStatus::Fixed && d.lower[j] != d.upper[j] {
                return None;
            }
            *v = match basis.var_status[j] {
                VarStatus::AtLower | VarStatus::Fixed => d.lower[j],
                VarStatus::AtUpper => d.upper[j],
                _ => 0.,
            };
            if !v.is_finite() {
                return None;
            }
        }
        let mut xb = vec![0.; d.num_rows];
        let mut y = xb.clone();
        let mut rhs = xb.clone();
        solver.compute_basic_values(d, &basis, lu, &x, &mut xb, &mut rhs, &mut []);
        for (&j, v) in basis.basic_vars.iter().zip(xb) {
            // A changed branch bound commonly invalidates a basic
            // variable. Skip the attempted zero-pivot return in that case.
            if v < d.lower[j] - solver.config.primal_tol
                || v > d.upper[j] + solver.config.primal_tol
            {
                return None;
            }
            x[j] = v;
        }

        solver.compute_duals(d, &basis, lu, &mut y, &mut rhs);
        if self.problem.sense == ObjSense::Maximize {
            for v in &mut y {
                *v = -*v;
            }
        }
        let mut residuals = self.verify(&x[..d.num_cols], &y)?;
        if !residuals.satisfies(&solver.config) {
            // Large objective coefficients can lose several digits in B^T y.
            // Refine the basic prices in original units before discarding a
            // primal-feasible basis. Accumulate products with their FMA error.
            if residuals.primal > solver.config.primal_tol {
                return None;
            }
            if residuals.dual > 1e-5 {
                *primal = Some(x);
                return None;
            }
            let mut correction = vec![0.; d.num_rows];
            for _ in 0..2 {
                for (k, &j) in basis.basic_vars.iter().enumerate() {
                    if j >= d.num_cols {
                        rhs[k] = -y[j - d.num_cols];
                        continue;
                    }
                    let mut sum = self.problem.cost[j];
                    let mut low = 0.;
                    for (coordinate, coefficient) in d.column(j) {
                        let a = -coefficient;
                        let price = y[coordinate];
                        let term = a * price;
                        let t = sum + term;
                        let v = t - sum;
                        low += (sum - (t - v)) + (term - v) + a.mul_add(price, -term);
                        sum = t;
                    }
                    rhs[k] = sum + low;
                }
                lu.btran(&rhs, &mut correction);
                for (yi, &delta) in y.iter_mut().zip(&correction) {
                    *yi += delta;
                }
                residuals = self.verify(&x[..d.num_cols], &y)?;
                if residuals.satisfies(&solver.config) {
                    break;
                }
            }
            if !residuals.satisfies(&solver.config) {
                residuals =
                    self.interior_prices(&x[..d.num_cols], &mut y, residuals, &solver.config)?;
            }
        }
        x.truncate(d.num_cols);
        Some(SimplexResult {
            x,
            y,
            basis,
            objective: residuals.objective,
            status: SimplexStatus::Optimal,
            iterations: 0,
            solve_time: Default::default(),
            timing: SimplexTiming::default(),
        })
    }

    // A sub-ulp error can give a near-zero reduced cost the wrong sign
    // on an interval many orders wider than the primal point. Moving the
    // prices toward zero moves reduced costs toward the objective vector.
    // This is only a proposal. Recheck every bound, row, price and gap
    // with the actual f64 vector that the caller would receive.
    fn interior_prices(
        &self,
        x: &[f64],
        y: &mut [f64],
        current: Residuals,
        cfg: &SimplexConfig,
    ) -> Option<Residuals> {
        if current.primal > cfg.primal_tol
            || current.dual > cfg.dual_tol
            || current.infinite_bound_violation > 1e-9
            || !current.relative_gap.is_finite()
            || !self
                .problem
                .col_upper
                .iter()
                .zip(&self.problem.col_lower)
                .any(|(&u, &l)| u.is_finite() && l.is_finite() && u - l >= 1e7)
        {
            return None;
        }
        let mut trial = vec![0.; y.len()];
        for margin in [3e-12, 1e-11, 1e-10] {
            for (price, &original) in trial.iter_mut().zip(y.iter()) {
                *price = original * (1. - margin);
            }
            let check = self.verify(x, &trial)?;
            if check.satisfies(cfg) {
                y.copy_from_slice(&trial);
                return Some(check);
            }
        }
        None
    }

    /// Attempt row generation without a full-model retry. Callers may
    /// choose a different presolver on failure. Only a checked optimum
    /// is returned, with the primal and dual in original coordinates.
    pub fn try_row_generation(&mut self, cfg: SimplexConfig) -> Option<SimplexResult> {
        self.generate_rows(cfg, &mut 0)
    }

    /// Try a cold relaxation on tight and violated rows, warm-starting as
    /// constraints are restored. Any failure falls back to the full model.
    pub fn solve_with_row_generation(&mut self, mut cfg: SimplexConfig) -> SimplexResult {
        let start = Instant::now();
        let mut spent = 0;
        let mut trial = cfg.clone();
        trial.time_limit = (cfg.time_limit * 0.65).min(12.);
        if let Some(r) = self.generate_rows(trial, &mut spent) {
            return r;
        }
        cfg.time_limit = (cfg.time_limit - start.elapsed().as_secs_f64()).max(0.);
        cfg.max_iterations = cfg.max_iterations.saturating_sub(spent);
        let mut r = self.solve(cfg);
        r.iterations += spent;
        r.solve_time = start.elapsed();
        r
    }

    fn generate_rows(
        &mut self,
        mut cfg: SimplexConfig,
        iters: &mut usize,
    ) -> Option<SimplexResult> {
        if self.extended.is_some()
            || self.has_basis()
            || self.problem.sense != ObjSense::Minimize
            || cfg.dual_objective_limit.is_some()
            || !(cfg.time_limit > 0.)
        {
            return None;
        }
        let started = Instant::now();
        let p = self.model();
        let m = p.num_rows;
        let n = p.num_cols;
        if p.col_lower
            .iter()
            .zip(&p.col_upper)
            .chain(p.row_lower.iter().zip(&p.row_upper))
            .any(|(&l, &u)| !(l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY))
        {
            return None;
        }
        let mut active = vec![false; m];
        let mut rows = Vec::new();
        let mut ax = vec![0.; m];
        let x: Vec<_> = (0..n)
            .map(|j| {
                if p.cost[j] < 0. && p.col_upper[j].is_finite() {
                    p.col_upper[j]
                } else if p.cost[j] > 0. && p.col_lower[j].is_finite() {
                    p.col_lower[j]
                } else {
                    0f64.clamp(p.col_lower[j], p.col_upper[j])
                }
            })
            .collect();
        p.a_matrix.matvec(&x, &mut ax);
        for i in 0..m {
            if ax[i] <= p.row_lower[i] + 1e-8 || ax[i] >= p.row_upper[i] - 1e-8 {
                active[i] = true;
                rows.push(i);
            }
        }
        if rows.is_empty() || rows.len() > m * 2 / 3 {
            return None;
        }
        let mut small = Self::new(crate::working::subset(p, &rows));
        let limit = cfg.time_limit;

        // Bound the number of refactorizations. The last round includes
        // every remaining row, even when only a few violated rows remain.
        let mut timing = SimplexTiming::default();
        let rounds = 6;
        for round in 0..=rounds {
            let mut local = cfg.clone();
            local.time_limit = (limit - started.elapsed().as_secs_f64()).max(0.);
            if local.time_limit == 0. || local.max_iterations == 0 {
                return None;
            }
            // Dense restricted matrices are expensive to refactor. Allow
            // longer update chains there, retaining the LU fill safeguards.
            if local.max_ft_updates == SimplexConfig::default().max_ft_updates
                && small.model().a_matrix.values.len() > 64 * small.model().num_cols.max(rows.len())
            {
                local.max_ft_updates = 420;
            }
            let mut r = small.solve(local);
            timing.accumulate(&r.timing);
            *iters += r.iterations;
            if r.status != SimplexStatus::Optimal {
                return None;
            }
            cfg.max_iterations = cfg.max_iterations.saturating_sub(r.iterations);
            p.a_matrix.matvec(&r.x, &mut ax);
            let mut add = vec![];
            for i in 0..m {
                if !active[i]
                    && (round + 1 >= rounds
                        || ax[i] < p.row_lower[i] - 1e-8
                        || ax[i] > p.row_upper[i] + 1e-8)
                {
                    active[i] = true;
                    add.push(i);
                }
            }
            if add.is_empty() {
                // Remap slacks in basis order. Omitted rows get zero
                // multipliers and basic slacks. Check KKT in original units
                // before exposing the result to branch and bound.
                let mut basis = SimplexBasis::new(n + m, m);
                basis.var_status[..n].copy_from_slice(&r.basis.var_status[..n]);
                basis.var_status[n..].fill(VarStatus::Basic);
                let mut y = vec![0.; m];
                for (k, &i) in rows.iter().enumerate() {
                    y[i] = r.y[k];
                    basis.var_status[n + i] = r.basis.var_status[n + k];
                }
                basis.basic_vars = r
                    .basis
                    .basic_vars
                    .iter()
                    .map(|&j| if j < n { j } else { n + rows[j - n] })
                    .collect();
                basis
                    .basic_vars
                    .extend((0..m).filter(|&i| !active[i]).map(|i| n + i));
                if basis.basic_vars.len() != m {
                    return None;
                }
                basis.rebuild_index();
                let check = check_solution(p, &r.x, &y)?;
                if !check.acceptable(1e-7) || !self.install(basis.clone()) {
                    return None;
                }
                r.basis = basis;
                r.y = y;
                r.objective = check.objective;
                r.iterations = *iters;
                r.timing = timing;
                r.solve_time = started.elapsed();
                return Some(r);
            }
            let next = crate::working::subset(p, &add);
            small.append_rows(&next.a_matrix, &next.row_lower, &next.row_upper);
            rows.extend(add);
        }
        None
    }
    pub fn solve(&mut self, cfg: SimplexConfig) -> SimplexResult {
        let mut result = self.solve_internal(cfg, SolvePurpose::Session);
        if result.status == SimplexStatus::NumericalError
            && self.problem.col_lower == self.problem.col_upper
            && self.model().fixed_row_conflict()
        {
            result.status = SimplexStatus::Infeasible;
            result.objective = if self.problem.sense == xepa_core::ObjSense::Minimize {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        result
    }

    /// A branching restriction typically excludes the current primal
    /// point. Start its repair directly, retaining the normal final
    /// feasibility and dual checks and cold recovery on numerical failure.
    pub fn solve_node(&mut self, cfg: SimplexConfig) -> SimplexResult {
        self.solve_node_with_prices(cfg, true)
    }

    /// Retain the LU and pricing workspace in both modes. Recomputing
    /// prices trades an additional matrix scan for a freshly priced basis
    /// when small differences on a degenerate face affect tree search.
    pub fn solve_node_with_prices(
        &mut self,
        cfg: SimplexConfig,
        reuse_prices: bool,
    ) -> SimplexResult {
        if !reuse_prices {
            self.point = None;
        }
        self.solve_internal(cfg, SolvePurpose::Node { reuse_prices })
    }

    // Crossover owns its own fallback policy. A failed warm repair must
    // return to the caller before an unrelated cold solve uses the budget.
    fn solve_internal(&mut self, mut cfg: SimplexConfig, purpose: SolvePurpose) -> SimplexResult {
        let start = Instant::now();
        let limit = cfg.time_limit;
        let remaining = || (limit - start.elapsed().as_secs_f64()).max(0.);
        let edits = std::mem::take(&mut self.cost_edits);
        let reprice = purpose.use_primal_repair(edits, self.data.num_cols);
        // Preserve a requested cold presolve. Warm solves and repairs must
        // keep the existing basis in the session's original coordinates.
        cfg.use_presolve &= self.state.is_none() && self.extended.is_none();
        if self.state.is_none() && self.extended.is_none() && crate::linked::candidate(self.model())
        {
            if let Some(result) = self.try_linked(cfg.time_limit * 0.25) {
                return result;
            }
            cfg.time_limit = remaining();
        }
        if cfg.time_limit > 0.
            && let Some(r) = &self.extended
            && let Some(check) = self.verify(&r.x, &r.y).filter(|v| v.satisfies(&cfg))
        {
            let mut r = r.clone();
            self.basis_hits += 1;
            r.objective = check.objective;
            r.solve_time = start.elapsed();
            return r;
        }
        self.materialize();
        let solver = DualSimplexSolver::new(cfg.clone());
        let mut primal = None;
        if cfg.time_limit > 0.
            && !matches!(purpose, SolvePurpose::Node { .. })
            && let Some(mut r) = self.check_basis(&solver, &mut primal)
        {
            r.solve_time = start.elapsed();
            self.basis_hits += 1;
            return r;
        }
        let p = &self.problem;
        let mut retained = None;
        let mut verified = None;
        let mut next_point = None;
        let check = |lp: &Self, r: &SimplexResult, point: &mut _| {
            if matches!(purpose, SolvePurpose::Node { reuse_prices: true }) && p.num_rows > 0 {
                let mut reduced = Vec::with_capacity(lp.data.num_total);
                let (residual, activity) = lp.verify_activity(&r.x, &r.y, |v| reduced.push(v))?;
                *point = Some((reduced, activity));
                Some(residual)
            } else {
                lp.verify(&r.x, &r.y)
            }
        };
        let mut result = if let Some((basis, lu)) = self.state.take() {
            self.repairs += 1;
            let basis = solver.validate_warm_basis(&self.data, &basis);
            let mut warm = cfg.clone();
            warm.use_perturbation = false;
            if !reprice {
                primal = None;
            }
            if primal.is_some() {
                // The original-space check limits sign errors on unbounded
                // columns to 1e-9. Avoid declaring cleanup finished early.
                warm.dual_tol = warm.dual_tol.min(1e-9);
            }
            warm.time_limit = remaining();
            retained = Some(lu);
            // Reuse both sparse matrix layouts. Phase I, cost shifts
            // and perturbation can change only the three dense vectors.
            // Restore them exactly on every exit, including interruption.
            use crate::solve::RepairStart;
            let seed = match primal {
                Some(x) => RepairStart::Primal(x),
                None if purpose == SolvePurpose::Crossover => {
                    // Leave room for residual growth when the original
                    // objective and the eliminated rows are restored.
                    warm.primal_tol = warm.primal_tol.min(1e-9);
                    warm.dual_tol = warm.dual_tol.min(1e-9);
                    RepairStart::Crossover
                }
                None if matches!(purpose, SolvePurpose::Node { .. }) => self.node_start(),
                None => RepairStart::Dual,
            };
            let mut r = DualSimplexSolver::new(warm).repair_cached(
                &mut self.data,
                basis,
                &mut retained,
                seed,
                &mut self.workspace,
            );
            let n = p.num_cols;
            self.data.lower[..n].copy_from_slice(&p.col_lower);
            self.data.upper[..n].copy_from_slice(&p.col_upper);
            self.data.cost[..n].copy_from_slice(&p.cost);
            self.data.cost[n..].fill(0.);
            if p.sense == ObjSense::Maximize {
                for v in &mut self.data.cost[..n] {
                    *v = -*v;
                }
            }
            for i in 0..p.num_rows {
                self.data.lower[n + i] = -p.row_upper[i];
                self.data.upper[n + i] = -p.row_lower[i];
            }
            if p.sense == ObjSense::Maximize {
                r.objective = -r.objective;
                for v in &mut r.y {
                    *v = -*v;
                }
            }
            r.objective += p.offset;
            if r.status == SimplexStatus::Optimal
                && let Some(v) =
                    check(self, &r, &mut next_point).filter(|v| v.satisfies(&solver.config))
            {
                verified = Some(v);
                r
            } else if matches!(
                r.status,
                SimplexStatus::Infeasible | SimplexStatus::DualObjectiveLimit
            ) && retained.is_some()
            {
                // Only the basis is reusable. Test new bounds on every
                // solve, even immediately after a certified contradiction.
                self.state = retained.take().map(|lu| (r.basis.clone(), lu));
                r
            } else if !matches!(purpose, SolvePurpose::Session | SolvePurpose::Node { .. })
                || matches!(
                    r.status,
                    SimplexStatus::TimeLimit
                        | SimplexStatus::IterationLimit
                        | SimplexStatus::DualObjectiveLimit
                )
            {
                r
            } else {
                cfg.time_limit = remaining();
                retained = None;
                cfg.max_iterations = cfg.max_iterations.saturating_sub(r.iterations);
                let mut cold = DualSimplexSolver::new(cfg).solve_lp(self.model());
                cold.iterations += r.iterations;
                cold
            }
        } else {
            // Materialization and checking a rejected basis are part of
            // this call, including when the fallback starts cold.
            cfg.time_limit = remaining();
            DualSimplexSolver::new(cfg).solve_lp(self.model())
        };
        if result.status == SimplexStatus::Optimal {
            if let Some(v) = verified.or_else(|| {
                check(self, &result, &mut next_point).filter(|v| v.satisfies(&solver.config))
            }) {
                result.objective = v.objective;
                if p.num_rows > 0 {
                    self.point = next_point.and_then(|reduced| self.capture_node(&result, reduced));
                    self.state = retained
                        .or_else(|| solver.factorize_basis(&self.data, &result.basis))
                        .map(|lu| (result.basis.clone(), lu));
                }
            } else {
                result.status = SimplexStatus::NumericalError;
            }
        }
        result.solve_time = start.elapsed();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME  t\nROWS\n N obj\n G demand\nCOLUMNS\n x obj 4 demand 1\n y obj 7 demand 1\nRHS\n rhs demand 1\nBOUNDS\n UP b x 2\n UP b y 4\nENDATA\n").unwrap())
    }

    #[test]
    fn node_edits_share_prices_and_apply_one_combined_rhs() {
        for maximize in [false, true] {
            let mut p = model();
            if maximize {
                p.sense = ObjSense::Maximize;
                for c in &mut p.cost {
                    *c = -*c;
                }
            }
            let cfg = SimplexConfig {
                use_presolve: false,
                ..Default::default()
            };
            let mut lp = LpSession::new(p);
            let first = lp.solve_node(cfg.clone());
            assert_eq!(first.status, SimplexStatus::Optimal);
            assert_eq!(first.basis.basic_vars, vec![0]);
            let probe = lp.probe(&[(1, 0.25, 1.)], cfg.clone()).unwrap();
            assert!(probe.timing.reused_prices);
            assert_eq!(probe.timing.bound_columns, 1);
            assert_eq!(probe.x, vec![0.75, 0.25]);
            assert_eq!(lp.model().col_lower[1], 0.);
            lp.set_row_bounds(0, 1.5, f64::INFINITY);
            lp.set_col_bounds(1, 0.25, 1.);
            let edited = lp.solve_node(cfg.clone());
            assert!(edited.timing.reused_prices);
            assert_eq!(edited.timing.bound_columns, 2);
            assert_eq!(edited.x, vec![1.25, 0.25]);
            lp.set_col_bounds(0, 0., 1.);
            let child = lp.solve_node(cfg.clone());
            assert!(child.timing.reused_prices);
            assert_eq!(child.timing.bound_columns, 0);
            assert_eq!(child.x, vec![1., 0.5]);
            lp.set_cost(0, if maximize { -8. } else { 8. });
            let changed = lp.solve_node(cfg.clone());
            assert!(!changed.timing.reused_prices);
            assert_eq!(changed.x, vec![0.5, 1.]);
        }
    }

    #[test]
    fn node_workspace_agrees_with_cold_solves_after_backtracking() {
        let cfg = SimplexConfig {
            use_presolve: false,
            ..Default::default()
        };
        let mut lp = LpSession::new(model());
        for i in 0..300 {
            let lower = (i * 13 % 7) as f64 / 4.;
            let upper = (i * 11 % 12) as f64 / 4.;
            lp.set_row_bounds(0, lower, lower + 1.);
            lp.set_col_bounds(0, 0., upper);
            lp.set_col_bounds(1, (i % 3) as f64 / 4., (i % 5 + 2) as f64 / 4.);
            let warm = lp.solve_node(cfg.clone());
            let cold = DualSimplexSolver::new(cfg.clone()).solve_lp(lp.model());
            assert_eq!(warm.status, cold.status, "edit {i}");
            if warm.status == SimplexStatus::Optimal {
                assert!((warm.objective - cold.objective).abs() < 1e-8, "edit {i}");
            }
        }
    }

    #[test]
    fn session_refines_both_sides_without_moving_nonbasics() {
        for upper in [false, true] {
            let mut p = model();
            if upper {
                p.row_lower[0] = f64::NEG_INFINITY;
                p.row_upper[0] = 1.;
                p.cost[0] = -4.;
            }
            let mut lp = LpSession::new(p);
            let mut r = lp.solve(SimplexConfig {
                use_presolve: false,
                ..Default::default()
            });
            assert_eq!(r.status, SimplexStatus::Optimal);
            assert_eq!(r.x, vec![1., 0.]);
            r.x[0] += if upper { 2e-8 } else { -2e-8 };
            r.y[0] += 5e-8;
            assert!(
                !check_solution(lp.model(), &r.x, &r.y)
                    .unwrap()
                    .acceptable(1e-9)
            );
            let (checked, rc) = lp.refine_prices(&mut r, 1e-9).unwrap();
            assert!(checked.acceptable(1e-9));
            assert_eq!(r.x, vec![1., 0.]);
            assert_eq!(r.y[0], lp.model().cost[0]);
            assert_eq!(r.objective, lp.model().cost[0]);
            assert_eq!(rc[0], 0.);
            // A real violation of the basic variable's bound requires
            // pivoting. Failed refinement must not publish trial values.
            lp.set_col_bounds(0, 0., 0.5);
            let before = r.clone();
            assert!(lp.refine_prices(&mut r, 1e-9).is_none());
            assert_eq!(r.x, before.x);
            assert_eq!(r.y, before.y);
        }
    }

    #[test]
    fn wide_interval_prices_are_checked_in_both_senses() {
        for sign in [1., -1.] {
            let mut p = model();
            p.sense = if sign > 0. {
                ObjSense::Minimize
            } else {
                ObjSense::Maximize
            };
            p.cost = vec![sign, sign];
            p.col_upper.fill(1e12);
            let mut session = LpSession::new(p);
            let cfg = SimplexConfig::default();
            let mut y = [sign * (1. + f64::EPSILON)];
            let x = [1., 0.];
            let raw = session.verify(&x, &y).unwrap();
            assert!(raw.relative_gap > 1e-7);
            session.interior_prices(&x, &mut y, raw, &cfg).unwrap();
            assert!(
                check_solution(session.model(), &x, &y)
                    .unwrap()
                    .satisfies(&cfg)
            );
            session.set_cost(1, sign * (1. - 1e-8));
            let before = y;
            let rejected = session.verify(&x, &y).unwrap();
            assert!(
                session
                    .interior_prices(&x, &mut y, rejected, &cfg)
                    .is_none()
            );
            assert_eq!(before, y);
        }
    }

    #[test]
    fn wide_repricing_recovers_prices_across_sparse_pivots_and_refactors() {
        use std::fmt::Write;
        // Independent unit demands with the initially cheaper supplier first.
        // Scatter the alternative suppliers over hundreds of index words.
        const M: usize = 129;
        const STRIDE: usize = 257;
        let mut text = String::from("NAME  wide\nROWS\n N obj\n");
        for i in 0..M {
            writeln!(text, " E d{i}").unwrap();
        }
        text.push_str("COLUMNS\n");
        for j in 0..M * STRIDE {
            let cost = if j % STRIDE == 0 { 2 } else { 4 };
            writeln!(text, " x{j} obj {cost} d{} 1", j / STRIDE).unwrap();
        }
        text.push_str("RHS\n");
        for i in 0..M {
            writeln!(text, " rhs d{i} 1").unwrap();
        }
        text.push_str("ENDATA\n");
        let problem = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(&text).unwrap());
        let mut session = LpSession::new(problem);
        let cfg = SimplexConfig {
            max_ft_updates: 23,
            use_presolve: false,
            ..Default::default()
        };
        assert_eq!(session.solve(cfg.clone()).objective, 2. * M as f64);
        for cost in [1., 3., 0.5] {
            for i in 1..=M {
                session.set_cost(i * STRIDE - 1, cost);
            }
            let r = session.solve(cfg.clone());
            assert_eq!(r.status, SimplexStatus::Optimal);
            assert!(r.iterations >= M);
            assert_eq!(r.objective, cost.min(2.) * M as f64);
            assert!(session.verify(&r.x, &r.y).unwrap().acceptable(1e-10));
            for (group, &price) in r.x.chunks_exact(STRIDE).zip(&r.y) {
                assert_eq!(price, cost.min(2.));
                assert_eq!(group[if cost < 2. { STRIDE - 1 } else { 0 }], 1.);
            }
        }
    }

    #[test]
    fn reprice_pivots_from_the_feasible_point_in_both_senses() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let sign = if sense == ObjSense::Minimize { 1. } else { -1. };
            let mut p = model();
            p.sense = sense;
            p.cost = vec![4. * sign, 7. * sign];
            // A dual initialization would switch this variable to an
            // arbitrarily distant upper bound after the price edit.
            p.col_upper[1] = 1e10;
            let mut lp = LpSession::new(p);
            assert_eq!(lp.solve(Default::default()).objective, 4. * sign);
            for (cost, expected) in [(3., 3.), (7., 4.), (2., 2.)] {
                lp.set_cost(1, cost * sign);
                let result = lp.solve(Default::default());
                assert_eq!(result.status, SimplexStatus::Optimal);
                assert_eq!(result.objective, expected * sign);
                assert_eq!(result.timing.no_entering_count, 1);
                assert_eq!(result.timing.refactorize_count, 0);
                assert_eq!(lp.solve(Default::default()).iterations, 0);
            }
        }
    }

    #[test]
    fn crossover_keeps_primal_cleanup_even_without_cost_edits() {
        assert!(SolvePurpose::Crossover.use_primal_repair(0, 100));
        assert!(SolvePurpose::Crossover.use_primal_repair(100, 100));
        assert!(!SolvePurpose::DelayedRows.use_primal_repair(0, 100));
        assert!(!SolvePurpose::DelayedRows.use_primal_repair(1, 100));
        assert!(!SolvePurpose::Session.use_primal_repair(0, 100));
        assert!(SolvePurpose::Session.use_primal_repair(10, 100));
        assert!(!SolvePurpose::Session.use_primal_repair(11, 100));
    }

    #[test]
    fn edited_snapshot_preserves_and_consumes_cost_changes_independently() {
        let mut lp = LpSession::new(model());
        assert_eq!(lp.solve(Default::default()).objective, 4.);
        lp.set_cost(1, 2.);
        lp.set_cost(1, 2.);
        let mut child = lp.snapshot();
        assert_eq!(child.cost_edits, 1);
        child.set_cost(0, 1.);
        assert_eq!(child.solve(Default::default()).objective, 1.);
        assert_eq!(child.cost_edits, 0);
        assert_eq!(lp.cost_edits, 1);
        assert_eq!(lp.solve(Default::default()).objective, 2.);
        assert_eq!(lp.cost_edits, 0);
    }

    #[test]
    fn reuse_honors_tighter_primal_tolerance_after_a_bound_change() {
        let mut lp = LpSession::new(model());
        assert_eq!(lp.solve(Default::default()).objective, 4.);
        lp.set_col_bounds(0, 0., 1. - 5e-8);
        let result = lp.solve(SimplexConfig {
            primal_tol: 1e-9,
            dual_tol: 1e-9,
            ..Default::default()
        });
        assert_eq!(result.status, SimplexStatus::Optimal);
        assert!((result.x[1] - 5e-8).abs() < 1e-9);
        assert!((result.objective - (4. + 15e-8)).abs() < 1e-9);
    }

    #[test]
    fn push_checks_original_prices_and_reuses_basis_for_both_senses() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let mut p = model();
            p.sense = sense;
            let sign = if sense == ObjSense::Minimize { 1. } else { -1. };
            p.cost = vec![sign, sign];
            let mut s = LpSession::new(p);
            let start = Instant::now();
            let end = start + std::time::Duration::from_secs(2);
            let (_, r) = s
                .try_push(
                    &[0.5, 0.5],
                    &[sign],
                    None,
                    start,
                    end,
                    SolvePurpose::Crossover,
                )
                .unwrap();
            assert_eq!(r.status, SimplexStatus::Optimal);
            assert!((r.objective - sign).abs() < 1e-10);
            assert!(r.x.contains(&0.));
            assert!(s.has_basis());
            assert!(
                check_solution(s.model(), &r.x, &r.y)
                    .unwrap()
                    .acceptable(1e-9)
            );
            // Price hints can prioritize a different structural
            // column but can never override the recovered certificate.
            for hints in [(&[1., 9.][..], &[1., 9.][..]), (&[f64::NAN][..], &[][..])] {
                let (_, priced) = s
                    .try_push(
                        &[0.5, 0.5],
                        &[sign],
                        Some(hints),
                        start,
                        end,
                        SolvePurpose::Crossover,
                    )
                    .unwrap();
                assert_eq!(priced.status, SimplexStatus::Optimal);
                assert!((priced.objective - sign).abs() < 1e-10);
                assert!(
                    check_solution(s.model(), &priced.x, &priced.y)
                        .unwrap()
                        .acceptable(1e-9)
                );
            }
            assert!(
                s.try_push(
                    &[f64::NAN, 0.],
                    &[sign],
                    None,
                    start,
                    end,
                    SolvePurpose::Crossover
                )
                .is_none()
            );
            assert!(
                s.try_push(
                    &[0.5, 0.5],
                    &[sign],
                    None,
                    start,
                    start,
                    SolvePurpose::Crossover
                )
                .is_none()
            );
            assert_eq!(s.solve(SimplexConfig::default()).iterations, 0);
        }
    }

    #[test]
    fn rejected_crossover_cleanup_restores_the_previous_factor() {
        let mut s = LpSession::new(model());
        let optimal = s.solve(SimplexConfig::default());
        let old = optimal.basis.basic_vars.clone();
        let solver = DualSimplexSolver::with_defaults();
        let basis = crate::crash::slack_basis(&s.data);
        let lu = solver.factorize_basis(&s.data, &basis).unwrap();
        // Both structural variables together can supply at most six.
        s.set_row_bounds(0, 7., f64::INFINITY);
        let end = Instant::now() + std::time::Duration::from_secs(2);
        assert!(
            s.certify_push(&solver, basis, lu, end, SolvePurpose::Crossover)
                .is_none()
        );
        assert_eq!(s.state.as_ref().unwrap().0.basic_vars, old);
        s.set_row_bounds(0, 1., f64::INFINITY);
        let again = s.solve(SimplexConfig::default());
        assert_eq!(again.status, SimplexStatus::Optimal);
        assert_eq!(again.iterations, 0);
        assert_eq!(again.objective, optimal.objective);
    }

    #[test]
    fn wide_candidate_set_still_certifies_on_the_original_face() {
        let mut lp = LpSession::new(model());
        let x = [1.0002, 0.];
        let y = [4.];
        let start = Instant::now();
        let end = start + std::time::Duration::from_secs(2);
        let count = |tol| {
            crate::crossover::identify(
                &lp.data,
                &x,
                &y,
                None,
                end,
                crate::crossover::Attempt::standard(tol),
            )
            .unwrap()
            .1
        };
        assert_eq!(count(1e-7), 0);
        assert_eq!(count(1e-3), 1);
        assert!(!check_solution(lp.model(), &x, &y).unwrap().acceptable(1e-7));
        let (_, result) = lp
            .try_push(&x, &y, None, start, end, SolvePurpose::Crossover)
            .unwrap();
        assert_eq!(result.x, [1., 0.]);
        assert_eq!(result.objective, 4.);
        assert_eq!(result.status, SimplexStatus::Optimal);
    }

    #[test]
    fn dual_and_primal_push_handle_blocking_bounds() {
        let mut p = model();
        p.cost = vec![2., 1.];
        let mut s = LpSession::new(p);
        let start = Instant::now();
        let end = start + std::time::Duration::from_secs(2);
        let (_, r) = s
            .try_push(&[1., 0.], &[0.], None, start, end, SolvePurpose::Crossover)
            .unwrap();
        assert_eq!(r.timing.dual_pushes, 1);
        assert_eq!(r.x, [0., 1.]);
        let mut p = model();
        // The lower reduced cost makes y the initial basic column
        // despite its smaller distance to a bound. Its upper bound
        // must block the push of x toward zero.
        p.cost = vec![1. + 1e-12, 1.];
        p.col_upper = vec![1.5, 0.75];
        let mut s = LpSession::new(p);
        let (_, r) = s
            .try_push(
                &[0.5, 0.5],
                &[1.],
                None,
                start,
                end,
                SolvePurpose::Crossover,
            )
            .unwrap();
        assert_eq!(r.timing.primal_pushes, 1);
        assert!(r.x.contains(&0.75));
        assert!(
            check_solution(s.model(), &r.x, &r.y)
                .unwrap()
                .acceptable(1e-9)
        );
    }
    #[test]
    fn infeasible_child_keeps_factors_but_never_reuses_its_certificate() {
        let mut s = LpSession::new(model());
        assert_eq!(
            s.solve(SimplexConfig::default()).status,
            SimplexStatus::Optimal
        );
        s.set_col_bounds(0, 0., 0.);
        s.set_col_bounds(1, 0., 0.);
        let child = s.solve(SimplexConfig::default());
        assert_eq!(child.status, SimplexStatus::Infeasible);
        assert!(s.has_basis());
        assert!(child.y[0] > 0.);
        s.set_col_bounds(1, 0., 4.);
        let r = s.solve(SimplexConfig::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 7.).abs() < 1e-8);
        assert!(
            check_solution(s.model(), &r.x, &r.y)
                .unwrap()
                .acceptable(1e-7)
        );
    }

    #[test]
    fn matrix_reuse_restores_original_vectors_on_interruption_and_cost_edits() {
        for sense in [ObjSense::Maximize, ObjSense::Minimize] {
            let mut p = model();
            p.sense = sense;
            p.offset = 7.;
            let mut s = LpSession::new(p);
            for k in 0..20 {
                s.set_cost(0, if k % 2 == 0 { -4. } else { 4. });
                s.set_row_bounds(0, 1. + (k % 3) as f64, 4.);
                s.set_col_bounds(1, 0., 3.);
                if k % 3 == 1 {
                    let _ = s.solve(SimplexConfig {
                        time_limit: 0.,
                        ..Default::default()
                    });
                }
                let r = s.solve(SimplexConfig::default());
                let expected = LpSession::new(s.model().clone());
                assert_eq!(s.data.lower, expected.data.lower);
                assert_eq!(s.data.upper, expected.data.upper);
                assert_eq!(s.data.cost, expected.data.cost);
                assert_eq!(r.status, SimplexStatus::Optimal);
                assert!(
                    check_solution(s.model(), &r.x, &r.y)
                        .unwrap()
                        .acceptable(1e-7)
                );
            }
        }
    }

    #[test]
    fn invalid_second_point_preserves_the_cold_fallback() {
        for hint in [vec![0.], vec![f64::NAN, 0.]] {
            let mut lp = LpSession::new(model());
            let mut called = false;
            let (_, result) = lp.crossover_with_retry(&[], &[], None, 2., |_, seconds| {
                called = true;
                assert!(seconds > 0. && seconds <= 0.25);
                Some((hint, vec![1.]))
            });
            assert!(called && lp.has_basis());
            assert_eq!(result.status, SimplexStatus::Optimal);
            assert!(
                check_solution(lp.model(), &result.x, &result.y)
                    .unwrap()
                    .acceptable(1e-8)
            );
        }
        let mut lp = LpSession::new(model());
        lp.crossover_with_retry(&[], &[], None, 0., |_, _| panic!("retry after timeout"));
    }

    #[test]
    fn crossover_attempt_checks_solution_and_respects_zero_budget() {
        let mut s = LpSession::new(model());
        let (_, r) = s.crossover(&[1., 0.], &[4.], 1.);
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!(s.has_basis());
        assert!(
            check_solution(s.model(), &r.x, &r.y)
                .unwrap()
                .acceptable(1e-7)
        );
        let mut cold = LpSession::new(model());
        let (_, r) = cold.crossover(&[1., 0.], &[4.], 0.);
        assert_eq!(r.status, SimplexStatus::TimeLimit);
    }

    #[test]
    fn seed_without_singletons_has_a_reusable_basis() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n E a\n E b\nCOLUMNS\n x obj 1 a 1\n x b 1\n y a 1 b 2\nRHS\n rhs a 3 b 4\nENDATA\n").unwrap());
        let mut s = LpSession::new(p);
        assert_eq!(s.seed_point(&[2., 1.], &[2., -1.]), 1);
        let r = s.solve(Default::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!(s.has_basis());
        assert!((r.objective - 2.).abs() < 1e-7);
        assert!(
            check_solution(s.model(), &r.x, &r.y)
                .unwrap()
                .acceptable(1e-7)
        );
    }

    #[test]
    fn honors_original_units_and_reuses_only_valid_bases() {
        let mut s = LpSession::new(model());
        for (k, (d, c, cap, objective)) in [
            (1., 4., 2., 4.),
            (1.5, 4., 2., 6.),
            (1.5, 8., 2., 10.5),
            (3., 4., 1., 18.),
        ]
        .into_iter()
        .enumerate()
        {
            s.set_row_bounds(0, d, f64::INFINITY);
            s.set_col_bounds(0, 0., cap);
            s.set_cost(0, c);
            let r = s.solve(SimplexConfig::default());
            assert_eq!(r.status, SimplexStatus::Optimal, "{k}");
            assert!((r.objective - objective).abs() < 1e-7);
            assert!(
                check_solution(s.model(), &r.x, &r.y)
                    .unwrap()
                    .acceptable(1e-7)
            );
            if k == 1 {
                assert_eq!(s.basis_hits, 1);
            }
        }
        assert!(s.repairs > 0);
    }
    #[test]
    fn wrong_multipliers_and_bad_primal_are_rejected() {
        let p = model();
        assert!(
            check_solution(&p, &[1., 0.], &[4.])
                .unwrap()
                .acceptable(1e-7)
        );
        assert!(
            !check_solution(&p, &[1., 0.], &[1.])
                .unwrap()
                .acceptable(1e-7)
        );
        assert!(
            !check_solution(&p, &[0., 0.], &[4.])
                .unwrap()
                .acceptable(1e-7)
        );
        assert!(check_solution(&p, &[f64::NAN, 0.], &[4.]).is_none());
    }
    #[test]
    fn zero_rows_maximize_and_offset() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME box\nOBJSENSE\n MAX\nROWS\n N obj\nCOLUMNS\n x obj 8\nBOUNDS\n LO b x 2\n UP b x 7\nENDATA\n").unwrap());
        p.offset = 3.;
        let r = DualSimplexSolver::with_defaults().solve_lp(&p);
        assert_eq!(r.objective, 59.);
        assert_eq!(r.x, vec![7.]);
    }

    #[test]
    fn sparse_start_and_appended_rows_repair_without_mutating_parent() {
        let mut parent = LpSession::new(model());
        assert_eq!(parent.seed_point(&[1., 0.], &[4.]), 1);
        assert_eq!(
            parent.solve(Default::default()).status,
            SimplexStatus::Optimal
        );
        let mut child = parent.snapshot();
        let rows = xepa_core::CscMatrix::from_coo(&[0, 1], &[1, 0], &[1., 1.], 2, 2);
        child.append_rows(&rows, &[0.5, 0.], &[3., 2.]);
        let r = child.solve(Default::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 5.5).abs() < 1e-7);
        assert_eq!(parent.model().num_rows, 1);
        assert!((parent.solve(Default::default()).objective - 4.).abs() < 1e-7);
    }

    #[test]
    fn external_row_sign_and_rejection() {
        use VarStatus::*;
        let mut s = LpSession::new(model());
        assert!(!s.import_basis(&[Basic, Basic], &[AtLower]));
        assert!(s.import_basis(&[Basic, AtLower], &[AtLower]));
        let r = s.solve(Default::default());
        assert_eq!(s.basis_hits, 1);
        assert!((r.objective - 4.).abs() < 1e-7);
        assert!((r.y[0] - 4.).abs() < 1e-7);
    }

    #[test]
    fn repeated_security_rows_stay_sparse_until_export() {
        let mut lp = LpSession::new(model());
        assert_eq!(lp.solve(Default::default()).objective, 4.);
        let old = lp.checkpoint().unwrap();
        let row = xepa_core::CscMatrix::from_coo(&[0], &[0], &[1.], 1, 2);
        for i in 0..128 {
            lp.append_rows(&row, &[0.], &[1. + i as f64]);
            let r = lp.solve(Default::default());
            assert_eq!(r.status, SimplexStatus::Optimal);
            assert_eq!(r.iterations, 0);
            assert_eq!(r.objective, 4.);
            assert!(lp.prices(&r.x, &r.y).unwrap().0.acceptable(1e-9));
            assert!(lp.frozen.get().is_none());
        }
        assert!(!lp.restore(&old));
        let mut activity = [0.; 129];
        lp.view().matvec(&[1., 2.], &mut activity);
        assert_eq!(activity[0], 3.);
        assert_eq!(activity[1..], [1.; 128]);
        assert!(lp.frozen.get().is_none());
        assert_eq!(lp.model().a_matrix.nnz(), 130);
        lp.set_row_bounds(1, 0., 1.);
        lp.set_col_bounds(0, lp.problem.col_lower[0], lp.problem.col_upper[0]);
        lp.set_cost(0, lp.problem.cost[0]);
        assert!(lp.frozen.get().is_some());
        let storage = lp.model().a_matrix.values.as_ptr();
        lp.set_row_bounds(1, 0., 0.5);
        assert_eq!(lp.model().a_matrix.values.as_ptr(), storage);
        let r = lp.solve(Default::default());
        assert_eq!(r.objective, 5.5);
        assert_eq!(lp.model().a_matrix.values.as_ptr(), storage);
        assert_eq!(lp.model().row_upper[1], 0.5);
        lp.set_cost(0, 3.);
        assert_eq!(lp.model().cost[0], 3.);
        lp.append_rows(&row, &[0.], &[0.25]);
        let mut fork = lp.snapshot();
        assert_eq!(fork.solve(Default::default()).objective, 6.);
        fork.remove_rows(&[1, 129]);
        assert_eq!(fork.solve(Default::default()).objective, 3.);
        assert_eq!(lp.solve(Default::default()).objective, 6.);
        assert_eq!(lp.shape(), (130, 2));
    }

    #[test]
    fn branch_bounds_do_not_repack_pending_rows() {
        let mut lp = LpSession::new(model());
        let row = xepa_core::CscMatrix::from_coo(&[0], &[0], &[1.], 1, 2);
        lp.append_rows(&row, &[0.], &[3.]);
        assert!(lp.restrict_col(0, 0., 1.));
        assert!(!lp.restrict_col(0, 2., 3.));
        assert!(lp.frozen.get().is_none());
        let mut activity = [0.; 2];
        lp.view().matvec(&[1., 2.], &mut activity);
        assert_eq!(activity, [3., 1.]);
        assert_eq!(lp.view().col_upper()[0], 1.);
        assert!(lp.frozen.get().is_none());
        let storage = lp.model().a_matrix.values.as_ptr();
        assert_eq!(lp.model().col_upper[0], 1.);
        lp.set_cost(0, 2.);
        lp.set_col_bounds(0, 0., 0.5);
        assert_eq!(lp.model().cost[0], 2.);
        assert_eq!(lp.model().col_upper[0], 0.5);
        assert_eq!(lp.model().a_matrix.values.as_ptr(), storage);
        lp.remove_rows(&[1]);
        assert!(lp.restrict_col(0, 0., 0.25));
        assert!(lp.frozen.get().is_none());
        assert_eq!(lp.model().a_matrix.nnz(), 2);
    }

    #[test]
    fn slack_extension_rechecked_after_edits() {
        let mut s = LpSession::new(model());
        assert_eq!(s.solve(Default::default()).status, SimplexStatus::Optimal);
        let a = xepa_core::CscMatrix::from_coo(&[0], &[1], &[1.], 1, 2);
        s.append_rows(&a, &[0.], &[1.]);
        assert_eq!(s.solve(Default::default()).iterations, 0);
        assert!(s.extended.is_some());
        s.set_row_bounds(1, 0.75, 1.);
        let r = s.solve(Default::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 6.25).abs() < 1e-7);
    }

    #[test]
    fn generated_rows_lift_permuted_slacks_and_allow_reoptimization() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME warm\nROWS\n N cost\n L limit\n G demand\n L slack\nCOLUMNS\n x cost 1 limit 1\n x demand 1\n y cost 3 demand 1\n y slack 1\nRHS\n r demand 4 limit 2\n r slack 7\nENDATA\n").unwrap());
        let mut s = LpSession::new(p);
        let mut it = 0;
        let r = s.generate_rows(Default::default(), &mut it).unwrap();
        assert_eq!(r.iterations, it);
        assert_eq!(r.basis.basic_vars.len(), 3);
        assert_eq!(r.y[2], 0.);
        assert!(
            s.has_basis()
                && check_solution(s.model(), &r.x, &r.y)
                    .unwrap()
                    .acceptable(1e-8)
        );
        assert!((r.objective - 8.).abs() < 1e-8);
        s.set_row_bounds(0, f64::NEG_INFINITY, 1.);
        let next = s.solve_with_row_generation(Default::default());
        assert_eq!(next.status, SimplexStatus::Optimal);
        assert!((next.objective - 10.).abs() < 1e-8);
    }

    #[test]
    fn unbounded_subset_and_zero_time_do_not_certify_the_full_lp() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME limited\nROWS\n N cost\n L cap\n G need\nCOLUMNS\n x cost -1 cap 1\n x need 1\nRHS\n r cap 6 need 1\nENDATA\n").unwrap());
        let mut s = LpSession::new(p);
        let r = s.solve_with_row_generation(SimplexConfig {
            time_limit: 0.,
            ..Default::default()
        });
        assert_eq!(r.status, SimplexStatus::TimeLimit);
        assert_eq!(r.iterations, 0);
        assert!(r.timing.factorization.is_zero());
        assert!(s.generate_rows(Default::default(), &mut 0).is_none());
        let r = s.solve_with_row_generation(Default::default());
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective + 6.).abs() < 1e-7);
    }
}

#[derive(Clone)]
pub struct BasisCheckpoint(
    std::sync::Arc<crate::data::SimplexMatrix>,
    (SimplexBasis, SparseLU),
);

/// A cold checkpoint stores 21 three-bit statuses per word. The row
/// order of the new basis is immaterial because we refactor on restore.
pub struct PackedBasis {
    matrix: std::sync::Weak<crate::data::SimplexMatrix>,
    words: Box<[u64]>,
}

impl BasisCheckpoint {
    pub fn matches(&self, lp: &LpSession) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &lp.data.matrix)
    }

    pub fn packed_bytes(&self) -> usize {
        self.1.0.var_status.len().div_ceil(21) * size_of::<u64>()
    }

    pub fn pack(&self) -> PackedBasis {
        let words = self
            .1
            .0
            .var_status
            .chunks(21)
            .map(|chunk| {
                chunk.iter().rev().fold(0_u64, |word, status| {
                    (word << 3)
                        | match status {
                            VarStatus::AtLower => 0,
                            VarStatus::AtUpper => 1,
                            VarStatus::Fixed => 2,
                            VarStatus::FreeNonbasic => 3,
                            VarStatus::Basic => 4,
                        }
                })
            })
            .collect();
        PackedBasis {
            matrix: std::sync::Arc::downgrade(&self.0),
            words,
        }
    }
}

/// An authenticated row edit between sparse matrix generations. Only
/// weak references are retained, so a history never pins an old matrix.
pub struct RowEdit {
    before: std::sync::Weak<crate::data::SimplexMatrix>,
    after: std::sync::Weak<crate::data::SimplexMatrix>,
    rows: usize,
    removed: Box<[usize]>,
    added: usize,
}

impl RowEdit {
    pub fn matches(&self, lp: &LpSession) -> bool {
        self.after
            .ptr_eq(&std::sync::Arc::downgrade(&lp.data.matrix))
    }
}

impl LpSession {
    /// Retire sorted rows, then extend by the supplied block. Return the
    /// lineage needed to migrate sibling statuses on demand.
    pub fn edit_rows(
        &mut self,
        removed: &[usize],
        block: &xepa_core::CscMatrix,
        lower: &[f64],
        upper: &[f64],
    ) -> RowEdit {
        let rows = self.data.num_rows;
        let before = std::sync::Arc::downgrade(&self.data.matrix);
        self.remove_rows(removed);
        self.append_rows(block, lower, upper);
        RowEdit {
            before,
            after: std::sync::Arc::downgrade(&self.data.matrix),
            rows,
            removed: removed.into(),
            added: block.nrows,
        }
    }

    /// Only structural columns and surviving slacks keep old statuses.
    /// New rows have basic slacks. A removed nonbasic slack leaves the
    /// wrong basic count and is rejected before numerical factorization.
    pub fn restore_after_edits(&mut self, packed: &PackedBasis, edits: &[RowEdit]) -> bool {
        let current = std::sync::Arc::downgrade(&self.data.matrix);
        if packed.matrix.ptr_eq(&current) {
            return self.restore_packed(packed);
        }
        let Some(start) = edits.iter().position(|e| e.before.ptr_eq(&packed.matrix)) else {
            return false;
        };
        let mut source = &packed.matrix;
        let n = self.data.num_cols;
        let mut rows: Vec<_> = (n..n + edits[start].rows).map(Some).collect();
        for edit in &edits[start..] {
            if !edit.before.ptr_eq(source) || rows.len() != edit.rows {
                return false;
            }
            if !edit.removed.is_empty() {
                let mut removed = edit.removed.iter().copied().peekable();
                let mut i = 0;
                rows.retain(|_| {
                    let keep = removed.next_if_eq(&i).is_none();
                    i += 1;
                    keep
                });
            }
            rows.resize(rows.len() + edit.added, None);
            source = &edit.after;
        }
        if !source.ptr_eq(&current) || rows.len() != self.data.num_rows {
            return false;
        }
        self.install_packed(packed, |j| if j < n { Some(j) } else { rows[j - n] })
    }
}

impl LpSession {
    /// Rebuild factors atomically. A stale or singular checkpoint is
    /// a cache miss and must leave the active session untouched.
    pub fn restore_packed(&mut self, packed: &PackedBasis) -> bool {
        if !packed
            .matrix
            .ptr_eq(&std::sync::Arc::downgrade(&self.data.matrix))
        {
            return false;
        }
        self.install_packed(packed, Some)
    }

    fn install_packed(
        &mut self,
        packed: &PackedBasis,
        source: impl Fn(usize) -> Option<usize>,
    ) -> bool {
        let mut basis = SimplexBasis::new(self.data.num_total, self.data.num_rows);
        for (j, status) in basis.var_status.iter_mut().enumerate() {
            let code = source(j).map_or(4, |old| (packed.words[old / 21] >> (3 * (old % 21))) & 7);
            *status = match code {
                0 => VarStatus::AtLower,
                1 => VarStatus::AtUpper,
                2 => VarStatus::Fixed,
                3 => VarStatus::FreeNonbasic,
                4 => {
                    basis.basic_index[j] = basis.basic_vars.len();
                    basis.basic_vars.push(j);
                    VarStatus::Basic
                }
                _ => return false,
            };
        }
        if basis.basic_vars.len() != self.data.num_rows {
            return false;
        }
        let solver = DualSimplexSolver::new(SimplexConfig::default());
        let Some(lu) = solver.factorize_basis(&self.data, &basis) else {
            return false;
        };
        self.extended = None;
        self.state = Some((basis, lu));
        true
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;
    fn session() -> LpSession {
        LpSession::new(LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N cost\n G r\nCOLUMNS\n x cost 1 r 1\n y cost 2 r 1\nRHS\n b r 1\nENDATA\n").unwrap()))
    }
    #[test]
    fn probe_and_checkpoint_isolation() {
        let mut lp = session();
        let r = lp.solve(Default::default());
        assert_eq!(r.objective, 1.);
        let c = lp.checkpoint().unwrap();
        let child = lp.snapshot();
        assert!(std::sync::Arc::ptr_eq(&lp.data.matrix, &child.data.matrix));
        for j in [0, 1, 0, 1] {
            let trial = lp.probe(&[(j, 0., 0.)], Default::default()).unwrap();
            assert_eq!(trial.objective, if j == 0 { 2. } else { 1. });
        }
        assert!(!session().restore(&c));
        assert!(lp.restore(&c));
        assert_eq!(lp.solve(Default::default()).objective, 1.);
    }
}
#[cfg(test)]
mod retirement_tests {
    use super::*;
    #[test]
    fn delete_binding_and_basic_rows() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N cost\n G a\n G b\n G c\nCOLUMNS\n x cost 1 a 1\n x b 1 c 1\nRHS\n r a 1 b 2\n r c 3\nENDATA\n").unwrap());
        let mut lp = LpSession::new(p);
        assert_eq!(lp.solve(Default::default()).objective, 3.);
        let c = lp.checkpoint().unwrap();
        let mut partial = lp.snapshot();
        partial.problem.row_names = vec!["cut_0".into()];
        partial.remove_rows(&[0, 2]);
        assert!(partial.model().row_names.is_empty());
        assert_eq!(partial.solve(Default::default()).objective, 2.);
        lp.remove_rows(&[0, 2]);
        assert!(lp.has_basis() && !lp.restore(&c));
        assert_eq!(lp.solve(Default::default()).objective, 2.);
    }
}
