//! Native optimization sessions. Objective values and prices always use the
//! caller's coordinates. A MIP result never masquerades as an LP pricing result.
use std::time::{Duration, Instant};
pub use xepa_core::model::{
    CommitmentHint, CommitmentRole, Domain, Indicator, Model, SosKind, SparseHessian,
    SpecialOrderedSet, StructureHints,
};
pub use xepa_core::{CscMatrix, Integrality, LpProblem as XepaModel, ObjSense};
use xepa_mip::{MipConfig, MipSolver, MipStatus};
pub use xepa_simplex::VarStatus;
use xepa_simplex::{
    SimplexConfig, SimplexStatus,
    session::{LpSession, check_solution},
};

mod conic;
pub use conic::solve_conic;
mod face;
mod ffi;
#[doc(hidden)]
pub mod grouped;
mod mip_session;
mod pricing;
mod reload;
pub use face::crossover_from_barrier;
pub use mip_session::{LinearRow, XepaCallback, XepaMipSession};
pub use xepa_mip::{CallbackAction, DomainPlugin, DomainProposal, MipProgressEvent};
pub mod quadratic;

#[derive(Clone, Copy, Debug)]
pub struct XepaOptions {
    pub seconds: f64,
    pub tolerance: f64,
    pub gap: f64,
    pub threads: usize,
    pub barrier: bool,
    /// When `false` and `barrier == true`, return a verified interior-point
    /// primal+dual solution directly without running simplex crossover.
    pub require_basis: bool,
}
impl Default for XepaOptions {
    fn default() -> Self {
        Self {
            seconds: 3600.,
            tolerance: 1e-8,
            gap: 1e-4,
            threads: 1,
            barrier: false,
            require_basis: true,
        }
    }
}
impl XepaOptions {
    fn validate(self) -> Result<(), String> {
        if !(0.0..=1e10).contains(&self.seconds)
            || !(1e-12..=1e-4).contains(&self.tolerance)
            || !self.gap.is_finite()
            || self.gap < 0.
            || !(1..=256).contains(&self.threads)
        {
            return Err("invalid time, tolerance, gap or thread count".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    Optimal = 0,
    Feasible = 1,
    Infeasible = 2,
    Unbounded = 3,
    Limit = 4,
    Unresolved = 5,
}

#[derive(Debug, Clone)]
pub struct XepaSolution {
    pub status: Status,
    pub x: Vec<f64>,
    pub row_dual: Vec<f64>,
    pub col_dual: Vec<f64>,
    pub basis: Option<(Vec<VarStatus>, Vec<VarStatus>)>,
    pub objective: f64,
    pub bound: f64,
    pub iterations: usize,
    pub nodes: usize,
}
impl XepaSolution {
    fn empty(status: Status) -> Self {
        Self {
            status,
            x: vec![],
            row_dual: vec![],
            col_dual: vec![],
            basis: None,
            objective: f64::NAN,
            bound: f64::NAN,
            iterations: 0,
            nodes: 0,
        }
    }
}

pub struct XepaLpSession(LpSession);
impl XepaLpSession {
    pub fn new(model: XepaModel) -> Result<Self, String> {
        model.validate()?;
        if model.is_mip() {
            return Err("LP session requires continuous columns".into());
        }
        Ok(Self(LpSession::new(model)))
    }
    pub fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }
    pub fn model(&self) -> &XepaModel {
        self.0.model()
    }
    /// Export the retained warm start in original column and row order.
    pub fn basis(&self) -> Option<(Vec<VarStatus>, Vec<VarStatus>)> {
        self.0.export_basis()
    }
    /// Stable v1 codes shared by C and Python. These do not depend on
    /// the discriminants of the Rust enum.
    pub fn basis_codes(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        let encode = |status| match status {
            VarStatus::Basic => 0,
            VarStatus::AtLower => 1,
            VarStatus::AtUpper => 2,
            VarStatus::Fixed => 3,
            VarStatus::FreeNonbasic => 4,
        };
        let (cols, rows) = self.basis()?;
        Some((
            cols.into_iter().map(encode).collect(),
            rows.into_iter().map(encode).collect(),
        ))
    }
    /// Reject a malformed or singular external basis before replacing the current one.
    pub fn set_basis_codes(&mut self, cols: &[u8], rows: &[u8]) -> Result<(), String> {
        if self.shape() != (rows.len(), cols.len()) {
            return Err("basis dimensions do not match the LP".into());
        }
        let decode = |codes: &[u8]| -> Result<Vec<_>, String> {
            codes
                .iter()
                .map(|code| match code {
                    0 => Ok(VarStatus::Basic),
                    1 => Ok(VarStatus::AtLower),
                    2 => Ok(VarStatus::AtUpper),
                    3 => Ok(VarStatus::Fixed),
                    4 => Ok(VarStatus::FreeNonbasic),
                    _ => Err(format!("unknown basis code {code}")),
                })
                .collect()
        };
        if !self.set_basis(&decode(cols)?, &decode(rows)?) {
            return Err("incompatible or singular LP basis".into());
        }
        Ok(())
    }
    pub fn set_basis(&mut self, cols: &[VarStatus], rows: &[VarStatus]) -> bool {
        self.0.import_basis(cols, rows)
    }
    pub fn change_bounds(&mut self, j: usize, lo: f64, hi: f64) -> Result<(), String> {
        if j >= self.shape().1 || !(lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY) {
            return Err("invalid column bound".into());
        }
        self.0.set_col_bounds(j, lo, hi);
        Ok(())
    }
    pub fn change_row_bounds(&mut self, i: usize, lo: f64, hi: f64) -> Result<(), String> {
        if i >= self.shape().0 || !(lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY) {
            return Err("invalid row bounds".into());
        }
        self.0.set_row_bounds(i, lo, hi);
        Ok(())
    }

    /// Drop strictly increasing current row IDs and renumber the survivors.
    pub fn remove_rows(&mut self, rows: &[usize]) -> Result<(), String> {
        if rows.last().is_some_and(|&i| i >= self.shape().0)
            || rows.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("expected strictly increasing in-range row IDs".into());
        }
        self.0.remove_rows(rows);
        Ok(())
    }

    pub fn change_cost(&mut self, j: usize, v: f64) -> Result<(), String> {
        if j >= self.shape().1 || !v.is_finite() {
            return Err("invalid objective edit".into());
        }
        self.0.set_cost(j, v);
        Ok(())
    }
    pub fn add_rows(&mut self, a: &CscMatrix, lo: &[f64], hi: &[f64]) -> Result<(), String> {
        if a.ncols != self.shape().1
            || a.nrows != lo.len()
            || lo.len() != hi.len()
            || lo
                .iter()
                .zip(hi)
                .any(|(&l, &h)| !(l <= h && l < f64::INFINITY && h > f64::NEG_INFINITY))
            || self.shape().0.saturating_add(a.nrows) > u32::MAX as usize
            || !valid_matrix(a)
        {
            return Err("invalid appended rows".into());
        }
        self.0.append_rows(a, lo, hi);
        Ok(())
    }

    fn checked_crossover(
        &self,
        mut candidate: xepa_simplex::SimplexResult,
        tolerance: f64,
    ) -> Option<xepa_simplex::SimplexResult> {
        (candidate.status == SimplexStatus::Optimal
            && (check_solution(self.model(), &candidate.x, &candidate.y)
                .is_some_and(|r| r.acceptable(tolerance))
                || self.0.refine_prices(&mut candidate, tolerance).is_some()))
        .then_some(candidate)
    }

    // Reuse the first barrier point on a smaller matrix before paying
    // for another factorization sequence. The map supplies hints only.
    fn cross_subproblem(
        &mut self,
        point: &mut pricing::Point,
        end: Instant,
    ) -> Option<xepa_simplex::SimplexResult> {
        let pricing::ReducedPoint { ps, x, y } = *point.reduction.take()?;
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            return None;
        }
        let reduced = {
            let mut sub = LpSession::new(ps.reduced.clone());
            sub.try_crossover(&x, &y, end)?.1
        };
        self.0.lift_crossover(&ps, &reduced, end)
    }

    fn cross_reduced(
        &mut self,
        o: XepaOptions,
        deadline: Instant,
    ) -> Option<xepa_simplex::SimplexResult> {
        let began = Instant::now();
        let generate = |p: &XepaModel, retry| {
            xepa_core::execution::run(o.threads, || pricing::point(p, deadline, retry))
                .ok()
                .flatten()
        };
        let mut point = generate(self.model(), false)?;
        let elapsed = began.elapsed();
        if point.reduction.is_some()
            && std::env::var("XEPA_PRICING_REDUCED_FIRST").as_deref() != Ok("0")
        {
            let now = Instant::now();
            let trial = elapsed.min(deadline.checked_duration_since(now)? / 4);
            let lifted = self
                .cross_subproblem(&mut point, now + trial)
                .and_then(|r| self.checked_crossover(r, o.tolerance));
            if std::env::var("XEPA_IPM_PROFILE").as_deref() == Ok("1") {
                eprintln!(
                    "Reduced crossover accepted={} elapsed={:.3}s",
                    lifted.is_some(),
                    now.elapsed().as_secs_f64()
                );
            }
            if lifted.is_some() {
                return lifted;
            }
        }
        let left = deadline.checked_duration_since(Instant::now())?;
        // Only reserve another solve when enough time remains to repeat
        // the barrier and cross its point. Never reset the parent deadline.
        let candidate = if point.can_rescale && left > elapsed.saturating_mul(3) {
            let cutoff = Instant::now()
                .checked_add(elapsed.saturating_mul(2))?
                .min(deadline);
            match self.0.try_crossover(&point.x, &point.y, cutoff) {
                Some((_, result)) => result,
                None => {
                    if xepa_core::execution::cancelled() || Instant::now() >= deadline {
                        return None;
                    }
                    let now = Instant::now();
                    let left = deadline.checked_duration_since(now)?;
                    let window = elapsed.min(left / 4);
                    if let Some(r) = self.cross_subproblem(&mut point, now + window)
                        && let Some(checked) = self.checked_crossover(r, o.tolerance)
                    {
                        return Some(checked);
                    }
                    let next = generate(self.model(), true).unwrap_or(point);
                    let left = deadline.checked_duration_since(Instant::now())?;
                    self.0.crossover(&next.x, &next.y, left.as_secs_f64()).1
                }
            }
        } else {
            drop(point.reduction);
            self.0.crossover(&point.x, &point.y, left.as_secs_f64()).1
        };
        self.checked_crossover(candidate, o.tolerance)
    }

    // Only after the boxed point failed to yield a basis. Use the
    // remaining budget to try a different scaling and set of prices.
    fn alternate_point(
        &mut self,
        options: XepaOptions,
        remaining: f64,
    ) -> Option<xepa_simplex::SimplexResult> {
        let window = Duration::from_secs_f64((remaining * 0.2).min(1.));
        let end = Instant::now().checked_add(window)?;
        let point =
            xepa_core::execution::run(options.threads, || pricing::point(self.model(), end, false))
                .ok()??;
        let (_, r) = self.0.try_crossover(&point.x, &point.y, end)?;
        self.checked_crossover(r, options.tolerance)
    }

    pub fn solve(&mut self, o: XepaOptions) -> Result<XepaSolution, String> {
        o.validate()?;
        let start = Instant::now();
        if o.seconds == 0. {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        let deadline = start
            .checked_add(Duration::from_secs_f64(o.seconds))
            .ok_or("LP deadline out of range")?;
        let mut crossed = None;
        // Preserve warm factors. Only the first cold barrier request
        // needs to look for interchangeable columns and rows.
        if o.barrier
            && !self.0.has_basis()
            && grouped::eligible(self.model())
            && let Some(point) = xepa_core::execution::run(o.threads, || {
                grouped::solve(self.model(), deadline, o.require_basis, true, |_, _, _| {
                    None
                })
            })
            .ok()
            .flatten()
        {
            if o.require_basis {
                if let Some((_, mut result)) = point.crossover(&mut self.0, deadline, o.tolerance) {
                    result.iterations += point.iterations;
                    crossed = Some(result);
                }
            } else if let Some((metrics, col_dual)) = self.0.prices(&point.x, &point.prices)
                && metrics.acceptable(o.tolerance)
            {
                return Ok(XepaSolution {
                    status: Status::Optimal,
                    x: point.x,
                    row_dual: point.prices,
                    col_dual,
                    basis: None,
                    objective: metrics.objective,
                    bound: metrics.objective,
                    iterations: point.iterations,
                    nodes: 0,
                });
            }
        }
        if Instant::now() >= deadline || xepa_core::execution::cancelled() {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        if o.barrier && !o.require_basis && !self.0.has_basis() {
            // Direct interior-point solve (no simplex crossover): presolve only
            // when it achieves a meaningful reduction (>= 10%), solve with
            // multi-threaded BoxedIpmSolver, postsolve primal+dual, and return
            // directly once original-space KKT residuals are verified.
            let p = self.model();
            let direct = xepa_core::execution::run(o.threads, || {
                let settings = || {
                    let left = deadline.checked_duration_since(Instant::now())?;
                    (!xepa_core::execution::cancelled()).then(|| xepa_ipm::IPMSettings {
                        time_limit_secs: (o.seconds * 0.85).min(left.as_secs_f64()),
                        max_iterations: 220,
                        tolerance: o.tolerance.min(1e-9),
                        ..Default::default()
                    })
                };
                if p.num_rows >= 512 && !p.is_mip() {
                    let mut presolver = xepa_presolve::Presolver::default();
                    presolver.enable_doubletons = false;
                    let deadline = start.checked_add(Duration::from_secs_f64(o.seconds * 0.15));
                    if let Some(ps) = presolver.presolve_for_crossover(p, deadline, o.threads)
                        && !ps.infeasible
                        && !ps.unbounded
                        && !ps.postsolve_stack.is_empty()
                        && ps.reduced.num_rows > 0
                        && ps.reduced.num_cols > 0
                        && (ps.reduced.num_rows * 10 <= p.num_rows * 9
                            || ps.reduced.num_cols * 10 <= p.num_cols * 9)
                    {
                        let r = xepa_ipm::BoxedIpmSolver::new(settings()?)
                            .solve_problem(&ps.reduced, xepa_core::execution::token().as_deref());
                        if !matches!(
                            r.status,
                            xepa_ipm::IPMStatus::Infeasible | xepa_ipm::IPMStatus::Unbounded
                        ) && r.x.len() == ps.reduced.num_cols
                            && r.y.len() == ps.reduced.num_rows
                        {
                            let x = ps.postsolve(&r.x);
                            let mut y = vec![0.0_f64; p.num_rows];
                            for (red_r, &orig_r) in ps.row_mapping.iter().enumerate() {
                                if orig_r < y.len() && red_r < r.y.len() {
                                    y[orig_r] = r.y[red_r];
                                }
                            }
                            let mut ok = x.len() == p.num_cols;
                            for step in ps.postsolve_stack.iter().rev() {
                                if step.restore_row_price(&mut y, p.sense).is_none() {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && y.iter().all(|v| v.is_finite()) {
                                ps.restore_singleton_prices(p, &x, &mut y);
                                return Some((x, y, r.iterations));
                            }
                        }
                    }
                }
                let acceptable_direct = |x: &[f64], y: &[f64]| {
                    check_solution(p, x, y).is_some_and(|v| {
                        let tol = o.tolerance.max(1e-7);
                        v.primal <= tol
                            && v.dual <= tol
                            && v.relative_gap <= tol
                            && v.infinite_bound_violation <= tol * 100.0
                            && v.objective.is_finite()
                    })
                };
                let r = xepa_ipm::BoxedIpmSolver::new(settings()?)
                    .solve_problem(p, xepa_core::execution::token().as_deref());
                if !matches!(
                    r.status,
                    xepa_ipm::IPMStatus::Infeasible | xepa_ipm::IPMStatus::Unbounded
                ) && r.x.len() == p.num_cols
                    && r.y.len() == p.num_rows
                    && acceptable_direct(&r.x, &r.y)
                {
                    return Some((r.x, r.y, r.iterations));
                }
                // If infeasible primal-dual stalled (e.g. free voltage angles on
                // large power grids), retry with Homogeneous Self-Dual (HSD).
                let h = xepa_ipm::BoxedIpmSolver::new(settings()?)
                    .solve_problem_homogeneous(p, xepa_core::execution::token().as_deref());
                (!matches!(
                    h.status,
                    xepa_ipm::IPMStatus::Infeasible | xepa_ipm::IPMStatus::Unbounded
                ) && h.x.len() == p.num_cols
                    && h.y.len() == p.num_rows)
                    .then_some((h.x, h.y, h.iterations))
            })
            .ok()
            .flatten();
            if let Some((x, y, iterations)) = direct {
                let chk = check_solution(p, &x, &y);
                if std::env::var("XEPA_IPM_PROFILE").as_deref() == Ok("1") {
                    eprintln!(
                        "Direct IPM check: iter={iterations} chk={chk:?} tol={}",
                        o.tolerance
                    );
                }
                if chk.is_some_and(|v| {
                    let tol = o.tolerance.max(1e-7);
                    v.primal <= tol
                        && v.dual <= tol
                        && v.relative_gap <= tol
                        && v.infinite_bound_violation <= tol * 100.0
                        && v.objective.is_finite()
                }) {
                    let mut col_dual = vec![0.0_f64; p.num_cols];
                    let objective = p.objective_at(&x);
                    for j in 0..p.num_cols {
                        let (rows, vals) = p.a_matrix.col_slice(j);
                        let mut dot = 0.0_f64;
                        for (&row, &val) in rows.iter().zip(vals.iter()) {
                            dot += val * y[row];
                        }
                        col_dual[j] = p.cost[j] - dot;
                    }
                    return Ok(XepaSolution {
                        status: Status::Optimal,
                        x,
                        row_dual: y,
                        col_dual,
                        basis: None,
                        objective,
                        bound: objective,
                        iterations,
                        nodes: 0,
                    });
                }
            }
        }
        let need_barrier = o.barrier
            && crossed.is_none()
            && !self.0.has_basis()
            && Instant::now() < deadline
            && !xepa_core::execution::cancelled();
        if need_barrier && pricing::eligible(self.model()) {
            let cutoff = start.checked_add(Duration::from_secs_f64(o.seconds * 0.7));
            crossed = cutoff
                .filter(|&end| Instant::now() < end)
                .and_then(|end| self.cross_reduced(o, end));
        } else if need_barrier {
            let p = self.model();
            let settings = xepa_ipm::IPMSettings {
                time_limit_secs: (o.seconds * 0.7).min(
                    deadline
                        .saturating_duration_since(Instant::now())
                        .as_secs_f64(),
                ),
                max_iterations: 200,
                tolerance: o.tolerance.min(1e-8),
                ..Default::default()
            };
            let point = xepa_core::execution::run(o.threads, || {
                let solver = xepa_ipm::BoxedIpmSolver::new(settings.clone().for_crossover(p));
                solver.solve_problem_for_crossover(p, xepa_core::execution::token().as_deref())
            })
            .unwrap_or_else(|_| {
                let solver = xepa_ipm::BoxedIpmSolver::new(settings.for_crossover(p));
                solver.solve_problem_for_crossover(p, xepa_core::execution::token().as_deref())
            });
            let left = o.seconds - start.elapsed().as_secs_f64();
            let usable = pricing::usable_boxed_point(p, &point);
            if left > 0. && pricing::retry_standard(p, point.status) {
                if let Some(deadline) = start
                    .checked_add(Duration::from_secs_f64(o.seconds))
                    .filter(|_| usable)
                {
                    // Stalled boxed points have no two-sided price hint.
                    // Try the existing point before paying for another IPM.
                    crossed = self
                        .0
                        .try_crossover(&point.x, &point.y, deadline)
                        .and_then(|(_, r)| self.checked_crossover(r, o.tolerance));
                }
                let remaining = o.seconds - start.elapsed().as_secs_f64();
                if crossed.is_none() && remaining > 0. && !xepa_core::execution::cancelled() {
                    crossed = self.alternate_point(o, remaining);
                }
                if crossed.is_none()
                    && usable
                    && !self.0.has_basis()
                    && start.elapsed().as_secs_f64() < o.seconds
                    && !xepa_core::execution::cancelled()
                {
                    self.0.seed_point(&point.x, &point.y);
                }
            } else if left > 0. && usable {
                // Bound multipliers distinguish degenerate faces even when the
                // final unscaled barrier point is still far from primal feasibility.
                // Only the ensuing original-model basis may establish optimality.
                let (_, candidate) = crossover_from_barrier(&mut self.0, &point.x, &point, left);
                if candidate.status == SimplexStatus::Optimal
                    && check_solution(self.model(), &candidate.x, &candidate.y)
                        .is_some_and(|v| v.acceptable(o.tolerance))
                {
                    crossed = Some(candidate);
                }
            }
        }
        let remaining = o.seconds - start.elapsed().as_secs_f64();
        if remaining <= 0. {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        let mut r = crossed.unwrap_or_else(|| {
            self.0.solve(SimplexConfig {
                time_limit: remaining,
                use_presolve: true,
                primal_tol: o.tolerance,
                dual_tol: o.tolerance,
                ..Default::default()
            })
        });
        let refined = if r.status == SimplexStatus::NumericalError
            && start.elapsed().as_secs_f64() < o.seconds
        {
            self.0.refine_prices(&mut r, o.tolerance)
        } else {
            None
        };
        if r.status != SimplexStatus::Optimal && refined.is_none() {
            let status = match r.status {
                SimplexStatus::TimeLimit | SimplexStatus::IterationLimit => Status::Limit,
                SimplexStatus::Infeasible => Status::Infeasible,
                SimplexStatus::Unbounded => Status::Unbounded,
                _ => Status::Unresolved,
            };
            return Ok(XepaSolution {
                iterations: r.iterations,
                ..XepaSolution::empty(status)
            });
        }
        let (m, n) = self.shape();
        let (metrics, col_dual) = if let Some(pair) = refined {
            pair
        } else if let Some(pair) = self
            .0
            .prices(&r.x, &r.y)
            .filter(|(v, _)| v.acceptable(o.tolerance))
        {
            pair
        } else {
            self.0
                .refine_prices(&mut r, o.tolerance)
                .ok_or("original LP residual check failed")?
        };
        let mut cols = r.basis.var_status;
        let basis = if cols.len() == n + m && r.basis.basic_vars.len() == m {
            let mut rows = cols.split_off(n);
            for status in &mut rows {
                *status = status.negated();
            }
            Some((cols, rows))
        } else {
            None
        };
        Ok(XepaSolution {
            status: Status::Optimal,
            x: r.x,
            row_dual: r.y,
            col_dual,
            basis,
            objective: metrics.objective,
            bound: metrics.objective,
            iterations: r.iterations,
            nodes: 0,
        })
    }
}

fn valid_matrix(a: &CscMatrix) -> bool {
    a.col_ptrs.len() == a.ncols.saturating_add(1)
        && a.col_ptrs.first() == Some(&0)
        && a.col_ptrs.last() == Some(&a.values.len())
        && a.col_ptrs.is_sorted()
        && a.row_indices.len() == a.values.len()
        && a.row_indices.iter().all(|&i| i < a.nrows)
        && a.values.iter().all(|v| v.is_finite())
        && !a.has_duplicate_indices()
}

pub fn solve(
    p: XepaModel,
    o: XepaOptions,
    seed: Option<&[f64]>,
    callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
) -> Result<XepaSolution, String> {
    solve_linear(p, o, seed, None, callback, false)
}

/// Use the optional `xepa-uc` domain plugin for a temporal commitment model.
/// Unsupported models (or builds without the `uc` feature) use the general solver.
pub fn solve_commitment(
    p: XepaModel,
    o: XepaOptions,
    seed: Option<&[f64]>,
    callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
) -> Result<XepaSolution, String> {
    solve_linear(p, o, seed, None, callback, true)
}

/// Solve a linear or MILP model with explicit `StructureHints` and an optional
/// `DomainPlugin` invoked before general branch-and-cut.
pub fn solve_with_plugin(
    mut p: XepaModel,
    o: XepaOptions,
    seed: Option<&[f64]>,
    hints: Option<&StructureHints>,
    plugin: &mut dyn DomainPlugin,
    callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
) -> Result<XepaSolution, String> {
    o.validate()?;
    p.intersect_binary_bounds();
    p.validate()?;
    if let Some(x) = seed
        && (x.len() != p.num_cols || x.iter().any(|v| !v.is_finite()))
    {
        return Err("malformed primal start".into());
    }
    if !p.is_mip() {
        let mut session = XepaLpSession::new(p)?;
        if let Some(x) = seed {
            let y = vec![0.; session.model().num_rows];
            session.0.seed_point(x, &y);
        }
        return session.solve(o);
    }
    let mut solver = MipSolver::with_config(p.clone(), mip_config(o));
    if let Some(x) = seed {
        solver.set_start(x.to_vec());
    }
    let r = solver.solve_with_plugin(plugin, hints, callback);
    finish_mip(&p, r)
}

fn solve_linear(
    mut p: XepaModel,
    o: XepaOptions,
    seed: Option<&[f64]>,
    hints: Option<&StructureHints>,
    callback: Option<&mut dyn FnMut(f64, f64, f64) -> bool>,
    commitment: bool,
) -> Result<XepaSolution, String> {
    o.validate()?;
    p.intersect_binary_bounds();
    p.validate()?;
    if let Some(x) = seed
        && (x.len() != p.num_cols || x.iter().any(|v| !v.is_finite()))
    {
        return Err("malformed primal start".into());
    }
    if !p.is_mip() {
        let mut session = XepaLpSession::new(p)?;
        if let Some(x) = seed {
            let y = vec![0.; session.model().num_rows];
            session.0.seed_point(x, &y);
        }
        return session.solve(o);
    }
    let mut solver = MipSolver::with_config(p.clone(), mip_config(o));
    if let Some(x) = seed {
        solver.set_start(x.to_vec());
    }
    let r = if commitment {
        #[cfg(feature = "uc")]
        {
            let mut plugin = xepa_uc::UcPlugin::new();
            solver.solve_with_plugin(&mut plugin, hints, callback)
        }
        #[cfg(not(feature = "uc"))]
        {
            let _ = hints;
            if let Some(tick) = callback {
                solver.solve_monitored(tick)
            } else {
                solver.solve()
            }
        }
    } else if let Some(tick) = callback {
        solver.solve_monitored(tick)
    } else {
        solver.solve()
    };
    finish_mip(&p, r)
}

fn mip_config(o: XepaOptions) -> MipConfig {
    MipConfig {
        node_limit: usize::MAX,
        time_limit: Duration::from_secs_f64(o.seconds),
        gap_tolerance: o.gap,
        threads: o.threads,
        ..Default::default()
    }
}

fn finish_mip(p: &XepaModel, r: xepa_mip::MipResult) -> Result<XepaSolution, String> {
    let minimize = p.sense == ObjSense::Minimize;
    let status = match r.status {
        MipStatus::Optimal => Status::Optimal,
        MipStatus::Infeasible => Status::Infeasible,
        MipStatus::Unbounded => Status::Unbounded,
        _ if r.solution.is_some() => Status::Feasible,
        MipStatus::TimeLimit | MipStatus::NodeLimit => Status::Limit,
        _ => Status::Unresolved,
    };
    let mut out = XepaSolution {
        nodes: r.stats.nodes_explored,
        bound: if minimize {
            r.lower_bound
        } else {
            r.upper_bound
        },
        ..XepaSolution::empty(status)
    };
    if let Some(s) = r.solution {
        if !xepa_mip::heuristics::is_integer_feasible(p, &s.x) {
            return Err("invalid MIP incumbent".into());
        }
        out.objective = xepa_mip::heuristics::compute_objective(p, &s.x);
        out.x = s.x;
        let sign = if minimize { 1. } else { -1. };
        if !out.objective.is_finite()
            || out.bound.is_nan()
            || sign * (out.bound - out.objective) > 1e-7 * out.objective.abs().max(1.)
        {
            return Err("invalid MIP bound".into());
        }
    } else if status == Status::Optimal {
        return Err("missing MIP incumbent".into());
    }
    Ok(out)
}

/// Solve a model in the original column order. Compiled disjunctions are
/// checked again without selectors before returning a feasible point.
pub fn solve_model(model: &Model, mut options: XepaOptions) -> Result<XepaSolution, String> {
    options.validate()?;
    let begin = Instant::now();
    let compiled = model.compile()?;
    options.seconds = (options.seconds - begin.elapsed().as_secs_f64()).max(0.);
    if options.seconds == 0. || xepa_core::execution::cancelled() {
        return Ok(XepaSolution::empty(Status::Limit));
    }
    let mut solution = if let Some(q) = compiled.quadratic {
        quadratic::solve_mixed_sparse(compiled.linear, &q, options)?
    } else {
        solve(compiled.linear, options, None, None)?
    };
    if matches!(solution.status, Status::Optimal | Status::Feasible) {
        solution.x.truncate(compiled.original_columns);
        model.check_disjunctions(&solution.x, 1e-6)?;
    }
    if !model.sos.is_empty()
        || !model.indicators.is_empty()
        || model
            .domains
            .values()
            .any(|kind| matches!(kind, Domain::SemiContinuous | Domain::SemiInteger))
    {
        solution.basis = None;
        solution.row_dual.clear();
        solution.col_dual.clear();
    }
    Ok(solution)
}
