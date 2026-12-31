//! Multi-cut Benders decomposition for bounded mixed-integer programs.
//! Integer columns form the separator. Continuous components may contain
//! arbitrary internal rows. All rows containing only integers stay in the
//! master. A failed subproblem or numerical check returns to the full MIP.
use super::*;
use rayon::prelude::*;
use xepa_core::{CscMatrix, certificate::affine_support, execution};
use xepa_simplex::{SimplexConfig, SimplexStatus, session::LpSession};

#[derive(Default, Debug, Clone, Copy)]
pub struct BendersStats {
    pub blocks: usize,
    pub masters: usize,
    pub relaxations: usize,
    pub nodes: usize,
    pub subproblems: usize,
    pub feasibility_cuts: usize,
    pub optimality_cuts: usize,
    pub pareto_cuts: usize,
}

use super::decomposition::Rows;

struct Partition {
    integers: Vec<usize>,
    master: Rows,
    blocks: Vec<Block>,
}

struct Block {
    continuous: Vec<usize>,
    // Local linking column -> master column, with unmodified global box.
    links: Vec<usize>,
    bounds: Vec<(f64, f64)>,
    floor: f64,
    lp: LpSession,
}

fn stopped(end: Instant) -> bool {
    execution::cancelled() || Instant::now() >= end
}

impl Partition {
    fn detect(p: &LpProblem, end: Instant) -> Option<Self> {
        let integers: Vec<_> = (0..p.num_cols)
            .filter(|&j| p.integrality[j] != Integrality::Continuous)
            .collect();
        if integers.is_empty() || integers.len() + 2 > p.num_cols || stopped(end) {
            return None;
        }
        let mut local = vec![usize::MAX; p.num_cols];
        for (i, &j) in integers.iter().enumerate() {
            if !p.col_lower[j].is_finite() || !p.col_upper[j].is_finite() {
                return None;
            }
            local[j] = i;
        }
        let rows = p.a_matrix.to_csr();
        let mut seen = vec![false; p.num_rows];
        let mut blocks = Vec::new();
        let mut link_index = vec![usize::MAX; p.num_cols];
        for root in 0..p.num_cols {
            if local[root] != usize::MAX {
                continue;
            }
            if stopped(end) {
                return None;
            }
            let mut continuous = vec![root];
            local[root] = 0;
            let mut ids = Vec::new();
            let mut links = Vec::new();
            let mut next = 0;
            while next < continuous.len() {
                if next % 512 == 0 && stopped(end) {
                    return None;
                }
                let j = continuous[next];
                next += 1;
                for &i in p.a_matrix.col_slice(j).0 {
                    if std::mem::replace(&mut seen[i], true) {
                        continue;
                    }
                    ids.push(i);
                    for &k in rows.row_slice(i).0 {
                        if p.integrality[k] == Integrality::Continuous {
                            if local[k] == usize::MAX {
                                local[k] = continuous.len();
                                continuous.push(k);
                            }
                        } else if link_index[k] == usize::MAX {
                            link_index[k] = links.len();
                            links.push(k);
                        }
                    }
                }
            }
            let mut sub = Rows::default();
            for i in ids {
                let (js, vs) = rows.row_slice(i);
                sub.add(
                    js.iter().zip(vs).map(|(&j, &a)| {
                        let k = if link_index[j] == usize::MAX {
                            local[j]
                        } else {
                            continuous.len() + link_index[j]
                        };
                        (k, a)
                    }),
                    p.row_lower[i],
                    p.row_upper[i],
                );
            }
            let bounds: Vec<_> = links
                .iter()
                .map(|&j| (p.col_lower[j], p.col_upper[j]))
                .collect();
            let mut cost: Vec<_> = continuous.iter().map(|&j| p.cost[j]).collect();
            cost.resize(continuous.len() + links.len(), 0.);
            let lower = continuous
                .iter()
                .chain(&links)
                .map(|&j| p.col_lower[j])
                .collect();
            let upper = continuous
                .iter()
                .chain(&links)
                .map(|&j| p.col_upper[j])
                .collect();
            let lp = sub.model(cost, lower, upper);
            let (floor, _) = affine_support(&lp, &vec![0.; lp.num_rows], &bounds, false)?;
            for j in &mut links {
                link_index[*j] = usize::MAX;
                *j = local[*j];
            }
            blocks.push(Block {
                continuous,
                links,
                bounds,
                floor,
                lp: LpSession::new(lp),
            });
        }
        if blocks.len() < 2 {
            return None;
        }
        let mut master = Rows::default();
        for (i, used) in seen.into_iter().enumerate() {
            if !used {
                let (js, vs) = rows.row_slice(i);
                master.add(
                    js.iter().zip(vs).map(|(&j, &v)| (local[j], v)),
                    p.row_lower[i],
                    p.row_upper[i],
                );
            }
        }
        Some(Self {
            integers,
            master,
            blocks,
        })
    }

    fn problem(&self, p: &LpProblem) -> LpProblem {
        let pick = |v: &[f64]| self.integers.iter().map(|&j| v[j]).collect::<Vec<_>>();
        let mut cost = pick(&p.cost);
        let mut lo = pick(&p.col_lower);
        let mut hi = pick(&p.col_upper);
        for block in &self.blocks {
            cost.push(1.);
            lo.push(block.floor);
            hi.push(f64::INFINITY);
        }
        let mut master = self.master.model(cost, lo, hi);
        for (k, &j) in self.integers.iter().enumerate() {
            master.integrality[k] = p.integrality[j];
        }
        master.offset = p.offset;
        master
    }
}

fn config(end: Instant) -> Option<SimplexConfig> {
    if stopped(end) {
        return None;
    }
    Some(SimplexConfig {
        time_limit: end.checked_duration_since(Instant::now())?.as_secs_f64(),
        primal_tol: 1e-8,
        dual_tol: 1e-9,
        ..Default::default()
    })
}

struct Support {
    intercept: f64,
    slope: Vec<f64>,
    pareto: bool,
}
impl Support {
    fn value(&self, x: &[f64]) -> f64 {
        self.slope
            .iter()
            .zip(x)
            .fold(self.intercept, |sum, (&a, &v)| a.mul_add(v, sum))
    }
}

struct Response {
    primal: Option<Vec<f64>>,
    support: Support,
    solves: usize,
}

impl Block {
    fn support(&self, y: &[f64], feasibility: bool) -> Option<Support> {
        let (intercept, slope) = affine_support(self.lp.model(), y, &self.bounds, feasibility)?;
        Some(Support {
            intercept,
            slope,
            pareto: false,
        })
    }

    fn evaluate(&mut self, x: &[f64], core: &[f64], end: Instant) -> Option<Response> {
        let n = self.continuous.len();
        let point: Vec<_> = self.links.iter().map(|&j| x[j]).collect();
        for (k, &v) in point.iter().enumerate() {
            self.lp.set_col_bounds(n + k, v, v);
        }
        let result = self.lp.solve(config(end)?);
        if result.status != SimplexStatus::Optimal {
            // A domain-separating price is sufficient, regardless of
            // the solver status or its sign convention.
            let cut = [1., -1.].into_iter().find_map(|sign| {
                let y: Vec<_> = result.y.iter().map(|v| sign * v).collect();
                self.support(&y, true).filter(|s| s.value(&point) > 1e-7)
            });
            if let Some(support) = cut {
                return Some(Response {
                    primal: None,
                    support,
                    solves: 1,
                });
            }
            let p = self.lp.model();
            let mut lp = LpSession::new(elastic(p));
            let r = lp.solve(config(end)?);
            if r.status != SimplexStatus::Optimal {
                return None;
            }
            let support = self.support(&r.y, true)?;
            return (support.value(&point) > 1e-7).then_some(Response {
                primal: None,
                support,
                solves: 2,
            });
        }
        let mut support = self.support(&result.y, false)?;
        let mut solves = 1;
        if !self.links.is_empty() {
            let center: Vec<_> = self.links.iter().map(|&j| core[j]).collect();
            solves += 1;
            if let Some(y) = pareto(self.lp.model(), n, &point, &center, result.objective, end) {
                if let Some(mut other) = self.support(&y, false)
                    && other.value(&point)
                        >= support.value(&point) - 1e-8 * (1. + result.objective.abs())
                    && other.value(&center) > support.value(&center) + 1e-8
                {
                    other.pareto = true;
                    support = other;
                }
            }
        }
        Some(Response {
            primal: Some(result.x[..n].to_vec()),
            support,
            solves,
        })
    }
}

fn elastic(p: &LpProblem) -> LpProblem {
    let a = p.a_matrix.to_csr();
    let mut cost = vec![0.; p.num_cols];
    let mut lo = p.col_lower.clone();
    let mut hi = p.col_upper.clone();
    let mut rows = Rows::default();
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        let mut terms: Vec<_> = js.iter().copied().zip(vs.iter().copied()).collect();
        for (b, sign) in [(p.row_lower[i], 1.), (p.row_upper[i], -1.)] {
            if b.is_finite() {
                terms.push((cost.len(), sign));
                cost.push(1.);
                lo.push(0.);
                hi.push(f64::INFINITY);
            }
        }
        rows.add(terms, p.row_lower[i], p.row_upper[i]);
    }
    rows.model(cost, lo, hi)
}

// Magnanti-Wong auxiliary dual. Maximize the support at the core point
// over the dual optimal face at x. Include both row and variable sides.
// Rebuild a conservative support from the resulting row prices only.
fn pareto(
    p: &LpProblem,
    n: usize,
    x: &[f64],
    core: &[f64],
    value: f64,
    end: Instant,
) -> Option<Vec<f64>> {
    if stopped(end) {
        return None;
    }
    let mut anchor = Vec::new();
    let mut objective = Vec::new();
    let mut equations = vec![Vec::new(); n];
    let mut sources = Vec::new();
    let rows = p.a_matrix.to_csr();
    for i in 0..p.num_rows {
        let (js, vs) = rows.row_slice(i);
        for (side, sign) in [(p.row_lower[i], 1.), (p.row_upper[i], -1.)] {
            if !side.is_finite() {
                continue;
            }
            let k = objective.len();
            let (mut here, mut there) = (side, side);
            for (&j, &a) in js.iter().zip(vs) {
                if j < n {
                    equations[j].push((k, sign * a));
                } else {
                    here -= a * x[j - n];
                    there -= a * core[j - n];
                }
            }
            sources.push((i, sign));
            anchor.push(sign * here);
            objective.push(-sign * there);
        }
    }
    let mut dual = Rows::default();
    for (j, mut equation) in equations.into_iter().enumerate() {
        for (b, sign) in [(p.col_lower[j], 1.), (p.col_upper[j], -1.)] {
            if b.is_finite() {
                equation.push((objective.len(), sign));
                objective.push(-sign * b);
                anchor.push(sign * b);
            }
        }
        dual.add(equation, p.cost[j], p.cost[j]);
    }
    if !objective.iter().chain(&anchor).all(|v| v.is_finite()) {
        return None;
    }
    let count = objective.len();
    dual.add(
        anchor.into_iter().enumerate(),
        value - 1e-10 * (1. + value.abs()),
        f64::INFINITY,
    );
    let mut session =
        LpSession::new(dual.model(objective, vec![0.; count], vec![f64::INFINITY; count]));
    let r = session.solve(config(end)?);
    if r.status != SimplexStatus::Optimal {
        return None;
    }
    let mut y = vec![0.; p.num_rows];
    for ((i, s), v) in sources.into_iter().zip(r.x) {
        y[i] += s * v;
    }
    Some(y)
}

fn iterate(
    solver: &mut MipSolver,
    parts: &mut Partition,
    start: Instant,
    end: Instant,
    stats: &mut BendersStats,
) -> Option<MipResult> {
    let n = parts.integers.len();
    let mut core: Vec<_> = parts
        .integers
        .iter()
        .map(|&j| 0.5 * solver.problem.col_lower[j] + 0.5 * solver.problem.col_upper[j])
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(solver.config.threads.max(1).min(parts.blocks.len()))
        .build()
        .ok()?;
    let token = execution::token();
    // Phase 1: strengthen the master LP relaxation before entering a single B&B tree.
    let mut relaxation = LpSession::new(parts.problem(&solver.problem));
    for _ in 0..48 {
        if stopped(end) {
            return None;
        }
        let r = relaxation.solve(config(end)?);
        stats.relaxations += 1;
        if r.status != SimplexStatus::Optimal {
            break;
        }
        let master = r.x;
        let bound = affine_support(relaxation.model(), &r.y, &[], false).map(|v| v.0);
        let z = master[..n].to_vec();
        let response: Option<Vec<_>> = pool.install(|| {
            parts
                .blocks
                .par_iter_mut()
                .map(|block| execution::with_stop(token.clone(), || block.evaluate(&z, &core, end)))
                .collect()
        });
        let mut x = vec![0.; solver.problem.num_cols];
        for (&j, &v) in parts.integers.iter().zip(&z) {
            x[j] = v;
        }
        let mut feasible = true;
        let before = parts.master.lower.len();
        let first = parts.master.values.len();
        for (k, (block, reply)) in parts.blocks.iter().zip(response?).enumerate() {
            stats.subproblems += reply.solves;
            let optimality = reply.primal.is_some();
            if let Some(values) = reply.primal {
                for (&j, v) in block.continuous.iter().zip(values) {
                    x[j] = v;
                }
            } else {
                feasible = false;
            }
            let s = reply.support;
            let mut terms: Vec<_> = block
                .links
                .iter()
                .copied()
                .zip(s.slope.iter().map(|v| -v))
                .collect();
            if optimality {
                terms.push((n + k, 1.));
            }
            let lhs = terms.iter().map(|&(j, a)| master[j] * a).sum::<f64>();
            if lhs < s.intercept - 1e-9 {
                if optimality {
                    stats.optimality_cuts += 1;
                } else {
                    stats.feasibility_cuts += 1;
                }
                stats.pareto_cuts += usize::from(s.pareto);
                parts.master.add(terms, s.intercept, f64::INFINITY);
            }
        }
        if feasible
            && z.iter().all(|v| *v == v.round())
            && heuristics::valid_incumbent(&solver.problem, &x)
        {
            let cost = compute_objective(&solver.problem, &x);
            if cost.is_finite() && cost < solver.best_objective {
                solver.update_incumbent(x, cost, &start);
            }
        }
        if let (Some(best), Some(bound)) = (&solver.best_solution, bound)
            && let Some(r) = solver.close_at_bound(best.x.clone(), bound, start)
        {
            return Some(r);
        }
        let rows = &parts.master;
        if rows.lower.len() == before {
            break;
        }
        let ii: Vec<_> = rows.ii[first..].iter().map(|&i| i - before).collect();
        let a = CscMatrix::from_coo(
            &ii,
            &rows.jj[first..],
            &rows.values[first..],
            rows.lower.len() - before,
            master.len(),
        );
        relaxation.append_rows(&a, &rows.lower[before..], &rows.upper[before..]);
        for (c, v) in core.iter_mut().zip(z) {
            *c = 0.5 * (*c + v);
        }
    }

    // Phase 2: Single-Tree Lazy-Callback Benders via `TreeObserver`.
    // Separates exact optimality/feasibility Benders cuts live inside ONE B&B tree
    // whenever an integer master candidate is checked, avoiding multi-tree restarts.
    if stats.nodes >= solver.config.node_limit || stopped(end) {
        return None;
    }
    struct BendersObserver<'a> {
        orig: &'a LpProblem,
        parts: &'a mut Partition,
        core: &'a mut [f64],
        pool: &'a rayon::ThreadPool,
        token: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        end: Instant,
        stats: &'a mut BendersStats,
        pending: Vec<crate::cuts::Cut>,
        best_full: Option<(Vec<f64>, f64)>,
        seen_z: std::collections::HashMap<Vec<u64>, usize>,
        aborted: bool,
    }
    impl crate::observer::TreeObserver for BendersObserver<'_> {
        fn progress(
            &mut self,
            _event: crate::observer::MipProgressEvent,
            _best: Option<&[f64]>,
        ) -> crate::observer::CallbackAction {
            if self.aborted || stopped(self.end) {
                crate::observer::CallbackAction::Interrupt
            } else {
                crate::observer::CallbackAction::Continue
            }
        }
        fn separates_rows(&self) -> bool {
            true
        }
        fn accept_incumbent(&mut self, master: &[f64], _objective: f64) -> bool {
            self.pending.clear();
            let n = self.parts.integers.len();
            if master.len() < n + self.parts.blocks.len() || stopped(self.end) {
                self.aborted = true;
                return false;
            }
            let z: Vec<f64> = master[..n].iter().map(|v| v.round()).collect();
            let core_ref: &[f64] = self.core;
            let token = self.token.clone();
            let end = self.end;
            let response: Option<Vec<_>> = self.pool.install(|| {
                self.parts
                    .blocks
                    .par_iter_mut()
                    .map(|block| {
                        execution::with_stop(token.clone(), || block.evaluate(&z, core_ref, end))
                    })
                    .collect()
            });
            let Some(replies) = response else {
                self.aborted = true;
                return false;
            };
            let mut x = vec![0.0; self.orig.num_cols];
            for (&j, &v) in self.parts.integers.iter().zip(&z) {
                x[j] = v;
            }
            let mut feasible = true;
            for (k, (block, reply)) in self.parts.blocks.iter().zip(replies).enumerate() {
                self.stats.subproblems += reply.solves;
                let optimality = reply.primal.is_some();
                if let Some(values) = reply.primal {
                    for (&j, v) in block.continuous.iter().zip(values) {
                        x[j] = v;
                    }
                } else {
                    feasible = false;
                }
                let s = reply.support;
                let mut indices = Vec::with_capacity(block.links.len() + usize::from(optimality));
                let mut coefficients =
                    Vec::with_capacity(block.links.len() + usize::from(optimality));
                for (&col, &sl) in block.links.iter().zip(s.slope.iter()) {
                    if sl != 0.0 {
                        indices.push(col);
                        coefficients.push(-sl);
                    }
                }
                if optimality {
                    indices.push(n + k);
                    coefficients.push(1.0);
                }
                let lhs: f64 = indices
                    .iter()
                    .zip(&coefficients)
                    .map(|(&j, &a)| master[j] * a)
                    .sum();
                let tol = 1e-6 * (1.0 + s.intercept.abs());
                if !optimality || lhs < s.intercept - tol {
                    if lhs >= s.intercept - tol {
                        // Infeasible subproblem whose cut was numerically satisfied by master: abort cleanly.
                        self.aborted = true;
                        self.pending.clear();
                        return false;
                    }
                    if optimality {
                        self.stats.optimality_cuts += 1;
                    } else {
                        self.stats.feasibility_cuts += 1;
                    }
                    self.stats.pareto_cuts += usize::from(s.pareto);
                    let norm = coefficients
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt()
                        .max(1.0);
                    for v in &mut coefficients {
                        *v /= norm;
                    }
                    let scaled_rhs = s.intercept / norm;
                    self.pending.push(crate::cuts::Cut {
                        indices,
                        coefficients,
                        rhs: scaled_rhs,
                        sense: crate::cuts::CutSense::Ge,
                        efficacy: ((s.intercept - lhs) / norm).max(1e-6),
                        cut_type: crate::cuts::CutType::Callback,
                        age: 0,
                    });
                }
            }
            for (c, &v) in self.core.iter_mut().zip(&z) {
                *c = 0.5 * (*c + v);
            }
            if !self.pending.is_empty() {
                let key: Vec<u64> = z.iter().map(|v| v.to_bits()).collect();
                let hits = self.seen_z.entry(key).or_insert(0);
                *hits += 1;
                if *hits > 3 {
                    self.aborted = true;
                    self.pending.clear();
                }
                return false;
            }
            if feasible && heuristics::valid_incumbent(self.orig, &x) {
                let cost = compute_objective(self.orig, &x);
                if cost.is_finite() && self.best_full.as_ref().is_none_or(|(_, best)| cost < *best)
                {
                    self.best_full = Some((x, cost));
                }
                return true;
            }
            self.aborted = true;
            false
        }
        fn take_rows(&mut self) -> Vec<crate::cuts::Cut> {
            std::mem::take(&mut self.pending)
        }
    }

    let mut cfg = solver.config.clone();
    cfg.node_limit -= stats.nodes;
    cfg.time_limit = end.checked_duration_since(Instant::now())?;
    let p = parts.problem(&solver.problem);
    let mut mip = MipSolver::with_config(p, cfg);
    mip.restricted_master = true;
    let mut observer = BendersObserver {
        orig: &solver.problem,
        parts,
        core: &mut core,
        pool: &pool,
        token,
        end,
        stats,
        pending: Vec::new(),
        best_full: None,
        seen_z: std::collections::HashMap::new(),
        aborted: false,
    };
    let result = mip.solve_observed(&mut observer);
    let best_full = observer.best_full.take();
    let aborted = observer.aborted;
    drop(observer);
    stats.masters += 1;
    stats.nodes += result.stats.nodes_explored;
    if let Some((x, cost)) = best_full {
        if cost < solver.best_objective {
            solver.update_incumbent(x, cost, &start);
        }
    }
    if !aborted && result.status == MipStatus::Optimal && result.lower_bound.is_finite() {
        if let Some(best) = &solver.best_solution {
            if let Some(r) = solver.close_at_bound(best.x.clone(), result.lower_bound, start) {
                return Some(r);
            }
        }
    }
    None
}

/// Keep the incoming time and node limits across all restricted masters.
/// The full model remains available on a stalled or inconclusive projection.
pub(super) fn solve(solver: &mut MipSolver) -> MipResult {
    let start = Instant::now();
    let budget = solver.config.time_limit;
    let limit = solver.config.node_limit;
    let mut stats = BendersStats::default();
    let outcome = start.checked_add(budget / 2).and_then(|end| {
        let mut parts = Partition::detect(&solver.problem, end)?;
        stats.blocks = parts.blocks.len();
        iterate(solver, &mut parts, start, end, &mut stats)
    });
    let mut result = outcome.unwrap_or_else(|| {
        solver.config.time_limit = budget.saturating_sub(start.elapsed());
        solver.config.node_limit = limit.saturating_sub(stats.nodes);
        let result = solver.solve_standard();
        solver.config.time_limit = budget;
        solver.config.node_limit = limit;
        result
    });
    result.stats.nodes_explored += stats.nodes;
    result.stats.cuts_added += stats.feasibility_cuts + stats.optimality_cuts;
    result.stats.lp_solves += stats.subproblems + stats.relaxations;
    result.stats.benders = stats;
    result.stats.time_elapsed = start.elapsed();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    // y_0 >= 5-3x, y_1+y_2 >= 4-2x, y_2 <= 1. The first
    // block is infeasible at x=0. The second has nontrivial recourse.
    fn example() -> LpProblem {
        let mut rows = Rows::default();
        rows.add([(0, 3.), (1, 1.)], 5., f64::INFINITY);
        rows.add([(0, 2.), (2, 1.), (3, 1.)], 4., f64::INFINITY);
        rows.add([(0, 1.)], 0., 2.);
        let mut p = rows.model(vec![4., 1., 2., 1.], vec![0.; 4], vec![2., 3., 5., 1.]);
        p.integrality[0] = Integrality::Integer;
        p.offset = 3.;
        p
    }

    #[test]
    fn cuts_off_infeasible_master_and_closes_both_senses() {
        for threads in [1, 3] {
            for sign in [1., -1.] {
                let mut p = example();
                if sign < 0. {
                    p.sense = ObjSense::Maximize;
                    for c in &mut p.cost {
                        *c *= sign;
                    }
                    p.offset *= sign;
                }
                let mut solver = MipSolver::with_config(
                    p.clone(),
                    MipConfig {
                        threads,
                        ..Default::default()
                    },
                );
                let r = solver.solve_decomposed();
                let b = r.stats.benders;
                assert_eq!(b.blocks, 2);
                assert!(b.feasibility_cuts > 0 && b.optimality_cuts > 0, "{b:?}");
                assert!(b.relaxations >= 2, "{b:?}");
                assert_eq!(r.status, MipStatus::Optimal);
                let solution = r.solution.unwrap();
                assert!(heuristics::valid_incumbent(&p, &solution.x));
                assert!((solution.objective - sign * 11.).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn arbitrary_prices_support_every_integer_point() {
        let p = example();
        let mut parts = Partition::detect(&p, Instant::now() + Duration::from_secs(5)).unwrap();
        for (i, b) in parts.blocks.iter_mut().enumerate() {
            b.lp.set_col_bounds(b.continuous.len(), 1., 1.);
            for k in -100..=100 {
                let price = k as f64 / 17.;
                let y = [price.max(0.)];
                let f = b.support(&y, true).unwrap();
                let s = b.support(&y, false).unwrap();
                for v in [0.0_f64, 1., 2.] {
                    let optimum = if i == 0 {
                        if v == 0. {
                            continue;
                        }
                        (5. - 3. * v).max(0.)
                    } else {
                        (7. - 4. * v).max(0.)
                    };
                    assert!(s.value(&[v]) <= optimum + 1e-12);
                    assert!(f.value(&[v]) <= 1e-12);
                }
            }
        }
    }

    #[test]
    fn auxiliary_dual_finds_the_exposed_face_at_a_tie() {
        // min t s.t. t >= x, t >= 2-x. At x=1 both duals are
        // optimal. The price on the second row dominates at x=0.25.
        let mut rows = Rows::default();
        rows.add([(0, 1.), (1, -1.)], 0., f64::INFINITY);
        rows.add([(0, 1.), (1, 1.)], 2., f64::INFINITY);
        let lp = rows.model(vec![1., 0.], vec![0., 1.], vec![3., 1.]);
        let y = pareto(
            &lp,
            1,
            &[1.],
            &[0.25],
            1.,
            Instant::now() + Duration::from_secs(5),
        )
        .unwrap();
        let (constant, coeff) = affine_support(&lp, &y, &[(0., 2.)], false).unwrap();
        assert!((constant + coeff[0] - 1.).abs() < 1e-7);
        assert!((constant + 0.25 * coeff[0] - 1.75).abs() < 1e-7);
    }

    #[test]
    fn connected_model_and_exhausted_budget_fall_back() {
        let mut p = example();
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 1, 1, 2],
            &[0, 1, 0, 1, 2, 3, 0],
            &[3., 1., 2., 1., 1., 1., 1.],
            3,
            4,
        );
        assert!(Partition::detect(&p, Instant::now() + Duration::from_secs(1)).is_none());
        let r = MipSolver::with_config(
            example(),
            MipConfig {
                node_limit: 0,
                ..Default::default()
            },
        )
        .solve_decomposed();
        assert_eq!(r.stats.benders.nodes, 0);
        assert_ne!(r.status, MipStatus::Optimal);
    }
    // Enumerate the master and optimize each independent one-dimensional
    // recourse interval analytically. No second MIP or LP solver is used.
    fn compare_with_enumeration(count: u64) {
        let mut seed = 734225u64;
        let mut pick = |width: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % width) as f64
        };
        for case in 0..count {
            let mut order = [0, 1, 2, 3, 4];
            for j in 1..5 {
                order.swap(j, pick(j as u64 + 1) as usize);
            }
            let [a, b, ..] = order;
            let mut rows = Rows::default();
            rows.add([(a, 1.), (b, 2.)], -1., 2.);
            let mut intervals = Vec::new();
            for &j in &order[2..] {
                let w = pick(3) + 1.;
                let (l, h) = (-pick(6), pick(6));
                let (u, v) = (pick(13) - 6., pick(13) - 6.);
                rows.add([(j, w), (a, u), (b, v)], l, h);
                intervals.push((j, w, l, h, u, v));
            }
            let mut p = rows.model(
                (0..5).map(|_| pick(19) - 9.).collect(),
                vec![-2.; 5],
                vec![2.; 5],
            );
            p.integrality[a] = Integrality::Integer;
            p.integrality[b] = Integrality::Binary;
            p.col_lower[b] = 0.;
            p.col_upper[b] = 1.;
            p.offset = pick(7) - 3.;
            let sign = if case % 2 == 0 { 1. } else { -1. };
            if sign < 0. {
                p.sense = ObjSense::Maximize;
            }
            let mut best = f64::INFINITY;
            for x in [-2., -1., 0., 1., 2.] {
                'point: for z in [0., 1.] {
                    if !(-1.0..=2.0).contains(&(x + 2. * z)) {
                        continue;
                    }
                    let mut cost = p.offset + p.cost[a] * x + p.cost[b] * z;
                    for &(j, w, l, h, u, v) in &intervals {
                        let shift = u * x + v * z;
                        let lo = ((l - shift) / w).max(-2.);
                        let hi = ((h - shift) / w).min(2.);
                        if hi < lo {
                            continue 'point;
                        }
                        cost += p.cost[j] * if p.cost[j] * sign >= 0. { lo } else { hi };
                    }
                    best = best.min(cost * sign);
                }
            }
            let mut s = MipSolver::new(p.clone());
            s.config.gap_tolerance = 0.;
            let result = s.solve_decomposed();
            assert_eq!(result.stats.benders.blocks, 3);
            assert_eq!(result.status, MipStatus::Optimal, "case {case}, {p:?}");
            let answer = result.solution.unwrap();
            assert!(heuristics::valid_incumbent(&p, &answer.x));
            assert!(
                (answer.objective * sign - best).abs() < 1e-6,
                "case {case} got {answer:?} expected {} for {p:?}",
                best * sign
            );
        }
    }

    #[test]
    fn fractional_lazy_recourse_must_not_be_rounded_up() {
        // Extended differential case 9040. The initial master admits an
        // integral optimum for fixed discrete decisions. The lazy supports
        // need not. At (0, 0) the last block contributes -1.5.
        let mut rows = Rows::default();
        rows.add([(0, 2.), (1, 1.)], -1., 2.);
        rows.add([(0, 6.), (1, 3.), (3, 2.)], -4., 1.);
        rows.add([(0, -6.), (1, -3.), (2, 1.)], -2., 2.);
        rows.add([(1, -4.), (4, 2.)], -1., 3.);
        let mut p = rows.model(
            vec![-9., 1., 5., 9., 3.],
            vec![0., -2., -2., -2., -2.],
            vec![1., 2., 2., 2., 2.],
        );
        p.integrality[0] = Integrality::Binary;
        p.integrality[1] = Integrality::Integer;
        p.offset = -2.;
        let mut solver = MipSolver::new(p.clone());
        solver.config.gap_tolerance = 0.;
        let r = solver.solve_decomposed();
        assert_eq!(r.status, MipStatus::Optimal);
        assert!(r.lower_bound <= -31.5 + 1e-7);
        let best = r.solution.unwrap();
        assert!(heuristics::valid_incumbent(&p, &best.x));
        assert!((best.objective + 31.5).abs() < 1e-7);
    }

    #[test]
    fn signed_permuted_recourse() {
        compare_with_enumeration(100);
    }

    #[test]
    #[ignore = "extended decomposed MIP differential"]
    fn extended_recourse() {
        compare_with_enumeration(10000);
    }
}
