//! Reversible MIP reductions. Retain the original matrix and coordinate system.
//! Bound propagation is independent of the objective. Structural optimizers
//! must certify their objective and pass the original feasibility check.
use super::root_propagation::{Propagation, probe, propagate};
use super::*;
use xepa_core::{CsrMatrix, lp::Integrality, model::StructureHints};

#[derive(Default, Debug)]
pub struct ReductionStats {
    pub removed_columns: usize,
    pub removed_rows: usize,
    pub bound_changes: usize,
    pub lattice_columns: usize,
    pub strengthened_rows: usize,
    pub probes: usize,
    pub conflicts: usize,
    pub commitment_iterations: usize,
    pub commitment_time: Option<Duration>,
    pub elapsed: Duration,
}

fn int(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous
}
fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b)
    }
    a.abs()
}

/// Certify a scaled integer equality by bounding rounding error over the
/// entire box. A nonzero integer residual would have magnitude at least 1.
fn grids(p: &LpProblem, a: &CsrMatrix) -> Vec<i64> {
    let mut steps = vec![1; p.num_cols];
    for i in 0..p.num_rows {
        let b = p.row_lower[i];
        let (js, vs) = a.row_slice(i);
        if b != p.row_upper[i]
            || !b.is_finite()
            || !(2..=64).contains(&js.len())
            || js
                .iter()
                .any(|&j| !int(p, j) || p.col_lower[j].abs().max(p.col_upper[j].abs()) > 1e8)
        {
            continue;
        }
        for scale in [1., 10., 100., 1000., 10000.] {
            let rounded = |v: f64| {
                let t = v * scale;
                let n = t.round();
                (
                    n as i64,
                    (t.next_up() - n)
                        .abs()
                        .max((t.next_down() - n).abs())
                        .next_up(),
                )
            };
            if b.abs() > 1e9 || vs.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
                break;
            }
            let (rhs, mut error) = rounded(b);
            let mut coeff = Vec::new();
            for (&j, &v) in js.iter().zip(vs) {
                let (n, e) = rounded(v);
                error = (error + (e * p.col_lower[j].abs().max(p.col_upper[j].abs())).next_up())
                    .next_up();
                coeff.push(n);
            }
            if error > 0.25 {
                continue;
            }
            for (k, &j) in js.iter().enumerate() {
                let g = coeff
                    .iter()
                    .enumerate()
                    .filter(|&(l, _)| l != k)
                    .fold(0, |g, (_, v)| gcd(g, *v));
                if g > 1 && rhs % g == 0 {
                    let step = g / gcd(g, coeff[k]);
                    if step <= 1_000_000 {
                        steps[j] = steps[j].max(step)
                    }
                }
            }
            // A coarse scale can erase a fractional coefficient on a fixed column.
            if vs.iter().all(|v| (v * scale).fract() == 0.) {
                break;
            }
        }
    }
    steps
}

/// Shift to nonnegative distances from finite extrema. For an integer
/// distance, any positive value alone covers the residual if its coefficient
/// exceeds that residual. Enclose the residual above, and the new RHS below.
fn strengthen(p: &LpProblem, a: &CsrMatrix) -> Vec<Cut> {
    let mut cuts = Vec::new();
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 || js.len() > 256 || !js.iter().any(|&j| int(p, j)) {
            continue;
        }
        for (sg, b) in [(1., p.row_lower[i]), (-1., -p.row_upper[i])] {
            if !b.is_finite() {
                continue;
            }
            let mut d = b;
            let mut base = Vec::new();
            for (&j, &v) in js.iter().zip(vs) {
                let x = if v * sg > 0. {
                    p.col_lower[j]
                } else {
                    p.col_upper[j]
                };
                d = (d - (sg * v * x).next_down()).next_up();
                base.push(x);
            }
            if !d.is_finite() || d <= 1e-9 {
                continue;
            }
            let mut rhs = b;
            let mut changed = false;
            let mut co = Vec::new();
            for ((&j, &v), &x) in js.iter().zip(vs).zip(&base) {
                let c = sg * v;
                if int(p, j) && x.fract() == 0. && c.abs() > d + 1e-8 {
                    let nc = d.copysign(c);
                    // Evaluate (nc-c)*x as two independently enclosed products.
                    rhs =
                        ((rhs + (nc * x).next_down()).next_down() - (c * x).next_up()).next_down();
                    co.push(nc);
                    changed = true;
                } else {
                    co.push(c)
                }
            }
            if changed && rhs.is_finite() {
                cuts.push(Cut {
                    indices: js.to_vec(),
                    coefficients: co,
                    rhs,
                    sense: cuts::CutSense::Ge,
                    efficacy: 0.,
                    cut_type: cuts::CutType::Cover,
                    age: 0,
                });
            }
        }
    }
    cuts
}

// Search only. Invalid or incomplete dives never provide a bound.
fn binary_seed(
    p: &LpProblem,
    a: &CsrMatrix,
    steps: &[i64],
    end: Option<Instant>,
) -> Option<Vec<f64>> {
    if p.num_cols > 4096
        || (0..p.num_cols).any(|j| !int(p, j) || p.col_lower[j] < 0. || p.col_upper[j] > 1.)
    {
        return None;
    }
    let sign = if p.sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut best = None;
    let mut value = f64::INFINITY;
    let mut order: Vec<_> = (0..p.num_cols).collect();
    let mut rng = 731u64;
    for trial in 0..24 {
        if trial == 0 {
            order.sort_by(|&i, &j| p.cost[j].abs().total_cmp(&p.cost[i].abs()))
        } else if trial == 1 {
            order.sort_by_key(|&j| std::cmp::Reverse(p.a_matrix.col_slice(j).0.len()))
        } else if trial == 2 {
            order.sort_unstable()
        } else {
            for i in 1..order.len() {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                order.swap(i, (rng >> 32) as usize % (i + 1))
            }
        }
        let mut b = (p.col_lower.clone(), p.col_upper.clone());
        for &j in &order {
            if end.is_some_and(|d| Instant::now() >= d) {
                return best;
            }
            if b.0[j] == b.1[j] {
                continue;
            }
            let preferred = if p.cost[j] * sign < 0. { 1. } else { 0. };
            let mut child = b.clone();
            child.0[j] = preferred;
            child.1[j] = preferred;
            if propagate(p, a, steps, &mut child, Propagation::Probe(j), end) {
                b = child
            } else {
                b.0[j] = 1. - preferred;
                b.1[j] = 1. - preferred;
                if !propagate(p, a, steps, &mut b, Propagation::Probe(j), end) {
                    break;
                }
            }
        }
        if is_integer_feasible(p, &b.0) {
            let objective = sign * compute_objective(p, &b.0);
            if objective < value {
                best = Some(b.0);
                value = objective
            }
        }
    }
    best
}

fn commitment_budget(cols: usize, rows: usize, total: Duration) -> Duration {
    let window = if cols > 500_000 {
        // On large grids both a guide and a fixed dispatch must finish.
        // Preserve the short-run allocation, then reserve one quarter
        // of longer runs for the unrestricted tree.
        (total - total / 4).max(Duration::from_secs(360))
    } else if cols > 100_000 {
        Duration::from_secs(75)
    } else if rows > 100_000 {
        Duration::from_secs(25)
    } else {
        Duration::from_secs(10)
    };
    total.min(window)
}

/// Solve with a shared deadline across propagation, an optional domain plugin,
/// incumbent construction and the unrestricted branch-and-cut tree.
pub fn solve(
    p: &LpProblem,
    cfg: MipConfig,
    plugin: Option<&mut dyn DomainPlugin>,
    hints: Option<&StructureHints>,
) -> (MipResult, ReductionStats) {
    let start = Instant::now();
    let mut stats = ReductionStats::default();
    let total = cfg.time_limit;
    let cap = Duration::from_millis(200);
    let budget = (total / 8).min(cap);
    let deadline = start.checked_add(budget);
    let mut original = MipSolver::with_config(p.clone(), cfg.clone());
    if !p.is_mip() || cfg.node_limit == 0 || total.is_zero() {
        return (original.solve_without_presolve(), stats);
    }

    let mut a = p.a_matrix.to_csr();

    let mut steps = grids(p, &a);
    stats.lattice_columns = steps.iter().filter(|&&s| s > 1).count();
    let mut box_ = (p.col_lower.clone(), p.col_upper.clone());
    let mut implications = Vec::new();
    let feasible = propagate(p, &a, &steps, &mut box_, Propagation::Root, deadline)
        && (!cfg.conflict_enabled
            || probe(
                p,
                &a,
                &steps,
                &mut box_,
                &mut stats,
                &mut implications,
                deadline,
            ));
    if !feasible {
        stats.elapsed = start.elapsed();
        original.stats.time_elapsed = stats.elapsed;
        original.global_lower_bound = f64::INFINITY;
        return (original.build_result(MipStatus::Infeasible), stats);
    }
    stats.bound_changes = (0..p.num_cols)
        .filter(|&j| box_.0[j] != p.col_lower[j] || box_.1[j] != p.col_upper[j])
        .count();
    let mut q = p.clone();
    (q.col_lower, q.col_upper) = box_;
    let mut seed = None;
    let mut commitment_bound = None;
    let commitment_window = commitment_budget(p.num_cols, p.num_rows, total);
    if let Some(plugin) = plugin
        && cfg.heuristics_enabled
        && let Some(end) = start.checked_add(commitment_window)
        && let Some(DomainProposal {
            x,
            iterations: iters,
            lower_bound: bound,
        }) = plugin.seed(p, &a, hints, end, cfg.gap_tolerance)
        && is_integer_feasible(&q, &x)
    {
        stats.commitment_iterations = iters;
        stats.commitment_time = Some(start.elapsed());
        let cost = compute_objective(p, &x);
        commitment_bound = bound.filter(|&v| v <= cost);
        // Test the cost *after* continuous recourse and original-space
        // verification. A raw proposal may miss the requested gap even
        // when its polished dispatch already closes it.
        original.update_incumbent(x.clone(), cost, &start);
        if let Some(lower) = commitment_bound
            && lower <= original.best_objective
            && original.best_solution.is_some()
            && (original.best_objective - lower <= cfg.abs_gap_tolerance
                || original.best_objective - lower
                    <= cfg.gap_tolerance * original.best_objective.abs())
        {
            original.global_lower_bound = lower;
            stats.elapsed = start.elapsed();
            original.stats.time_elapsed = stats.elapsed;
            let result = original.build_result(MipStatus::Optimal);
            if result.status == MipStatus::Optimal {
                return (result, stats);
            }
        }
        seed = Some(x);
    }

    let mut presolve_post: Option<xepa_presolve::PresolveResult> = None;
    if q.num_rows >= 32
        && q.num_cols >= 32
        && total.as_secs_f64() >= 0.5
        && total.saturating_sub(start.elapsed()) >= Duration::from_millis(500)
    {
        // The structural probing window is independent of the remaining
        // general presolve budget. Reserve most of the latter for tree search.
        let cap = if super::lot_dive::candidate(&q) || q.a_matrix.nnz() > 2_000_000 {
            Duration::from_millis(2500)
        } else {
            Duration::from_millis(500)
        };
        let pres_budget = (total.saturating_sub(start.elapsed()) / 10).min(cap);
        let presolver = xepa_presolve::Presolver {
            max_passes: 8,
            enable_doubletons: true,
            enable_dominated: true,
            enable_bound_tightening: true,
            enable_redundant_rows: true,
        };
        if let Some(pres) = presolver.presolve_until_with_threads(
            &q,
            Some(Instant::now() + pres_budget),
            cfg.threads,
        ) {
            if !pres.infeasible
                && !pres.unbounded
                && pres.reduced.num_rows > 0
                && pres.reduced.num_cols > 0
                && pres.reduced.a_matrix.nnz() <= q.a_matrix.nnz()
                && (pres.stats.cols_removed + pres.stats.rows_removed)
                    >= (q.num_cols + q.num_rows) / 20
            {
                let projected = seed.as_ref().map(|x| pres.project_point(x));
                // A dual fixing can change the value of a discarded column.
                // Keep an incumbent only when the projection is feasible and
                // does not worsen its objective.
                if projected.as_ref().is_none_or(|x| {
                    is_integer_feasible(&pres.reduced, x)
                        && compute_objective(&pres.reduced, x)
                            <= compute_objective(&q, seed.as_ref().unwrap())
                }) {
                    let mut projected_steps: Vec<_> =
                        pres.col_mapping.iter().map(|&j| steps[j]).collect();
                    if !implications.is_empty() || pres.stats.merged_columns != 0 {
                        let mut map = vec![usize::MAX; q.num_cols];
                        for (j, &old) in pres.col_mapping.iter().enumerate() {
                            map[old] = j;
                        }
                        // A sum of two columns no longer denotes either
                        // original variable. Do not reuse its grid or cuts.
                        for step in &pres.postsolve_stack {
                            if let xepa_presolve::PostsolveStep::ParallelColumns { keep, .. } =
                                *step
                                && map[keep] != usize::MAX
                            {
                                projected_steps[map[keep]] = 1;
                                map[keep] = usize::MAX;
                            }
                        }
                        implications.retain_mut(|cut| {
                            if cut.indices.iter().any(|&j| map[j] == usize::MAX) {
                                return false;
                            }
                            for j in &mut cut.indices {
                                *j = map[*j];
                            }
                            true
                        });
                    }
                    seed = projected;
                    stats.removed_columns += q.num_cols - pres.reduced.num_cols;
                    stats.removed_rows += q.num_rows - pres.reduced.num_rows;
                    q = pres.reduced.clone();
                    a = q.a_matrix.to_csr();
                    steps = projected_steps;
                    presolve_post = Some(pres);
                }
            }
        }
    }
    let initial_bound = commitment_bound;
    if cfg.cuts_enabled && deadline.is_none_or(|t| Instant::now() < t) {
        let mut cuts = strengthen(&q, &a);
        cuts.extend(flow_covers(&q, &a));
        stats.strengthened_rows = cuts.len();
        if !cuts.is_empty() {
            if seed.is_none() && cfg.heuristics_enabled && p.num_integers() == p.num_cols {
                seed = binary_seed(&q, &a, &steps, deadline);
            }
            q = relaxation::augment_problem_with_cuts(&q, &cuts);
        }
    }
    stats.elapsed = start.elapsed();
    let mut tree = MipSolver::with_config(q, cfg);
    tree.implications = implications;

    tree.structural_search = true;
    if tree.config.strong_candidates > 0 {
        tree.branching_rule = Box::new(crate::branching::ReliabilityBranching::pooled());
    }
    tree.lattice = steps;
    if let Some(s) = seed {
        let cost = compute_objective(&tree.problem, &s);
        tree.update_incumbent(s, cost, &start);
        if tree.best_solution.is_some() {
            tree.stats.heuristic_solutions += 1;
        }
    }
    tree.config.time_limit = total.saturating_sub(start.elapsed());
    let mut result = tree.solve_without_presolve();
    // A time limit before the first optimal LP must not discard an
    // independent certificate. Keep this separate from tree pruning.
    if matches!(result.status, MipStatus::TimeLimit | MipStatus::NodeLimit)
        && let Some(bound) = initial_bound
        && bound > result.lower_bound
        && bound <= result.upper_bound
    {
        tree.global_lower_bound = bound;
        result = tree.build_result(result.status);
    }
    if let Some(sol) = &mut result.solution {
        if let Some(ref ps) = presolve_post {
            sol.x = ps.postsolve(&sol.x);
        }

        if presolve_post.is_some() {
            for (v, &kind) in sol.x.iter_mut().zip(&p.integrality) {
                if kind != Integrality::Continuous && (*v - v.round()).abs() <= 1e-6 {
                    *v = v.round();
                }
            }
        }
    }
    if let Some(sol) = &result.solution {
        let cost = compute_objective(p, &sol.x);
        if !is_integer_feasible(p, &sol.x)
            || !cost.is_finite()
            || (cost - sol.objective).abs() > 1e-7 * cost.abs().max(1.)
        {
            original = MipSolver::with_config(
                p.clone(),
                MipConfig {
                    time_limit: total.saturating_sub(start.elapsed()),
                    ..tree.config.clone()
                },
            );
            result = original.solve_without_presolve()
        }
    }

    result.stats.time_elapsed = start.elapsed();
    (result, stats)
}
/// Fixed-charge covers. An upper link f <= M y forces f <= 0 when
/// the switch is off. If the remaining terms cannot meet demand, at
/// least one of the listed switches must be on. Aggregate neighboring
/// conservation rows only when shared coefficients cancel exactly.
fn flow_covers(p: &LpProblem, a: &CsrMatrix) -> Vec<Cut> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut link = vec![None; p.num_cols];
    for r in 0..p.num_rows {
        let (js, vs) = a.row_slice(r);
        if js.len() != 2 {
            continue;
        }
        for (s, b) in [(1., p.row_upper[r]), (-1., -p.row_lower[r])] {
            if b != 0. {
                continue;
            }
            for k in 0..2 {
                let f = js[k];
                let y = js[1 - k];
                if !int(p, f)
                    && int(p, y)
                    && p.col_lower[y] >= 0.
                    && p.col_upper[y] <= 1.
                    && s * vs[k] > 0.
                    && s * vs[1 - k] < 0.
                {
                    link[f] = Some(y)
                }
            }
        }
    }
    if link.iter().all(Option::is_none) {
        return vec![];
    }
    let mut covers = BTreeSet::new();
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        if js.len() > 64 || js.iter().any(|&j| int(p, j)) {
            continue;
        }
        let mut combined: BTreeMap<_, _> = js.iter().copied().zip(vs.iter().copied()).collect();
        if combined.len() != js.len() {
            continue;
        }
        let mut separate = |terms: &BTreeMap<usize, f64>, lo: f64, hi: f64| {
            for (sg, rhs) in [(1., lo), (-1., -hi)] {
                if !rhs.is_finite() {
                    continue;
                }
                let mut available = 0.;
                let mut switches = Vec::new();
                for (&j, &v) in terms {
                    let c = v * sg;
                    if c > 0.
                        && let Some(y) = link[j]
                        && p.col_lower[y] == 0.
                    {
                        switches.push(y);
                        continue;
                    }
                    let source = if c > 0. {
                        p.col_upper[j]
                    } else {
                        p.col_lower[j]
                    };
                    available = (available + (c * source).next_up()).next_up();
                }
                if available < rhs && !switches.is_empty() {
                    switches.sort_unstable();
                    switches.dedup();
                    covers.insert(switches);
                }
            }
        };
        separate(&combined, p.row_lower[i], p.row_upper[i]);
        if p.num_rows > 512 || js.len() > 8 || p.row_lower[i] != p.row_upper[i] {
            continue;
        }
        for (&j, &v) in js.iter().zip(vs) {
            if link[j].is_none() {
                continue;
            }
            for &r in p.a_matrix.col_slice(j).0 {
                if r <= i || p.row_lower[r] != p.row_upper[r] {
                    continue;
                }
                let (ks, cs) = a.row_slice(r);
                if ks.len() > 8
                    || ks.iter().any(|&k| int(p, k))
                    || !ks.iter().zip(cs).any(|(&k, &c)| k == j && c == -v)
                {
                    continue;
                }
                combined.clear();
                combined.extend(js.iter().copied().zip(vs.iter().copied()));
                let mut valid = true;
                for (&k, &c) in ks.iter().zip(cs) {
                    if let Some(old) = combined.remove(&k) {
                        if old != -c {
                            valid = false;
                            break;
                        }
                    } else {
                        combined.insert(k, c);
                    }
                }
                if valid {
                    let rhs = p.row_lower[i] + p.row_lower[r];
                    separate(&combined, rhs.next_down(), rhs.next_up());
                }
            }
        }
    }
    covers
        .into_iter()
        .take(512)
        .map(|indices| Cut {
            coefficients: vec![1.; indices.len()],
            indices,
            rhs: 1.,
            sense: cuts::CutSense::Ge,
            efficacy: 0.,
            cut_type: cuts::CutType::Cover,
            age: 0,
        })
        .collect()
}

#[test]
fn large_commitment_budget_tracks_the_requested_limit() {
    let budget = |seconds| commitment_budget(800_000, 850_000, Duration::from_secs(seconds));
    assert_eq!(budget(120), Duration::from_secs(120));
    assert_eq!(budget(480), Duration::from_secs(360));
    assert_eq!(budget(900), Duration::from_secs(675));
    assert_eq!(
        commitment_budget(90_000, 80_000, Duration::from_secs(900)),
        Duration::from_secs(10)
    );
}

#[cfg(test)]
#[path = "structure/enumeration.rs"]
mod enumeration;
