//! Restart on a smaller column set after finding a good root incumbent.
//! Row multipliers are hints only. Reprice on the original box, ignoring
//! all cut rows and all deductions from the active node.
use super::*;
use xepa_core::CscMatrix;

pub(super) const MIN_COLUMNS: usize = 256;

/// Cuts may raise the relaxation bound yet leave *worse* multipliers
/// on the original rows. Retain both end points of separation. Each
/// eliminates columns independently on the same global box.
#[derive(Default)]
pub(super) struct Prices {
    first: Vec<f64>,
    latest: Vec<f64>,
}

impl Prices {
    pub(super) fn is_empty(&self) -> bool {
        self.first.is_empty()
    }

    pub(super) fn capture(&mut self, y: &[f64]) {
        let slot = if self.first.is_empty() {
            &mut self.first
        } else {
            &mut self.latest
        };
        slot.clear();
        slot.extend_from_slice(y);
    }

    fn survivors(&self, p: &LpProblem, x: &[f64], cutoff: f64) -> Option<Vec<usize>> {
        // Both price snapshots must preserve a common optimal witness.
        // The certificate uses only the original matrix and global bounds.
        let integral_fiber = integral::integral_recourse(p);
        let first = subset(p, &self.first, x, cutoff, integral_fiber);
        if self.latest.is_empty() || self.latest == self.first {
            return first;
        }
        let last = subset(p, &self.latest, x, cutoff, integral_fiber);
        match (first, last) {
            (Some(mut a), Some(b)) => {
                // Both lists are in column order. A strict improvement
                // and the incumbent must survive *both* certificates.
                let mut right = b.into_iter().peekable();
                a.retain(|j| {
                    while right.peek().is_some_and(|k| k < j) {
                        right.next();
                    }
                    right.peek() == Some(j)
                });
                Some(a)
            }
            (a, b) => a.or(b),
        }
    }
}

/// Standard Luby restart sequence: 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ...
pub(super) fn luby(mut k: usize) -> usize {
    k = k.max(1);
    let mut size = 1usize;
    let mut seq = 0u32;
    while size < k {
        seq += 1;
        size = 2 * size + 1;
    }
    while size != k {
        size = (size - 1) >> 1;
        seq -= 1;
        if k > size {
            k -= size;
        }
    }
    1usize << seq
}

/// General root & Luby/stagnation restart tracker (independent of 25% price elimination):
/// - Triggers up to 3 general root restarts when `>= 5%` of integer variables have
///   been globally fixed by learned unit clauses/propagation.
/// - Triggers Luby stagnation restarts (`luby(attempt) * base_nodes`) when the dual
///   bound has not improved over a full Luby quantum and new global clauses exist.
#[derive(Debug, Clone)]
pub(super) struct GeneralRestartPolicy {
    pub root_restarts: usize,
    pub max_root_restarts: usize,
    pub luby_attempt: usize,
    pub base_nodes: usize,
    last_restart_node: usize,
    last_bound: f64,
    last_unit_fixings: usize,
}

impl Default for GeneralRestartPolicy {
    fn default() -> Self {
        Self {
            root_restarts: 0,
            max_root_restarts: 3,
            luby_attempt: 1,
            base_nodes: 512,
            last_restart_node: 0,
            last_bound: f64::NEG_INFINITY,
            last_unit_fixings: 0,
        }
    }
}

impl GeneralRestartPolicy {
    /// Returns `true` if a general root restart should fire based on either:
    /// (a) `>= 5%` newly fixed integer variables (`>= 4` vars), or
    /// (b) Luby node quantum elapsed with dual-bound stagnation and new global clauses.
    pub(super) fn should_restart(
        &mut self,
        nodes: usize,
        num_integers: usize,
        global_unit_fixings: usize,
        dual_bound: f64,
        learned_clauses: usize,
    ) -> bool {
        if self.root_restarts >= self.max_root_restarts || num_integers == 0 {
            return false;
        }
        let newly_fixed = global_unit_fixings.saturating_sub(self.last_unit_fixings);
        if newly_fixed >= 4 && newly_fixed.saturating_mul(20) >= num_integers {
            self.root_restarts += 1;
            self.last_restart_node = nodes;
            self.last_bound = dual_bound;
            self.last_unit_fixings = global_unit_fixings;
            return true;
        }
        let quantum = luby(self.luby_attempt).saturating_mul(self.base_nodes);
        if nodes.saturating_sub(self.last_restart_node) >= quantum {
            let improved = dual_bound > self.last_bound + 1e-6 * self.last_bound.abs().max(1.0);
            self.luby_attempt += 1;
            self.last_restart_node = nodes;
            self.last_bound = dual_bound;
            if !improved && (newly_fixed >= 2 || learned_clauses >= 16) {
                self.root_restarts += 1;
                self.last_unit_fixings = global_unit_fixings;
                return true;
            }
        }
        false
    }
}

/// Prices often become useful only after the first few dives. Always
/// reprice on the full root. A descendant objective is not a global bound.
#[derive(Default)]
pub(super) struct Schedule {
    root: Option<f64>,
    gap: Option<f64>,
    attempts: usize,
    floor: Option<f64>,
    pub(super) general: GeneralRestartPolicy,
}

impl Schedule {
    // A global relaxation bound survives queue changes, but must never
    // replace the local LP objective used for reduced costs or branching.
    pub(super) fn lift(&self, bound: f64, incumbent: f64) -> f64 {
        self.floor
            .filter(|&v| v <= incumbent)
            .map_or(bound, |v| bound.max(v))
    }

    fn retain(&mut self, bound: f64, incumbent: f64) {
        if bound.is_finite() && bound <= incumbent {
            self.floor = Some(self.lift(bound, incumbent));
        }
    }

    pub(super) fn due(&mut self, root: Option<f64>, incumbent: f64, nodes: usize) -> Option<f64> {
        if root.is_some() {
            self.root = root;
        }
        let bound = self.root?;
        let gap = incumbent - bound;
        if nodes > 4096
            || self.attempts >= 4
            || !gap.is_finite()
            || gap <= 0.
            || self.gap.is_some_and(|last| gap > last * 0.75)
        {
            return None;
        }
        self.gap = Some(gap);
        self.attempts += 1;
        Some(bound)
    }
}

fn subset(
    p: &LpProblem,
    y: &[f64],
    x: &[f64],
    cutoff: f64,
    integral_fiber: bool,
) -> Option<Vec<usize>> {
    if !cutoff.is_finite() || x.len() != p.num_cols || p.sense != ObjSense::Minimize {
        return None;
    }
    // A tiny wrong-sign multiplier on a one-sided row makes its
    // support infinite. Drop that multiplier and reprice *all* columns
    // with the same projected vector. Never reuse the input LP bound.
    let mut prices = y.get(..p.num_rows)?.to_vec();
    for (i, v) in prices.iter_mut().enumerate() {
        if !v.is_finite() {
            return None;
        }
        if (*v > 0. && !p.row_lower[i].is_finite()) || (*v < 0. && !p.row_upper[i].is_finite()) {
            *v = 0.;
        }
    }
    let y = prices.as_slice();
    let bound = relaxation::enclosed_bound(p, y, &p.col_lower, &p.col_upper)?;
    if bound >= cutoff {
        return None;
    }
    // Round the upper endpoint out as well. A dot product with
    // cancellation can otherwise understate the pruning threshold.
    let mut upper = p.offset;
    let mut integer_steps = true;
    for (j, (&c, &v)) in p.cost.iter().zip(x).enumerate() {
        if c != 0.
            && (p.integrality[j] == Integrality::Continuous || c.fract() != 0. || v.fract() != 0.)
        {
            integer_steps = false;
        }
        if v != 0. && c != 0. {
            upper = c.mul_add(v, upper).next_up();
            if !upper.is_finite() {
                return None;
            }
        }
    }
    // The objective offset cancels in the difference. When every
    // priced contribution is integral, a strictly better solution must
    // save at least one unit. Preserve the seed, including ties at zero
    // reduced cost, even if other equal optima disappear.
    let mut target = upper.max(cutoff);
    if integer_steps {
        target = (target - 1.).next_up();
    }
    let gap = (target - bound).next_up().max(0.);
    let mut kept = Vec::new();
    for j in 0..p.num_cols {
        if j % 4096 == 0 && xepa_core::execution::cancelled() {
            return None;
        }
        if x[j] == 0.
            && p.col_lower[j] == 0.
            && (integral_fiber || p.integrality[j] != Integrality::Continuous)
        {
            // For an integral optimal witness, a positive column uses
            // at least one unit. A continuous point with smaller positive
            // values can disappear, but every strictly better integral
            // witness and the incumbent survive both price snapshots.
            let (rows, a) = p.a_matrix.col_slice(j);
            let mut lower = p.cost[j];
            for (&i, &v) in rows.iter().zip(a) {
                lower = (-v).mul_add(y[i], lower).next_down();
            }
            if lower.is_finite() && lower > gap {
                continue;
            }
        }
        kept.push(j);
    }
    Some(kept)
}

/// A few extra constraints may destroy an otherwise integral recourse
/// polytope. Relax a small row set, then *recheck* total unimodularity.
/// This produces a lower-bound problem only. Its optimizer need not
/// satisfy the omitted rows. Never apply its fixings to the original LP.
fn relax_rows(p: &LpProblem) -> Option<(LpProblem, usize)> {
    if p.num_rows > 500_000 || p.num_cols > 500_000 {
        return None;
    }
    let mut width = vec![0usize; p.num_rows];
    let mut excess = vec![0usize; p.num_rows];
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind != Integrality::Continuous {
            continue;
        }
        let (rows, values) = p.a_matrix.col_slice(j);
        if values.iter().any(|c| c.abs() != 1.) {
            return None;
        }
        for &i in rows {
            width[i] += 1;
            excess[i] += usize::from(rows.len() > 2);
        }
    }
    // Prefer rows with the fewest unaffected columns. Keep all rows in place so price vectors remain aligned.
    let mut remove = vec![false; p.num_rows];
    let mut count = 0;
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind != Integrality::Continuous {
            continue;
        }
        let (rows, _) = p.a_matrix.col_slice(j);
        if rows.len() <= 2 {
            continue;
        }
        let mut live = rows.iter().filter(|&&i| !remove[i]).count();
        while live > 2 {
            let &i = rows
                .iter()
                .filter(|&&i| !remove[i])
                .min_by_key(|&&i| (width[i] - excess[i], width[i]))?;
            remove[i] = true;
            count += 1;
            if count > p.num_rows.div_ceil(20).min(64) {
                return None;
            }
            live -= 1;
        }
    }
    if count == 0 {
        return None;
    }
    let mut q = p.clone();
    let mut dst = 0;
    for j in 0..p.num_cols {
        q.a_matrix.col_ptrs[j] = dst;
        let (rows, values) = p.a_matrix.col_slice(j);
        for (&i, &v) in rows.iter().zip(values) {
            if !remove[i] {
                q.a_matrix.row_indices[dst] = i;
                q.a_matrix.values[dst] = v;
                dst += 1;
            }
        }
    }
    q.a_matrix.col_ptrs[p.num_cols] = dst;
    q.a_matrix.row_indices.truncate(dst);
    q.a_matrix.values.truncate(dst);
    for (i, drop) in remove.into_iter().enumerate() {
        if drop {
            q.row_lower[i] = 0.;
            q.row_upper[i] = 0.;
        }
    }
    integral::integral_recourse(&q).then_some((q, count))
}

fn project(p: &LpProblem, kept: &[usize]) -> LpProblem {
    let mut ptr = Vec::with_capacity(kept.len() + 1);
    let mut rows = Vec::new();
    let mut values = Vec::new();
    ptr.push(0);
    for &j in kept {
        let (r, v) = p.a_matrix.col_slice(j);
        rows.extend_from_slice(r);
        values.extend_from_slice(v);
        ptr.push(rows.len());
    }
    let select = |v: &[f64]| kept.iter().map(|&j| v[j]).collect();
    LpProblem {
        name: p.name.clone(),
        num_cols: kept.len(),
        num_rows: p.num_rows,
        a_matrix: CscMatrix {
            col_ptrs: ptr,
            row_indices: rows,
            values,
            nrows: p.num_rows,
            ncols: kept.len(),
        },
        offset: p.offset,
        sense: p.sense,
        col_lower: select(&p.col_lower),
        col_upper: select(&p.col_upper),
        cost: select(&p.cost),
        integrality: kept.iter().map(|&j| p.integrality[j]).collect(),
        row_lower: p.row_lower.clone(),
        row_upper: p.row_upper.clone(),
        row_names: Vec::new(),
        col_names: Vec::new(),
    }
}

/// Try a second presolve after pricing removes a substantial part of
/// the root. A column mapping alone cannot project an arbitrary incumbent
/// through aggregation. Require an exact round trip for this particular
/// seed, as well as feasibility and the same objective in the new model.
fn represolve(
    p: &LpProblem,
    x: &[f64],
    cost: f64,
    end: Instant,
    threads: usize,
) -> Option<(xepa_presolve::PresolveResult, Vec<f64>)> {
    let ps =
        xepa_presolve::Presolver::default().presolve_until_with_threads(p, Some(end), threads)?;
    if ps.infeasible
        || ps.unbounded
        || !ps.reduced.is_mip()
        || (ps.reduced.num_cols == p.num_cols
            && ps.reduced.num_rows == p.num_rows
            && ps.stats.bounds_tightened == 0)
    {
        return None;
    }
    let seed: Vec<_> = ps.col_mapping.iter().map(|&j| x[j]).collect();
    if !heuristics::valid_incumbent(&ps.reduced, &seed)
        || compute_objective(&ps.reduced, &seed) != cost
        || ps.postsolve(&seed) != x
    {
        return None;
    }
    Some((ps, seed))
}

impl MipStats {
    // Preserve the original root relaxation and initial LP time. Charge
    // all subsequent work to the same solve, including rejected restarts.
    fn add_restart(&mut self, child: Self) {
        self.presolve_passes += child.presolve_passes;
        self.presolve_tightenings += child.presolve_tightenings;
        self.presolve_interrupted |= child.presolve_interrupted;
        self.presolve_retries += child.presolve_retries;
        self.nodes_explored += child.nodes_explored;
        self.nodes_pruned += child.nodes_pruned;
        self.nodes_pruned_conflict += child.nodes_pruned_conflict;
        self.cuts_added += child.cuts_added;
        self.heuristic_solutions += child.heuristic_solutions;
        self.lp_solves += child.lp_solves;
        self.branch_probes += child.branch_probes;
        self.probe_reductions += child.probe_reductions;
        self.tree_gmi += child.tree_gmi;
        self.cut_ray_proofs += child.cut_ray_proofs;
        self.inherited_reductions += child.inherited_reductions;
        self.root_columns_removed += child.root_columns_removed;
        self.restart_relaxed_rows += child.restart_relaxed_rows;
        self.root_tightenings += child.root_tightenings;
        self.root_implications += child.root_implications;
        self.root_probes += child.root_probes;
        self.domain_deductions += child.domain_deductions;
        self.learned_clauses += child.learned_clauses;
        self.symmetry_generators += child.symmetry_generators;
        self.tree_cut_rounds += child.tree_cut_rounds;
        self.root_retired += child.root_retired;
        self.cut_candidates += child.cut_candidates;
        self.row_mir_candidates += child.row_mir_candidates;
        self.chord_candidates += child.chord_candidates;
        self.sparse_trials += child.sparse_trials;
        self.sparse_separated += child.sparse_separated;
        self.sparse_time += child.sparse_time;
        self.cut_lp_pivots += child.cut_lp_pivots;
        self.cut_lp_refactors += child.cut_lp_refactors;
        self.cut_lp_factor += child.cut_lp_factor;
        self.cut_lp_time += child.cut_lp_time;
        self.priced_cuts += child.priced_cuts;
        self.cut_gain += child.cut_gain;
        self.projected_covers += child.projected_covers;
        self.root_separation_time += child.root_separation_time;
        self.parallel_batches += child.parallel_batches;
        self.parallel_nodes += child.parallel_nodes;
        self.subtree_nodes += child.subtree_nodes;
        self.neighborhood_nodes += child.neighborhood_nodes;
        self.neighborhood_improvements += child.neighborhood_improvements;
        self.learning.merge(child.learning);
    }
}

impl MipSolver {
    pub(super) fn restart_at_cutoff(
        &mut self,
        start: Instant,
        root: f64,
        schedule: &mut Schedule,
    ) -> Option<MipStatus> {
        let p = self.problem.as_ref();
        if self.restart_depth >= 3
            || p.num_cols < MIN_COLUMNS
            || p.a_matrix.nnz() > 4_000_000
            || self
                .config
                .node_limit
                .saturating_sub(self.stats.nodes_explored)
                < 2
            || self.config.time_limit.saturating_sub(start.elapsed()) < Duration::from_millis(250)
        {
            return None;
        }
        let incumbent = self.best_solution.as_ref()?;
        let prices = self.lp_solver.native_mut()?;
        let y = prices.root_prices.borrow();
        let ordinary = y.survivors(p, &incumbent.x, self.best_objective)?;
        let relaxed = if p.num_cols - ordinary.len() < p.num_cols.div_ceil(4)
            && !integral::integral_recourse(p)
            && self.restart_depth == 0
        {
            relax_rows(p)
        } else {
            None
        };
        let source = relaxed.as_ref().map_or(p, |(q, _)| q);
        let kept = if relaxed.is_some() {
            y.survivors(source, &incumbent.x, self.best_objective)?
        } else {
            ordinary
        };
        drop(y);
        let repeat = std::env::var("XEPA_RESTART_PRESOLVE").as_deref() == Ok("1");
        let required = if repeat {
            p.num_cols.div_ceil(20)
        } else {
            p.num_cols.div_ceil(4)
        };
        if kept.is_empty() || p.num_cols - kept.len() < required {
            return None;
        }
        let compact = project(source, &kept);
        let seed: Vec<f64> = kept.iter().map(|&j| incumbent.x[j]).collect();
        if !compact.is_mip()
            || !heuristics::valid_incumbent(&compact, &seed)
            || compute_objective(&compact, &seed) != self.best_objective
        {
            return None;
        }
        let mut cfg = self.config.clone();
        // The caller charges the current root after processing its result.
        // Reserve its slot even if the child consumes the entire budget.
        cfg.node_limit -= self.stats.nodes_explored + 1;
        let mut reduced = None;
        if repeat {
            let budget = cfg.time_limit.saturating_sub(start.elapsed()) / 20;
            reduced = represolve(
                &compact,
                &seed,
                self.best_objective,
                Instant::now() + budget,
                cfg.threads,
            );
            if let Some((ps, _)) = &reduced {
                self.stats.presolve_passes += ps.stats.passes;
                self.stats.presolve_tightenings += ps.stats.bounds_tightened;
                self.stats.presolve_interrupted |= ps.stats.interrupted;
            } else {
                self.stats.presolve_retries += 1;
            }
        }
        let (model, seed) = match &reduced {
            Some((ps, x)) => (ps.reduced.clone(), x.clone()),
            None => (compact, seed),
        };
        let mut child = Self::with_config(model, cfg);
        child.restart_depth = self.restart_depth + 1;
        child.install_incumbent(seed, self.best_objective);
        let remaining = self.config.time_limit.saturating_sub(start.elapsed());
        let limit = if let Some((_, rows)) = relaxed {
            self.stats.restart_relaxed_rows += rows;
            remaining / 8
        } else {
            remaining
        };
        let result = child.solve_remaining(Instant::now(), limit);
        self.stats.add_restart(result.stats);
        self.stats.root_columns_removed += p.num_cols - kept.len();

        // A failed lift cannot close the root. The caller continues the
        // original search with the remaining time and node budgets.
        let sol = result.solution?;
        let projected = match reduced {
            Some((ps, _)) => ps.postsolve(&sol.x),
            None => sol.x,
        };
        if projected.len() != kept.len() {
            return None;
        }
        let mut x = vec![0.; p.num_cols];
        for (&j, &v) in kept.iter().zip(&projected) {
            x[j] = v;
        }
        let cost = compute_objective(p, &x);
        if !heuristics::valid_incumbent(p, &x)
            || cost != sol.objective
            || cost > self.best_objective
            || !matches!(
                result.status,
                MipStatus::Optimal | MipStatus::TimeLimit | MipStatus::NodeLimit
            )
            || result.lower_bound.is_nan()
            || result.lower_bound > cost
            || root > cost
        {
            return None;
        }
        if limit < remaining && result.status != MipStatus::Optimal {
            // The secondary deadline expired. Resume the full tree with
            // its existing local prices and keep the checked progress.
            schedule.retain(result.lower_bound, cost);
            if cost < self.best_objective {
                self.install_incumbent(x, cost);
            }
            return None;
        }
        self.stats.nodes_explored += 1;
        self.install_incumbent(x, cost);
        // Column elimination preserves the optimum of the source LP
        // with its integrality constraints. Dropping rows can only
        // decrease that optimum. The lifted solution above must satisfy
        // every original row before we can close the gap.
        self.global_lower_bound = schedule.lift(root.max(result.lower_bound), cost);
        Some(result.status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subset(p: &LpProblem, y: &[f64], x: &[f64], cutoff: f64) -> Option<Vec<usize>> {
        super::subset(p, y, x, cutoff, integral::integral_recourse(p))
    }

    #[test]
    fn secondary_bound_survives_queue_changes_without_masking_a_better_incumbent() {
        let mut schedule = Schedule::default();
        for b in [7., 5., f64::NAN, 11., f64::INFINITY] {
            schedule.retain(b, 10.);
        }
        assert_eq!(schedule.lift(1., 10.), 7.);
        assert_eq!(schedule.lift(9., 10.), 9.);
        assert_eq!(schedule.lift(1., 6.), 1.);
        schedule.retain(5., 6.);
        assert_eq!(schedule.lift(1., 6.), 5.);
    }

    #[test]
    fn retries_follow_improvements_and_always_return_the_root_bound() {
        let mut schedule = Schedule::default();
        assert_eq!(schedule.due(None, 0., 1), None);
        assert_eq!(schedule.due(Some(-10.), f64::INFINITY, 0), None);
        assert_eq!(schedule.due(None, 30., 5), Some(-10.));
        assert_eq!(schedule.due(None, 21., 6), None);
        assert_eq!(schedule.due(None, 20., 7), Some(-10.));
        assert_eq!(schedule.due(None, -1., 8), Some(-10.));
        assert_eq!(schedule.due(None, -6., 9), Some(-10.));
        assert_eq!(schedule.due(None, -9., 10), None);
        assert_eq!(schedule.due(None, -11., 11), None);
        let mut late = Schedule::default();
        assert_eq!(late.due(Some(0.), 2., 129), Some(0.));
        assert_eq!(late.due(None, 1., 4096), Some(0.));
        assert_eq!(late.due(None, 0.25, 4097), None);
    }

    fn cover(n: usize) -> LpProblem {
        let mut rows = vec![0, 2, 0, 1, 1, 2];
        let mut columns = vec![0, 0, 1, 1, 2, 2];
        for j in 3..n {
            rows.push(j % 3);
            columns.push(j);
        }
        let mut cost = vec![100.; n];
        cost[..3].fill(1.);
        LpProblem {
            name: "triangle".into(),
            num_cols: n,
            num_rows: 3,
            a_matrix: CscMatrix::from_coo(&rows, &columns, &vec![1.; rows.len()], 3, n),
            cost,
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            integrality: vec![Integrality::Binary; n],
            row_lower: vec![1.; 3],
            row_upper: vec![f64::INFINITY; 3],
            offset: -8.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        }
    }

    #[test]
    fn removing_a_row_cannot_certify_an_infeasible_relaxed_optimizer() {
        // A cheap continuous column covers both demands but a third
        // row forbids it. The seed must survive an unsuccessful lift.
        let mut p = cover(MIN_COLUMNS);
        p.integrality.fill(Integrality::Continuous);
        p.integrality[0] = Integrality::Binary;
        p.cost[0] = 2.;
        p.cost[1] = 1.;
        p.cost[2] = 100.;
        p.offset = 0.;
        p.row_lower = vec![1., 1., f64::NEG_INFINITY];
        p.row_upper = vec![f64::INFINITY, f64::INFINITY, 0.];
        let mut rows = vec![0, 1, 0, 1, 2];
        let mut cols = vec![0, 0, 1, 1, 1];
        for j in 2..p.num_cols {
            rows.push(j % 2);
            cols.push(j);
        }
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &vec![1.; rows.len()], 3, p.num_cols);
        let (q, removed) = relax_rows(&p).unwrap();
        assert_eq!(removed, 1);
        assert!(!integral::integral_recourse(&p));
        assert!(integral::integral_recourse(&q));
        let mut x = vec![0.; p.num_cols];
        x[1] = 1.;
        assert!(heuristics::valid_incumbent(&q, &x));
        assert!(!heuristics::valid_incumbent(&p, &x));
        x.swap(0, 1);
        let mut solver = MipSolver::new(p.clone());
        solver.install_incumbent(x.clone(), 2.);
        solver
            .lp_solver
            .native_mut()
            .unwrap()
            .root_prices
            .borrow_mut()
            .capture(&[0.; 3]);
        assert!(
            solver
                .restart_at_cutoff(Instant::now(), 0., &mut Schedule::default())
                .is_none()
        );
        assert_eq!(solver.stats.restart_relaxed_rows, 1);
        assert_eq!(solver.stats.root_columns_removed, MIN_COLUMNS - 2);
        assert_eq!(solver.best_solution.as_ref().unwrap().x, x);
        // Checking the number of remaining entries is insufficient.
        p.row_lower[0] = 0.5;
        assert!(relax_rows(&p).is_none());
    }

    #[test]
    fn restart_presolve_keeps_an_exact_seed_and_rejects_changed_objectives() {
        // A triangle presolves completely, so exercise a longer odd cycle.
        let mut p = cover(6);
        p.num_rows = 5;
        p.row_lower = vec![1.; 5];
        p.row_upper = vec![f64::INFINITY; 5];
        p.col_upper[5] = 0.;
        p.cost = vec![1.; 6];
        p.a_matrix = CscMatrix::from_coo(
            &[0, 4, 0, 1, 1, 2, 2, 3, 3, 4, 0],
            &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5],
            &[1.; 11],
            5,
            6,
        );
        let mut x = [1., 0., 1., 0., 1., 0.];
        let end = Instant::now() + Duration::from_secs(2);
        let (ps, seed) = represolve(&p, &x, -5., end, 1).unwrap();
        assert_eq!(ps.postsolve(&seed), x);
        assert!(ps.reduced.num_cols < 6);
        assert!(represolve(&p, &x, -4., end, 1).is_none());
        x[5] = 1.;
        assert!(represolve(&p, &x, -5., end, 1).is_none());
    }

    #[test]
    fn independent_global_prices_can_exclude_complementary_columns() {
        let mut p = cover(5);
        p.cost[3..].fill(2.);
        let seed = [1., 1., 1., 0., 0.];
        let mut prices = Prices::default();
        prices.capture(&[1., 0., 0.]);
        // The first price pays for row 0. Only column 4 is excluded.
        assert_eq!(prices.survivors(&p, &seed, -5.).unwrap(), [0, 1, 2, 3]);
        // Corrupt and missing prices must never erase a valid certificate.
        prices.capture(&[f64::NAN; 3]);
        assert_eq!(prices.survivors(&p, &seed, -5.).unwrap(), [0, 1, 2, 3]);
        // The last price pays for row 1. The cut row is ignored.
        let last = [0., 1., 0., -1e20];
        assert_eq!(subset(&p, &last, &seed, -5.).unwrap(), [0, 1, 2, 4]);
        prices.capture(&last);
        assert_eq!(prices.survivors(&p, &seed, -5.).unwrap(), [0, 1, 2]);
    }

    #[test]
    fn every_strict_improvement_and_the_seed_survive() {
        let mut p = cover(8);
        let mut seed = vec![0.; 8];
        seed[..3].fill(1.);
        let mut state = 71_u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) % 17
        };
        let mut removed = 0;
        for _ in 0..512 {
            for c in &mut p.cost {
                *c = draw() as f64 - 6.;
            }
            p.cost[7] = 200.;
            for a in &mut p.a_matrix.values[6..] {
                *a = draw() as f64 - 8.;
            }
            p.row_upper.fill(5.);
            let cutoff = compute_objective(&p, &seed);
            // Arbitrary signs, including invalid or stale cut multipliers.
            let prices: Vec<_> = (0..4).map(|_| (draw() as f64 - 8.) / 5.).collect();
            let mut snapshots = Prices::default();
            snapshots.capture(&prices);
            snapshots.capture(&[prices[1], prices[2], prices[0]]);
            let Some(kept) = snapshots.survivors(&p, &seed, cutoff) else {
                continue;
            };
            removed += p.num_cols - kept.len();
            for mask in 0..256 {
                let x: Vec<_> = (0..8).map(|j| ((mask >> j) & 1) as f64).collect();
                if (x == seed || compute_objective(&p, &x) < cutoff)
                    && heuristics::valid_incumbent(&p, &x)
                {
                    assert!((0..8).all(|j| x[j] == 0. || kept.contains(&j)));
                }
            }
        }
        assert!(removed >= 500);
    }

    #[test]
    fn respect_domains_equal_cost_and_unusable_prices() {
        let mut p = cover(7);
        p.cost[3] = 3.;
        p.integrality[4] = Integrality::Continuous;
        p.col_upper[4] = 0.5; // fractional endpoint invalidates the TU certificate
        p.integrality[5] = Integrality::Integer;
        p.col_lower[5] = -1.;
        p.cost[5] = 0.;
        let x = [1., 1., 1., 0., 0., 0., 0.];
        assert_eq!(subset(&p, &[0.; 3], &x, -5.).unwrap(), [0, 1, 2, 3, 4, 5]);
        for prices in [&[0.][..], &[f64::NAN; 3], &[f64::INFINITY; 3]] {
            assert!(subset(&p, prices, &x, -5.).is_none());
        }
    }

    #[test]
    fn continuous_price_fixings_need_a_common_integral_optimum() {
        let mut p = cover(7);
        p.integrality[3..].fill(Integrality::Continuous);
        p.cost[3..].copy_from_slice(&[4.25, 1.125, 6.75, 10.5]);
        let seed = [1., 1., 1., 0., 0., 0., 0.];
        let mut prices = Prices::default();
        prices.capture(&[0.; 3]);
        prices.capture(&[0.25; 3]);
        assert_eq!(integral::Rounding::detect(&p), integral::Rounding::Off);
        assert!(integral::integral_recourse(&p));
        let survivors = prices.survivors(&p, &seed, -5.).unwrap();
        assert_eq!(survivors, [0, 1, 2, 4]);
        // A fractional improvement using a removed column need not
        // survive. For each integer assignment, check the best completion.
        for mask in 0..8 {
            let mut best = [f64::INFINITY; 2];
            for fill in 0..16 {
                let x: Vec<_> = (0..7)
                    .map(|j| ((mask + 8 * fill) >> j & 1) as f64)
                    .collect();
                if heuristics::valid_incumbent(&p, &x) {
                    let z = compute_objective(&p, &x);
                    best[0] = best[0].min(z);
                    if (0..7).all(|j| x[j] == 0. || survivors.contains(&j)) {
                        best[1] = best[1].min(z);
                    }
                }
            }
            if best[0] < -5. {
                assert_eq!(best[0], best[1]);
            }
        }
        p.row_lower[0] = 0.5;
        assert!(!integral::integral_recourse(&p));
        assert_eq!(prices.survivors(&p, &seed, -5.).unwrap().len(), 7);
        p.row_lower[0] = 1.;
        p.a_matrix.values[p.a_matrix.col_ptrs[3]] = 2.;
        assert!(!integral::integral_recourse(&p));
        assert_eq!(prices.survivors(&p, &seed, -5.).unwrap().len(), 7);
    }

    #[test]
    fn integer_target_retains_improvements_and_reprices_wrong_sign_rows() {
        let mut p = cover(7);
        p.offset = -0.25;
        p.cost[3] = 3.;
        p.cost[4] = 2.;
        let seed = [1., 1., 1., 0., 0., 0., 0.];
        let wrong_sign = [-1e-12, 0., 0.];
        let kept = subset(&p, &wrong_sign, &seed, 2.75).unwrap();
        assert_eq!(kept, [0, 1, 2, 4]);
        assert_eq!(subset(&p, &[0.; 3], &seed, 2.75).unwrap(), kept);
        p.cost[3] = 2.99;
        assert!(subset(&p, &wrong_sign, &seed, 2.75).unwrap().contains(&3));
        p.cost[3] = 3.;
        p.integrality[6] = Integrality::Continuous;
        assert!(subset(&p, &wrong_sign, &seed, 2.75).unwrap().contains(&3));
        p.integrality[6] = Integrality::Binary;
        let mut fractional = seed;
        fractional[1] = 1. - 1e-9;
        assert!(
            subset(&p, &wrong_sign, &fractional, 2.75)
                .unwrap()
                .contains(&3)
        );
    }

    #[test]
    fn restart_preserves_offsets_senses_and_node_budgets() {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            for limit in [1, 2, 3, 64] {
                let mut p = cover(MIN_COLUMNS);
                p.sense = sense;
                let sign = if sense == ObjSense::Maximize { -1. } else { 1. };
                for c in &mut p.cost {
                    *c *= sign;
                }
                let mut solver = MipSolver::new(p.clone());
                solver.config.node_limit = limit;
                solver.config.cuts_enabled = false;
                solver.config.heuristics_enabled = false;
                solver.config.strong_candidates = 0;
                solver.config.conflict_enabled = false;
                solver.config.gap_tolerance = 0.;
                let mut seed = vec![0.; p.num_cols];
                seed[..3].fill(1.);
                assert!(solver.set_start(seed));
                let result = solver.solve();
                let optimum = p.offset + 2. * sign;
                assert!(result.stats.nodes_explored <= limit);
                assert!(result.lower_bound <= optimum && optimum <= result.upper_bound);
                let solution = result.solution.unwrap();
                assert!(heuristics::valid_incumbent(&p, &solution.x));
                assert_eq!(solution.objective, compute_objective(&p, &solution.x));
                if limit == 1 {
                    assert_eq!(result.stats.root_columns_removed, 0);
                } else {
                    assert_eq!(result.stats.root_columns_removed, MIN_COLUMNS - 3);
                }
                if limit == 2 {
                    assert_eq!(result.stats.nodes_explored, 2);
                    assert_eq!(result.status, MipStatus::NodeLimit);
                }
                if limit == 64 {
                    assert_eq!(result.status, MipStatus::Optimal);
                    assert_eq!(solution.objective, optimum);
                }
            }
        }
    }

    #[test]
    fn luby_sequence_and_general_root_restart_policy_work() {
        let seq: Vec<usize> = (1..=15).map(luby).collect();
        assert_eq!(seq, vec![1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]);

        let mut pol = GeneralRestartPolicy::default();
        // < 5% fixed -> no restart
        assert!(!pol.should_restart(10, 100, 3, 10.0, 0));
        // >= 5% fixed (5 of 100) -> fires general root restart #1
        assert!(pol.should_restart(15, 100, 5, 10.0, 0));
        assert_eq!(pol.root_restarts, 1);
        // Luby stagnation restart #2 after 512 nodes with stagnant bound and >= 16 clauses
        assert!(pol.should_restart(15 + 512, 100, 5, 10.0, 20));
        assert_eq!(pol.root_restarts, 2);
        // Respects max_root_restarts cap (3)
        assert!(pol.should_restart(600, 100, 10, 10.0, 20));
        assert_eq!(pol.root_restarts, 3);
        assert!(!pol.should_restart(5000, 100, 50, 10.0, 100));
    }
}
