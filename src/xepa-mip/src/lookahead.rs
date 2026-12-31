//! Budgeted reliability branching. Scores order experiments only.
//! A branch may be discarded only by propagation or a verified LP bound.
use super::*;

/// For reproducible branching experiments, let LP counts and the pivot
/// cap control effort. The solver deadline and cancellation still apply.
pub(super) fn work_budget() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("XEPA_PROBE_WORK").as_deref() == Ok("1"))
}

#[derive(Default)]
pub(super) struct Probe {
    pub bound: Option<f64>,
    pub candidate: Option<Vec<f64>>,
}

impl Probe {
    pub fn pruned() -> Self {
        Self {
            bound: Some(f64::INFINITY),
            candidate: None,
        }
    }
}

pub(super) struct Fathomed;

#[derive(Default)]
pub(super) struct Selection {
    pub candidate: Option<BranchCandidate>,
    pub proofs: Vec<tree::ProbeBound>,
    /// Necessary for any solution improving the current cutoff in this
    /// subtree. A cutoff deduction must never change the global model.
    pub forced: Vec<(usize, f64, f64)>,
}

impl MipSolver {
    fn shortlist(
        &self,
        solution: &[f64],
        preferred: Option<usize>,
        limit: usize,
        learned: bool,
    ) -> Vec<usize> {
        let history = self.branching_rule.reliability_history();
        let prior = history.and_then(|h| h.prior().map(|p| (h, p)));
        let mut ranked = Vec::new();
        for (j, &v) in solution.iter().enumerate() {
            if self.problem.integrality[j] == Integrality::Continuous
                || (v - v.round()).abs() < 1e-6
                || history.is_some_and(|h| !h.uncertain(j))
            {
                continue;
            }
            let score = if preferred == Some(j) {
                f64::INFINITY
            } else {
                let gain =
                    prior.map_or_else(|| (v - v.round()).abs(), |(h, p)| h.probe_score(j, v, p));
                let activity = self.domain.activity.get(&j).copied().unwrap_or_default();
                gain * super::branching::exposure(&self.problem, j)
                    * (1. + 0.25 * activity.ln_1p().min(2.))
            };
            let score = if learned && preferred != Some(j) {
                let p = &self.problem;
                let lo = p.col_lower[j];
                let hi = p.col_upper[j];
                let rank = xepa_core::policy::branch_rank(
                    v,
                    p.a_matrix.col_slice(j).0.len(),
                    p.cost[j],
                    lo,
                    hi,
                );
                // Keep fractionality as the deterministic tie-breaker.
                rank + 1e-12 * (v - v.round()).abs()
            } else {
                score
            };
            ranked.push((j, score));
        }
        let order = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if ranked.len() > limit {
            ranked.select_nth_unstable_by(limit, order);
            ranked.truncate(limit);
        }
        ranked.sort_unstable_by(order);
        ranked.into_iter().map(|(j, _)| j).collect()
    }

    pub(super) fn lookahead(
        &mut self,
        node: &Node,
        solution: &[f64],
        objective: f64,
        fallback: Option<&BranchCandidate>,
        start: &Instant,
        cliques: &mut literals::Cliques,
    ) -> Result<Selection, Fathomed> {
        if self.config.strong_candidates == 0 || fallback.is_none() {
            return Ok(Selection::default());
        }
        let begin = Instant::now();
        let elapsed = start.elapsed();
        // Spend a larger share while probes are producing useful bounds.
        // Amortize scheduling overhead on deep, inexpensive node repairs.
        let hits = self.probe_hits * 4 >= self.stats.branch_probes;
        // Limit total speculative LPs by actual tree work. Use work
        // counts alone on tiny relaxations, where clock noise dominates.
        let used = self.stats.branch_probes;
        let budget =
            128 + (self.stats.nodes_explored as f64).sqrt() as usize * if hits { 16 } else { 6 };
        if used >= budget {
            return Ok(Selection::default());
        }
        let small = self.problem.a_matrix.nnz() <= 256;
        let by_work = work_budget();
        let allowance = if by_work {
            self.config.time_limit.saturating_sub(elapsed)
        } else if small {
            self.config
                .time_limit
                .saturating_sub(elapsed)
                .min(Duration::from_secs(1))
        } else {
            (elapsed / if hits { 5 } else { 12 } + Duration::from_millis(40))
                .saturating_sub(self.probe_time)
                .min(self.config.time_limit.saturating_sub(elapsed) / 20)
                .min(Duration::from_millis(if node.depth <= 2 {
                    250
                } else {
                    100
                }))
        };
        let avg = self.probe_time / self.stats.branch_probes.max(1).min(u32::MAX as usize) as u32;
        let per_pair = (2 * avg).max(Duration::from_micros(1));
        let take = self
            .config
            .strong_candidates
            .min((budget - used).div_ceil(2))
            .min(if small || by_work {
                usize::MAX
            } else {
                (allowance.as_nanos() / per_pair.as_nanos()) as usize
            });
        if take == 0 {
            return Ok(Selection::default());
        }
        let end = begin
            .checked_add(allowance)
            .unwrap_or_else(|| begin + Duration::from_secs(86400));
        let preferred = fallback
            .filter(|_| self.config.probe_history && node.depth > 0)
            .map(|c| c.variable);
        let wide = if node.depth <= 1 && self.native_presolve {
            self.config.metal_rank.min(32)
        } else {
            0
        };
        let learned = node.depth == 0 && std::env::var("XEPA_BRANCH_POLICY").as_deref() == Ok("1");
        let mut vars = self.shortlist(solution, preferred, take.max(wide), learned);
        if !self.sym.ordered_members().is_empty()
            && fallback.is_some_and(|c| !self.sym.ordered(c.variable))
        {
            vars.retain(|&j| !self.sym.ordered(j));
        }
        if wide > take && vars.len() > take {
            metal::rank(
                &self.problem,
                &node.local_bounds,
                &mut vars,
                solution,
                begin + (end - begin) / 3,
            );
        }
        vars.truncate(take);
        let result = self.evaluate_pairs(node, solution, objective, cliques, start, end, &vars);
        self.probe_time += begin.elapsed();
        result
    }

    fn evaluate_pairs(
        &mut self,
        node: &Node,
        solution: &[f64],
        objective: f64,
        cliques: &mut literals::Cliques,
        start: &Instant,
        end: Instant,
        vars: &[usize],
    ) -> Result<Selection, Fathomed> {
        let workers = parallel::worker_limit(&self.problem, self.config.threads);
        let batch = workers.div_ceil(2).clamp(1, 4);
        let mut best = Selection::default();
        let mut misses = 0;
        for group in vars.chunks(batch) {
            if Instant::now() >= end || xepa_core::execution::cancelled() {
                break;
            }
            // Each direction owns its deductions. Watches and globally
            // valid conflict clauses can survive the temporary domain.
            let mut trials = Vec::with_capacity(2 * group.len());
            for &j in group {
                let v = solution[j];
                for branch in [
                    (j, f64::NEG_INFINITY, v.floor()),
                    (j, v.ceil(), f64::INFINITY),
                ] {
                    let mut b = node.local_bounds.to_vec();
                    b.push(branch);
                    let ok = cliques.propagate(&mut b)
                        && (!self.config.conflict_enabled
                            || !self.native_presolve
                            || self.domain.closure(&self.problem, &mut b, true));
                    self.branching_rule.observe_domain(
                        j,
                        b.len() - node.local_bounds.len() - 1,
                        !ok,
                    );
                    trials.push(ok.then_some(b));
                }
            }
            let cuts = self.cut_pool.cuts();
            let mut results = if let Some(lp) = self.lp_solver.native_mut() {
                lp.probes(&trials, cuts, end, workers > 1)
            } else {
                trials
                    .iter()
                    .map(|trial| match trial {
                        Some(b) => Probe {
                            bound: self.lp_solver.probe(&self.problem, b, cuts),
                            candidate: None,
                        },
                        None => Probe::pruned(),
                    })
                    .collect()
            };
            self.stats.branch_probes += results.len();
            for r in &mut results {
                if let Some(x) = r.candidate.take() {
                    let value = compute_objective(&self.problem, &x);
                    if value < self.best_objective {
                        self.update_incumbent(x, value, start);
                    }
                }
            }
            if self.prune(objective) {
                return Err(Fathomed);
            }
            for (&j, pair) in group.iter().zip(results.chunks_exact(2)) {
                let x = solution[j];
                let mut bounds = [None; 2];
                let mut gains = [None; 2];
                let mut pruned = 0;
                for (k, dir) in [BranchDirection::Down, BranchDirection::Up]
                    .into_iter()
                    .enumerate()
                {
                    let Some(v) = pair[k].bound else { continue };
                    if v > objective + 1e-7 {
                        self.probe_hits += 1;
                    }
                    let cutoff = v == f64::INFINITY || (v.is_finite() && self.prune(v));
                    if v.is_finite() && (!cutoff || branching::use_history()) {
                        self.branching_rule.update(j, dir, x, objective, v);
                        gains[k] = Some((v - objective).max(0.));
                    }
                    if cutoff {
                        pruned += 1;
                        bounds[k] = Some(f64::INFINITY);
                    } else if v.is_finite() {
                        bounds[k] = Some(v);
                        // An integer split is exactly representable here:
                        // shortlist excludes integral floating-point values.
                        if v > objective.max(node.lower_bound) + 1e-7 {
                            best.proofs.push(tree::ProbeBound {
                                col: j,
                                floor: x.floor(),
                                down: k == 0,
                                bound: v,
                            });
                        }
                    }
                }
                self.branching_rule.observe_probe(j, x, gains, pruned);
                if pruned == 2 {
                    return Err(Fathomed);
                }
                let score = if pruned > 0 {
                    f64::INFINITY
                } else {
                    let [d, u] = gains.map(|gain| gain.unwrap_or(0.));
                    if branching::use_history() {
                        branching::shifted_product(d, u)
                    } else {
                        d.max(1e-8) * u.max(1e-8)
                    }
                };
                if pruned > 0
                    || (bounds.iter().all(Option::is_some)
                        && best.candidate.as_ref().is_none_or(|b| score > b.score))
                {
                    best.candidate = Some(BranchCandidate {
                        variable: j,
                        value: x,
                        score,
                        down_bound: bounds[0],
                        up_bound: bounds[1],
                    });
                    if pruned > 0 {
                        // Finish this batch: independent rejected directions
                        // imply a conjunction, even if the LP on the other
                        // side of a split timed out.
                        best.forced.push(if bounds[0] == Some(f64::INFINITY) {
                            (j, x.ceil(), f64::INFINITY)
                        } else {
                            (j, f64::NEG_INFINITY, x.floor())
                        });
                    }
                    misses = 0;
                } else {
                    misses += 1;
                }
            }
            let miss_limit = if node.depth <= 2 { 8 } else { 4 };
            if !best.forced.is_empty() || misses >= miss_limit {
                break;
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomposition::Rows;

    #[test]
    fn one_sided_probes_reoptimize_the_current_node() {
        for sign in [-1., 1.] {
            let mut rows = Rows::default();
            rows.add([(0, 2.0 * sign), (1, 1.)], 3., f64::INFINITY);
            rows.add([(2, -2.0 * sign), (3, 1.)], 3., f64::INFINITY);
            rows.add([(4, 2. * sign), (5, 1.)], 3., f64::INFINITY);
            let mut p = rows.model(
                vec![sign, 1.75, -sign, 1.75, sign, 1.75],
                vec![-4., 0., -4., 0., -4., 0.],
                vec![4., 0.25, 4., 0.25, 4., 0.25],
            );
            p.integrality[0] = Integrality::Integer;
            p.integrality[2] = Integrality::Integer;
            p.integrality[4] = Integrality::Integer;
            let mut solver = MipSolver::with_config(
                p,
                MipConfig {
                    heuristics_enabled: false,
                    cuts_enabled: false,
                    conflict_enabled: false,
                    node_limit: 1,
                    ..Default::default()
                },
            );
            let result = solver.solve_without_presolve();
            assert_eq!(result.status, MipStatus::Optimal, "{:?}", solver.stats);
            assert_eq!(solver.stats.nodes_explored, 1);
            // The final feasible direction supplies the incumbent directly.
            assert_eq!(solver.stats.probe_reductions, 2);
            let x = result.solution.unwrap();
            assert_eq!(x.objective, 6.);
            assert_eq!(x.x, vec![2. * sign, 0., -2. * sign, 0., 2. * sign, 0.]);
            assert_eq!(solver.problem.col_lower[0], -4.);
            assert_eq!(solver.problem.col_upper[2], 4.);
        }
    }
}
