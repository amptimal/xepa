//! Deterministic handoff of disjoint subtrees. Every worker returns its
//! unfinished frontier. Restricted neighborhoods can only supply primal points.
mod pool;
mod steal;
use super::*;
pub(super) use pool::Pool;
use rayon::prelude::*;
use std::collections::VecDeque;
use xepa_core::{execution, policy::Context};

pub(super) struct Frontier {
    pub dives: VecDeque<Node>,
    pub(super) exchange: Option<steal::Exchange>,
    pub closed: f64,
    pub unresolved: bool,
    pub best_first: bool,
    pub observations: Vec<(usize, BranchDirection, f64, f64, f64)>,
}
impl Frontier {
    pub fn new() -> Self {
        Self {
            dives: VecDeque::new(),
            exchange: None,
            closed: f64::INFINITY,
            unresolved: false,
            best_first: false,
            observations: Vec::new(),
        }
    }
}

struct Report {
    elapsed: Duration,
    learned: Vec<domain::Clause>,
    rows: Vec<std::sync::Arc<Cut>>,
    new_cuts: Vec<Cut>,
    open: BinaryHeap<Node>,
    frontier: Frontier,
    stats: MipStats,
    improved: Option<MipSolution>,
    status: MipStatus,
    restricted: bool,
}

// A proof worker may have pruned against this exact point. Replay it on
// the coordinator model without a second recourse pass, which could move a
// binding endpoint. Never install a cutoff derived from a failed replay.
fn verified(p: &LpProblem, s: &MipSolution) -> bool {
    s.objective.is_finite()
        && is_integer_feasible(p, &s.x)
        && compute_objective(p, &s.x) == s.objective
}

#[derive(Clone, Copy, Default)]
pub(super) struct Payoff {
    attempts: usize,
    elapsed: Duration,
    progress: f64,
}
impl Payoff {
    fn score(&self) -> f64 {
        if self.attempts == 0 {
            return f64::INFINITY;
        }
        (self.progress + 0.001 / (self.attempts as f64)) / (self.elapsed.as_secs_f64() + 0.01)
    }
}
struct Job {
    node: Node,
    restriction: Restriction,
}
struct Restriction {
    cut: Option<Cut>,
    kind: usize,
    context: Context,
    node_limit: usize,
}
fn neighborhood(tree: &MipSolver, round: usize, budget: usize) -> Option<Job> {
    let p = &tree.problem;
    let x = tree.root_point.as_ref()?;
    let best = tree.best_solution.as_ref().map(|s| &s.x);
    let mut ids: Vec<_> = (0..p.num_cols)
        .filter(|&j| p.integrality[j] != Integrality::Continuous && p.col_lower[j] < p.col_upper[j])
        .collect();
    if ids.len() < 24 {
        return None;
    }
    let partner = best
        .and_then(|y| tree.centers.partner(p, y, round))
        .or(tree.previous.as_deref());
    let context = Context::classify(tree.lns_policy.as_ref().and(best).map(|y| {
        let agree = ids
            .iter()
            .filter(|&&j| (x[j] - y[j].round()).abs() < 1e-6)
            .count();
        (agree, ids.len())
    }));
    let order = if let Some(policy) = &tree.lns_policy {
        policy.order(context)
    } else {
        let mut order = [0, 1, 2, 3, 4, 5];
        order.sort_by(|&i, &j| tree.payoff[j].score().total_cmp(&tree.payoff[i].score()));
        if round % 11 == 10 {
            order.rotate_left((round / 11) % 6);
        }
        order
    };
    for kind in order {
        let limits = |radius| {
            tree.lns_policy.as_ref().map_or((budget, radius), |policy| {
                policy.limits(context, kind, budget, radius)
            })
        };
        let mut bounds = vec![];
        let mut cut = None;
        if kind == 1 {
            // RENS also runs before the first incumbent.
            for &j in &ids {
                let (l, u) = (
                    x[j].floor().max(p.col_lower[j]),
                    x[j].ceil().min(p.col_upper[j]),
                );
                if l > p.col_lower[j] || u < p.col_upper[j] {
                    bounds.push((j, l, u))
                }
            }
        } else {
            let Some(y) = best else { continue };
            match kind {
                0 => {
                    // RINS
                    for &j in &ids {
                        let v = y[j].round();
                        if (v - x[j]).abs() < 1e-6 {
                            bounds.push((j, v, v))
                        }
                    }
                }
                2 | 3 => {
                    let mut columns = vec![];
                    let mut coef = vec![];
                    let mut ones = 0.;
                    for &j in &ids {
                        let v = y[j].round();
                        if p.col_lower[j] == 0. && p.col_upper[j] == 1. {
                            if kind == 2
                                && (x[j] - v).abs() < 1e-6
                                && partner.is_some_and(|s| s[j].round() == v)
                            {
                                bounds.push((j, v, v));
                                continue;
                            }
                            columns.push(j);
                            coef.push(1. - 2. * v);
                            ones += v;
                        } else if kind == 2 {
                            // DINS mirrors the LP point about the incumbent.
                            let a = (2. * x[j] - v).round();
                            bounds.push((
                                j,
                                a.min(v).max(p.col_lower[j]),
                                a.max(v).min(p.col_upper[j]),
                            ));
                        }
                    }
                    if columns.len() >= 4 {
                        let radius = (columns.len() / 8).clamp(2, if kind == 2 { 8 } else { 16 });
                        let radius = limits(radius).1.clamp(1, columns.len() - 1);
                        cut = Some(Cut {
                            indices: columns,
                            coefficients: coef,
                            rhs: radius as f64 - ones,
                            sense: cuts::CutSense::Le,
                            cut_type: cuts::CutType::Cover,
                            efficacy: 1.,
                            age: 0,
                        });
                    }
                }
                4 => {
                    let Some(prev) = partner else { continue };
                    for &j in &ids {
                        let v = y[j].round();
                        if v == prev[j].round() {
                            bounds.push((j, v, v))
                        }
                    }
                }
                _ => {
                    let rank = |j: usize| {
                        let hash = (j as u64)
                            .wrapping_add(1234567 * (round as u64 + 1))
                            .wrapping_mul(6364136223846793005);
                        (hash >> 32) as f64 / (1u64 << 32) as f64
                            + (x[j] - y[j]).abs().min(1.) * 0.6
                    };
                    let free = limits([12, 24, 48, 96][round % 4]).1.min(ids.len() / 2);
                    ids.select_nth_unstable_by(free, |&a, &b| rank(b).total_cmp(&rank(a)));
                    bounds.extend(ids[free..].iter().map(|&j| (j, y[j].round(), y[j].round())));
                }
            }
        }
        if cut.is_none()
            && (bounds.is_empty() || bounds.iter().filter(|(_, l, u)| l == u).count() == ids.len())
        {
            continue;
        }
        return Some(Job {
            node: Node {
                id: usize::MAX,
                parent: None,
                depth: 1,
                lower_bound: tree.global_lower_bound,
                branch_var: None,
                branch_value: 0.,
                branch_dir: BranchDirection::Down,
                local_bounds: bounds.into(),
            },
            restriction: Restriction {
                cut,
                kind,
                context,
                node_limit: limits(0).0,
            },
        });
    }
    None
}
/// A restricted search may discover an incumbent but cannot prune an
/// unrestricted node. Drop its entire frontier, cut pool, learning and
/// dual information even when the local search proves optimality.
pub(super) fn serial(
    tree: &mut MipSolver,
    cliques: &literals::Cliques,
    start: Instant,
    round: usize,
) {
    let done = tree.stats.nodes_explored;
    let room = tree
        .config
        .node_limit
        .saturating_sub(done)
        .saturating_sub(1);
    let elapsed = start.elapsed();
    let allowance = (elapsed / 20)
        .clamp(Duration::from_millis(20), Duration::from_millis(400))
        .min(tree.config.time_limit.saturating_sub(elapsed) / 12);
    if room < 50 || allowance < Duration::from_millis(5) || execution::cancelled() {
        return;
    }
    let Some(job) = neighborhood(tree, round, room.min((done / 4).clamp(100, 500))) else {
        return;
    };
    let Some(history) = tree.branching_rule.reliability_history() else {
        return;
    };
    let Some(parent) = tree.lp_solver.native_mut() else {
        return;
    };
    let mut lp = parent.fork();
    let original = tree.best_objective;
    let Restriction {
        cut,
        kind,
        context,
        node_limit,
    } = job.restriction;
    let node_limit = node_limit.clamp(50, room.min(500));
    let mut cfg = tree.config.clone();
    cfg.node_limit = node_limit;
    cfg.time_limit = allowance;
    cfg.threads = 1;
    cfg.strong_candidates = 0;
    cfg.heuristics_enabled = false;
    cfg.cuts_enabled = false;
    let began = Instant::now();
    lp.limit_deadline(began + allowance);
    lp.set_cutoff(tree.best_solution.as_ref().map(|_| cfg.cutoff(original)));
    let mut child = MipSolver::with_shared_model(
        tree.problem.clone(),
        false,
        tree.rounding,
        cfg,
        Box::new(lp),
    );
    child.branching_rule = Box::new(history.clone());
    child.best_objective = original;
    child.best_solution = tree.best_solution.clone();
    child.cut_pool = match cut {
        Some(c) => tree.cut_pool.restricted(c),
        None => tree.cut_pool.clone(),
    };
    child.domain = tree.domain.clone();
    child.lattice = tree.lattice.clone();
    child.node_queue.push(job.node);
    let status = child.search(
        began,
        &mut cliques.clone(),
        None,
        &mut Frontier::new(),
        true,
        None,
    );
    let count = child.stats.nodes_explored;
    tree.stats.nodes_explored += count;
    tree.stats.neighborhood_nodes += count;
    tree.stats.lp_solves += child.stats.lp_solves;
    let mut gain = 0.;
    if let Some(s) = child.best_solution
        && s.objective < original
        && verified(&tree.problem, &s)
    {
        tree.update_incumbent(s.x, s.objective, &start);
        if tree.best_objective < original {
            tree.stats.neighborhood_improvements += 1;
            gain = if original.is_finite() {
                (original - tree.best_objective) / original.abs().max(1.)
            } else {
                1.
            };
        }
    }
    if let Some(policy) = &mut tree.lns_policy {
        policy.observe(
            context,
            kind,
            gain,
            count,
            node_limit,
            matches!(status, MipStatus::Optimal | MipStatus::Infeasible),
        );
    }
}

// Many interchangeable single-row purchase options per constraint make
// arbitrary integer fixings ineffective. Keep frequent global best-bound
// selection and the original LP epochs for this sparse recourse structure.
pub(super) fn eligible(p: &LpProblem) -> bool {
    let k = p.num_integers();
    !(k < p.num_cols
        && k > 2 * p.num_rows
        && p.integrality.iter().enumerate().all(|(j, kind)| {
            *kind == Integrality::Continuous || p.a_matrix.col_slice(j).0.len() == 1
        }))
}

// A neighborhood has a node budget, but one degenerate LP could otherwise
// block all proof workers until the global deadline. Use the previous proof
// batch as the time scale. Proof nodes always retain the full search limit.
fn neighborhood_budget(proof: Option<Duration>) -> Duration {
    proof
        .unwrap_or(Duration::from_millis(50))
        .saturating_mul(2)
        .clamp(Duration::from_millis(20), Duration::from_millis(750))
}

impl parallel::Epoch {
    /// Return None to keep the narrow-tree strategy. A completed batch
    /// returns true only for a deadline or external cancellation.
    pub(super) fn subtrees(
        &mut self,
        tree: &mut MipSolver,
        cliques: &literals::Cliques,
        dives: &mut VecDeque<Node>,
        closed: &mut f64,
        unresolved: &mut bool,
        start: Instant,
    ) -> Option<bool> {
        let done = tree.stats.nodes_explored;
        let n = parallel::worker_limit(&tree.problem, tree.config.threads);
        // Give watched cover clauses and global cut retirement time to
        // influence the frontier before cloning it into local searches.
        let warmup = if tree.stats.projected_covers >= 64 {
            192
        } else {
            16
        };
        if done < warmup || !tree.native_presolve || tree.node_queue.len() + dives.len() < 2 {
            return None;
        }
        let cap = match tree.config.parallel_mode {
            ParallelMode::Ordered => 16,
            _ => (tree.node_queue.len() + dives.len())
                .saturating_mul(8)
                .div_ceil(n)
                .clamp(32, 512),
        };
        let budget = (tree.config.node_limit.saturating_sub(done) / n).min(cap);
        if n < 2 || tree.node_queue.len() + dives.len() < n || budget < 3 {
            return None;
        }
        if start.elapsed() >= tree.config.time_limit || execution::cancelled() {
            return Some(true);
        }
        let history = tree.branching_rule.reliability_history()?;
        tree.node_queue.extend(dives.drain(..));
        let mut jobs = Vec::with_capacity(n);
        let mut restriction = None;
        if cfg!(feature = "adaptive-lns") && n >= 4 && tree.config.heuristics_enabled {
            tree.lns_policy.get_or_insert_with(Default::default);
        }
        let need_lns = tree.best_solution.is_none()
            || ((tree.stats.neighborhood_nodes == 0
                || tree.stats.parallel_batches.is_multiple_of(2))
                && (!tree.global_lower_bound.is_finite()
                    || (tree.best_objective - tree.global_lower_bound)
                        > 0.005 * tree.best_objective.abs().max(1.0)));
        if n >= 4
            && tree.config.heuristics_enabled
            && need_lns
            && let Some(job) = neighborhood(tree, tree.stats.parallel_batches, budget)
        {
            restriction = Some(job.restriction);
            jobs.push((vec![job.node], true));
        }
        while jobs.len() < n {
            jobs.push((vec![tree.node_queue.pop().unwrap()], false));
        }
        // Spread high-priority open nodes across the proof workers. Keep
        // a single deep dive to reuse a warm basis for primal discovery.
        for _ in 1..budget.min(6) {
            for (nodes, restricted) in &mut jobs[1..] {
                if !*restricted && let Some(node) = tree.node_queue.pop() {
                    nodes.push(node);
                }
            }
        }
        let first = tree.next_node_id;
        tree.next_node_id += 2 * n * budget;
        let native = tree.lp_solver.native_mut().expect("native worker");
        if let Some(i) = self.active_slot.take() {
            std::mem::swap(native, &mut self.sessions[i]);
        }
        while self.sessions.len() < n {
            let session = self
                .sessions
                .first()
                .map_or_else(|| native.fork(), NodeLp::fork);
            self.sessions.push(session);
        }
        self.parents.resize(n, usize::MAX);
        self.parents.fill(usize::MAX);
        let token = execution::token();
        let (p, cfg, cuts, lattice, structured) = (
            &tree.problem,
            &tree.config,
            &tree.cut_pool,
            &tree.lattice,
            tree.structural_search,
        );
        let sym = &tree.sym;
        let separator = &tree.separator;
        let domain = &tree.domain;
        let incumbent = &tree.best_solution;
        let root_point = &tree.root_point;
        let original = tree.best_objective;
        let allowance = neighborhood_budget(self.proof_time);
        let exchanges: Vec<_> = if cfg.parallel_mode == ParallelMode::Steal {
            steal::Exchange::create(n, original)
                .into_iter()
                .map(Some)
                .collect()
        } else {
            (0..n).map(|_| None).collect()
        };
        let rounding = tree.rounding;
        let reports: Vec<_> = self.sessions[..n]
            .par_iter_mut()
            .zip(jobs.into_par_iter().zip(exchanges.into_par_iter()))
            .enumerate()
            .map(|(i, (lp, ((node, restricted), exchange)))| {
                execution::with_stop(token.clone(), || {
                    execution::with_worker(|| {
                        let began = Instant::now();
                        let mut config = cfg.clone();
                        config.node_limit = if restricted {
                            restriction.as_ref().expect("neighborhood job").node_limit
                        } else {
                            budget
                        };
                        config.threads = 1;
                        if restricted {
                            // A restricted LNS sub-MIP is itself a primal heuristic;
                            // avoid firing nested node heuristics inside it.
                            config.heuristics_enabled = false;
                        }
                        config.strong_candidates = if restricted {
                            0
                        } else if node.iter().all(|n| n.depth > 6) {
                            config.strong_candidates.min(2)
                        } else {
                            config.strong_candidates.min(8)
                        };
                        let previous = restricted.then(|| {
                            config.time_limit = config
                                .time_limit
                                .min(began.duration_since(start) + allowance);
                            lp.limit_deadline(began + allowance)
                        });
                        lp.set_cutoff(incumbent.as_ref().map(|_| cfg.cutoff(original)));
                        lp.epoch_pivots.set(0);
                        let mut local = MipSolver::with_shared_model(
                            p.clone(),
                            false,
                            rounding,
                            config,
                            Box::new(std::mem::take(lp)),
                        );
                        // Restricted neighborhood rows are search-local. Only
                        // unrestricted workers may run the native separators.
                        local.native_presolve = !restricted;
                        if !restricted {
                            local.sym = sym.clone();
                            local.separator = separator.clone();
                        }
                        local.domain = domain.clone();
                        local.domain.stats = LearningStats::default();
                        local.best_solution = incumbent.clone();
                        local.best_objective = original;
                        local.root_point = root_point.clone();
                        local.structural_search = structured;
                        local.lattice = lattice.clone();
                        local.next_node_id = first + 2 * i * budget;
                        let cut_prefix = cuts.len();
                        local.cut_pool = match (&restriction, restricted) {
                            (Some(Restriction { cut: Some(c), .. }), true) => {
                                cuts.restricted(c.clone())
                            }
                            _ => cuts.clone(),
                        };
                        local.branching_rule = Box::new(history.clone());
                        local.node_queue.extend(node);
                        let mut frontier = Frontier::new();
                        frontier.best_first = false;
                        if !restricted {
                            frontier.exchange = exchange.map(|x| x.attach(domain, cuts.len()));
                        }
                        let status = local.search(
                            start,
                            &mut cliques.clone(),
                            None,
                            &mut frontier,
                            true,
                            None,
                        );
                        if let Some(exchange) = frontier.exchange.take() {
                            exchange.reclaim(&mut local.node_queue);
                        }
                        local.stats.domain_deductions = local.domain.deductions - domain.deductions;
                        *lp = std::mem::take(local.lp_solver.native_mut().unwrap());
                        local.stats.subtree_pivots = lp.epoch_pivots.get();
                        if let Some(old) = previous {
                            lp.set_deadline(old);
                        }
                        local.stats.learning = local.domain.stats;
                        let new_cuts = if !restricted && local.cut_pool.len() > cut_prefix {
                            local.cut_pool.cuts()[cut_prefix..]
                                .iter()
                                .filter(|c| {
                                    c.cut_type != cuts::CutType::Callback
                                        && c.indices.len() <= 64
                                        && c.efficacy >= 1e-4
                                })
                                .take(64)
                                .cloned()
                                .collect()
                        } else {
                            Vec::new()
                        };
                        Report {
                            rows: local.domain.export_rows(domain.numeric_count()),
                            new_cuts,
                            elapsed: began.elapsed(),
                            learned: local.domain.export(domain.count()),
                            open: local.node_queue,
                            frontier,
                            stats: local.stats,
                            improved: local.best_solution.filter(|s| s.objective < original),
                            status,
                            restricted,
                        }
                    })
                })
            })
            .collect();
        // Restore a live LP before returning to serial processing or a
        // narrower epoch. Ordered collection makes completion order immaterial.
        // Keep private rows away from the coordinator's tableau and probes.
        let slot = usize::from(reports[0].restricted);
        std::mem::swap(native, &mut self.sessions[slot]);
        self.active_slot = Some(slot);
        self.proof_time = reports
            .iter()
            .filter(|r| !r.restricted)
            .map(|r| r.elapsed)
            .max();
        let mut timeout = execution::cancelled() || start.elapsed() >= cfg.time_limit;
        tree.stats.parallel_batches += 1;
        for mut r in reports {
            let count = r.stats.nodes_explored;
            tree.stats.nodes_explored += count;
            tree.stats.parallel_nodes += count;
            tree.stats.lp_solves += r.stats.lp_solves;
            tree.stats.branch_probes += r.stats.branch_probes;
            tree.stats.probe_reductions += r.stats.probe_reductions;
            tree.stats.tree_gmi += r.stats.tree_gmi;
            tree.stats.cut_ray_proofs += r.stats.cut_ray_proofs;
            tree.stats.inherited_reductions += r.stats.inherited_reductions;
            tree.stats.heuristic_solutions += r.stats.heuristic_solutions;
            timeout |= !r.restricted && r.status == MipStatus::TimeLimit;
            if r.improved
                .as_ref()
                .is_some_and(|s| !verified(&tree.problem, s))
            {
                // The local frontier may no longer cover the dispatched
                // roots. Retain the pre-dispatch bound for that entire job.
                if !r.restricted {
                    *closed = closed.min(tree.global_lower_bound);
                    *unresolved = true;
                }
                continue;
            }
            if !r.restricted {
                tree.stats.learning.merge(r.stats.learning);
                // Count generated rows once, even when shared.
                let learned = tree.domain.stats.numeric_learned;
                for c in r.rows {
                    tree.domain.accept(c);
                }
                tree.domain.stats.numeric_learned = learned;
                for c in r.learned {
                    tree.domain.add(&tree.problem, c);
                }
                let n_cols = tree.problem.num_cols;
                for c in r.new_cuts {
                    if !tree.cut_pool.is_full() && tree.cut_pool.add(c, n_cols) {
                        tree.stats.cuts_added += 1;
                    }
                }
                tree.stats.domain_deductions += r.stats.domain_deductions;
                tree.stats.subtree_nodes += count;
                tree.stats.stolen_nodes += r.stats.stolen_nodes;
                tree.stats.subtree_pivots += r.stats.subtree_pivots;
                tree.stats.incumbent_receives += r.stats.incumbent_receives;
                tree.stats.proof_receives += r.stats.proof_receives;
                for (j, dir, v, lb, obj) in r.frontier.observations {
                    tree.branching_rule.update(j, dir, v, lb, obj);
                }
                tree.stats.nodes_pruned += r.stats.nodes_pruned;
                tree.stats.nodes_pruned_conflict += r.stats.nodes_pruned_conflict;
                *closed = closed.min(r.frontier.closed);
                *unresolved |= r.frontier.unresolved;
                tree.node_queue.append(&mut r.open);
                tree.node_queue.extend(r.frontier.dives);
            } else {
                tree.stats.neighborhood_nodes += count;
                if let Some(Restriction {
                    kind,
                    context,
                    node_limit: cap,
                    ..
                }) = &restriction
                {
                    let gain = r.improved.as_ref().map_or(0., |s| {
                        if original.is_finite() {
                            (original - s.objective) / original.abs().max(1.)
                        } else {
                            1.
                        }
                    });
                    if let Some(policy) = &mut tree.lns_policy {
                        let exhausted =
                            matches!(r.status, MipStatus::Optimal | MipStatus::Infeasible);
                        policy.observe(*context, *kind, gain, count, *cap, exhausted);
                    } else {
                        let arm = &mut tree.payoff[*kind];
                        arm.attempts += 1;
                        arm.elapsed += r.elapsed;
                        arm.progress += gain;
                    }
                }
            }
            if let Some(s) = r.improved {
                let old = tree.best_objective;
                tree.install_incumbent(s.x, s.objective);
                if r.restricted && tree.best_objective < old {
                    tree.stats.neighborhood_improvements += 1;
                }
            }
        }
        tree.global_lower_bound = tree
            .node_queue
            .peek()
            .map_or(f64::INFINITY, |n| n.lower_bound)
            .min(*closed)
            .min(tree.best_objective);
        tree.lp_solver.set_cutoff(
            tree.best_solution
                .as_ref()
                .map(|_| tree.config.cutoff(tree.best_objective)),
        );
        Some(timeout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restricted_cuts_survive_parallelism_filter_without_changing_global_pool() {
        let row = Cut {
            indices: vec![0, 1],
            coefficients: vec![1., 1.],
            rhs: 1.,
            sense: cuts::CutSense::Le,
            efficacy: 1.,
            cut_type: cuts::CutType::Cover,
            age: 0,
        };
        let mut global = CutPool::new(1);
        assert!(global.add(row.clone(), 2));
        let local = global.restricted(Cut { rhs: 0., ..row });
        assert_eq!(global.len(), 1);
        assert_eq!(local.len(), 2);
        assert_eq!(local.cuts()[0].rhs, 1.);
        assert_eq!(local.cuts()[1].rhs, 0.);
        assert_eq!(
            neighborhood_budget(Some(Duration::ZERO)),
            Duration::from_millis(20)
        );
        assert_eq!(
            neighborhood_budget(Some(Duration::MAX)),
            Duration::from_millis(750)
        );
    }

    #[test]
    fn restricted_serial_search_returns_only_checked_points_and_charges_node_budget() {
        let mut text = String::from("NAME t\nROWS\n N obj\n G cover\nCOLUMNS\n");
        for j in 0..30 {
            text.push_str(&format!(" x{j} obj 1 cover 1\n"));
        }
        text.push_str("RHS\n rhs cover 1\nBOUNDS\n");
        for j in 0..30 {
            text.push_str(&format!(" BV b x{j}\n"));
        }
        text.push_str("ENDATA\n");
        let p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(&text).unwrap());
        let mut tree = MipSolver::new(p);
        tree.lns_policy = Some(Default::default());
        tree.install_incumbent(vec![1.; 30], 30.);
        tree.global_lower_bound = 0.;
        let r = tree.lp_solver.solve_node(&tree.problem, &[], &[]);
        assert_eq!(r.status, LpStatus::Optimal);
        tree.root_point = Some(r.solution);
        tree.config.time_limit = Duration::from_secs(10);
        tree.config.node_limit = 50;
        let start = Instant::now() - Duration::from_secs(1);
        let cliques = Default::default();
        serial(&mut tree, &cliques, start, 0);
        assert_eq!(tree.stats.nodes_explored, 0);
        tree.config.node_limit = 51;
        serial(&mut tree, &cliques, start, 0);
        assert_eq!(tree.stats.neighborhood_improvements, 1);
        assert!((1..=50).contains(&tree.stats.neighborhood_nodes));
        assert_eq!(tree.stats.nodes_explored, tree.stats.neighborhood_nodes);
        assert_eq!(tree.best_objective, 1.);
        assert_eq!(tree.global_lower_bound, 0.);
        assert!(tree.node_queue.is_empty());
        assert_eq!(tree.cut_pool.len(), 0);
        assert!(verified(
            &tree.problem,
            tree.best_solution.as_ref().unwrap()
        ));
    }

    #[test]
    fn reject_inconsistent_worker_cutoffs() {
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G required\nCOLUMNS\n x obj 3 required 1\nRHS\n rhs required 1\nBOUNDS\n BV b x\nENDATA\n"
        ).unwrap());
        let mut s = MipSolution {
            x: vec![1.],
            objective: 3.,
            node_count: 1,
            gap: 0.,
        };
        assert!(verified(&p, &s));
        s.objective = 2.;
        assert!(!verified(&p, &s));
        s.objective = 0.;
        s.x[0] = 0.;
        assert!(!verified(&p, &s));
    }
}
