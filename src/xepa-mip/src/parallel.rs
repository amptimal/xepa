//! Parallel relaxation epochs with serial, ordered commitment. The coordinator
//! owns all proof state. No worker ever prunes a sibling or publishes a cut.
use super::*;
use rayon::prelude::*;
use std::collections::VecDeque;
use xepa_core::execution;

#[derive(Default)]
pub(super) struct Epoch {
    pub(super) sessions: Vec<NodeLp>,
    pub(super) active_slot: Option<usize>,
    pub(super) parents: Vec<usize>,
    pub(super) proof_time: Option<Duration>,
    pending: VecDeque<(Node, LpRelaxResult, usize)>,
}

/// Splitting the first plunge loses the coordinator's warm basis and
/// delays its branch feedback. Keep that session while almost every
/// processed node still contributes two children. Bound the delay even
/// on a completely flat relaxation. Once a batch starts, never re-enter
/// warmup with pending LPs or borrowed worker sessions.
pub(super) fn ready(processed: usize, open: usize, batches: usize, warmup: bool) -> bool {
    if batches > 0 || !warmup {
        return true;
    }
    processed >= 2048 || (processed >= 64 && open < processed - processed / 8)
}

pub(super) fn minimum(nodes: &VecDeque<Node>) -> f64 {
    nodes
        .iter()
        .map(|n| n.lower_bound)
        .fold(f64::INFINITY, f64::min)
}

impl Epoch {
    pub(super) fn len(&self) -> usize {
        self.pending.len()
    }

    // Results waiting for commitment still represent open subtrees.
    pub(super) fn bound(&self) -> f64 {
        self.pending
            .iter()
            .map(|e| e.0.lower_bound)
            .fold(f64::INFINITY, f64::min)
    }

    pub(super) fn take(&mut self, tree: &mut MipSolver) -> Option<(Node, LpRelaxResult)> {
        let (node, lp, i) = self.pending.pop_front()?;
        let active = tree.lp_solver.native_mut().expect("native epoch");
        if let Some(slot) = self.active_slot.replace(i) {
            std::mem::swap(active, &mut self.sessions[slot]);
        }
        std::mem::swap(active, &mut self.sessions[i]);
        active.set_cutoff(
            tree.best_solution
                .as_ref()
                .map(|_| tree.config.cutoff(tree.best_objective)),
        );
        Some((node, lp))
    }

    /// Start from the first selected node and request more from the same heap.
    /// Batch size is limited by remaining node allowance and replica memory.
    pub(super) fn start(
        &mut self,
        tree: &mut MipSolver,
        first: &Node,
        cliques: &mut literals::Cliques,
        dives: &mut VecDeque<Node>,
    ) -> Option<LpRelaxResult> {
        if tree.config.threads <= 1
            || first.depth == 0
            || (tree.node_queue.is_empty() && dives.is_empty())
        {
            return None;
        }
        let count = worker_limit(&tree.problem, tree.config.threads)
            .min(
                tree.config
                    .node_limit
                    .saturating_sub(tree.stats.nodes_explored),
            )
            .min(tree.node_queue.len() + dives.len() + 1);
        if count < 2 || tree.lp_solver.native_mut().is_none() {
            return None;
        }
        let mut jobs = Vec::with_capacity(count);
        jobs.push(first.clone());
        while jobs.len() < count {
            let Some(mut n) = dives.pop_front().or_else(|| tree.node_queue.pop()) else {
                break;
            };
            if tree.prune(n.lower_bound) {
                tree.stats.nodes_pruned += 1;
                continue;
            }
            if !tree.sym.fix(n.local_bounds.append_to())
                || !cliques.propagate(n.local_bounds.append_to())
            {
                tree.stats.nodes_pruned_conflict += 1;
                continue;
            }
            if tree.config.conflict_enabled && !tree.propagate_node(&mut n) {
                tree.stats.nodes_pruned_conflict += 1;
                continue;
            }
            jobs.push(n);
        }
        let size = jobs.len();
        if size < 2 {
            return None;
        }
        let p = &tree.problem;
        let active = tree.lp_solver.native_mut().unwrap();
        // The previous epoch leaves exactly one empty slot. Return its
        // last live session before dispatching the new batch.
        let slot = self.active_slot.take().unwrap_or(0);
        if self.sessions.is_empty() {
            self.sessions.push(NodeLp::default());
            self.parents.push(first.parent.unwrap_or(usize::MAX));
        }
        std::mem::swap(active, &mut self.sessions[slot]);
        while self.sessions.len() < size {
            self.sessions.push(self.sessions[0].fork());
            self.parents.push(usize::MAX);
        }
        // Prefer the parent's warm basis for each local dive. Assignment
        // order is independent of which Rayon worker finishes first.
        for (i, node) in jobs.iter().enumerate() {
            if let Some(pos) = self.parents[i..]
                .iter()
                .position(|&id| Some(id) == node.parent)
            {
                self.parents.swap(i, i + pos);
                self.sessions.swap(i, i + pos);
            }
            self.parents[i] = node.id;
        }
        let cuts = tree.cut_pool.cuts();
        let cutoff = tree
            .best_solution
            .as_ref()
            .map(|_| tree.config.cutoff(tree.best_objective));
        let token = execution::token();
        let results: Vec<_> = self.sessions[..size]
            .par_iter_mut()
            .zip(jobs.into_par_iter())
            .enumerate()
            .map(|(i, (lp, n))| {
                execution::with_stop(token.clone(), || {
                    execution::with_worker(|| {
                        lp.set_cutoff(cutoff);
                        let result = lp.solve_node(p, &n.local_bounds, cuts);
                        (n, result, i)
                    })
                })
            })
            .collect();
        self.pending.extend(results);
        tree.stats.parallel_batches += 1;
        tree.stats.parallel_nodes += size;
        tree.stats.lp_solves += size;
        self.take(tree).map(|(_, lp)| lp)
    }
}

// Conservative admission estimate, not a limit on sparse factor fill.
pub(super) fn worker_limit(p: &LpProblem, requested: usize) -> usize {
    let bytes = p
        .a_matrix
        .nnz()
        .saturating_mul(160)
        .saturating_add((p.num_rows + p.num_cols).saturating_mul(640))
        .max(1);
    requested.min(32).min((1usize << 30) / bytes).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;
    #[test]
    fn splitting_preserves_the_first_dive_but_cannot_starve_workers() {
        assert!(!ready(63, 2, 0, true));
        assert!(ready(64, 55, 0, true));
        assert!(!ready(64, 56, 0, true));
        assert!(!ready(2047, 2048, 0, true));
        assert!(ready(2048, 2049, 0, true));
        assert!(ready(100, 101, 1, true));
        assert!(ready(2, 3, 0, false));
    }

    fn packing(seed: usize) -> LpProblem {
        let n = 9;
        let rows: Vec<_> = (0..n).flat_map(|_| 0..3).collect();
        let cols: Vec<_> = (0..n).flat_map(|i| [i; 3]).collect();
        let vals: Vec<_> = (0..3 * n)
            .map(|i| 1. + ((i * 13 + seed * (i + 1)) % 7) as f64)
            .collect();
        LpProblem {
            name: "packing".into(),
            num_rows: 3,
            num_cols: n,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, 3, n),
            cost: (0..n)
                .map(|j| -1. - ((j * 19 + seed * 3) % 13) as f64)
                .collect(),
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: vec![f64::NEG_INFINITY; 3],
            row_upper: vec![13.5, 14.25, 15.5],
            offset: 4.25,
            sense: if seed % 2 == 0 {
                ObjSense::Minimize
            } else {
                ObjSense::Maximize
            },
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary; n],
        }
    }

    #[test]
    fn parallel_search_and_interrupted_bounds_match_enumeration() {
        execution::run(4, || {
            for parallel_mode in [
                ParallelMode::Ordered,
                ParallelMode::Adaptive,
                ParallelMode::Steal,
            ] {
                let mut batches = 0;
                let mut subtrees = 0;
                for seed in 0..24 {
                    let mut p = packing(seed);
                    let sign = if p.sense == ObjSense::Minimize {
                        1.
                    } else {
                        -1.
                    };
                    for c in &mut p.cost {
                        *c *= sign;
                    }
                    let optimum = sign
                        * (0..512)
                            .map(|m| (0..9).map(|j| ((m >> j) & 1) as f64).collect::<Vec<_>>())
                            .filter(|x| is_integer_feasible(&p, x))
                            .map(|x| sign * compute_objective(&p, &x))
                            .fold(f64::INFINITY, f64::min);
                    for (limit, probes) in [
                        (2, 0),
                        (5, 0),
                        (12, 0),
                        (31, 0),
                        (67, 0),
                        (10000, 0),
                        (10000, 3),
                    ] {
                        let result = MipSolver::with_config(
                            p.clone(),
                            MipConfig {
                                threads: 4,
                                parallel_mode,
                                node_limit: limit,
                                strong_candidates: probes,
                                heuristics_enabled: false,
                                cuts_enabled: false,
                                gap_tolerance: 0.,
                                ..Default::default()
                            },
                        )
                        .solve_without_presolve();
                        batches += result.stats.parallel_batches;
                        subtrees += result.stats.subtree_nodes;
                        assert!(result.stats.nodes_explored <= limit);
                        assert!(
                            result.lower_bound <= optimum + 1e-6
                                && result.upper_bound >= optimum - 1e-6,
                            "seed={seed} limit={limit} optimum={optimum} {result:?}"
                        );
                        if limit == 10000 || result.status == MipStatus::Optimal {
                            assert_eq!(result.status, MipStatus::Optimal, "seed={seed} {result:?}");
                            assert!((result.solution.unwrap().objective - optimum).abs() < 1e-6);
                        }
                    }
                }
                assert!(batches > 24);
                assert!(subtrees > 0);
            }
        })
        .unwrap()
    }

    #[test]
    fn cancelled_root_cannot_claim_a_proof() {
        execution::with_stop(
            Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                true,
            ))),
            || {
                let result = MipSolver::new(packing(0)).solve();
                assert_eq!(result.status, MipStatus::TimeLimit);
                assert_eq!(result.stats.nodes_explored, 0);
            },
        );
    }
    fn disjoint_packing() -> LpProblem {
        // Eight independent packing rows. In each, the relaxation can take
        // 1.5 units but at most one binary can be selected. The optimum is
        // known without enumerating 2^24 points.
        let mut p = packing(0);
        let n = 24;
        p.num_cols = n;
        p.num_rows = 8;
        p.cost = vec![-1.; n];
        p.offset = 0.;
        p.col_lower = vec![0.; n];
        p.col_upper = vec![1.; n];
        p.row_lower = vec![f64::NEG_INFINITY; 8];
        p.row_upper = vec![3.; 8];
        p.integrality = vec![Integrality::Binary; n];
        p.a_matrix = CscMatrix::from_coo(
            &(0..n).map(|i| i / 3).collect::<Vec<_>>(),
            &(0..n).collect::<Vec<_>>(),
            &vec![2.; n],
            8,
            n,
        );
        p
    }

    #[test]
    fn expired_neighborhood_does_not_end_a_proof_batch() {
        execution::run(4, || {
            let mut t = MipSolver::with_config(
                disjoint_packing(),
                MipConfig {
                    threads: 4,
                    cuts_enabled: false,
                    conflict_enabled: false,
                    ..Default::default()
                },
            );
            t.stats.nodes_explored = 30;
            t.next_node_id = 4;
            // One integral root value allows a RENS job in slot zero.
            let mut x = vec![0.5; 24];
            x[0] = 0.;
            t.root_point = Some(x);
            for id in 0..4 {
                t.node_queue.push(Node {
                    id,
                    depth: 2,
                    lower_bound: -12.,
                    parent: Some(0),
                    branch_var: None,
                    branch_value: 0.,
                    branch_dir: BranchDirection::Up,
                    local_bounds: (0..2)
                        .map(|j| {
                            let v = ((id >> j) & 1) as f64;
                            (j, v, v)
                        })
                        .collect(),
                });
            }
            let mut epoch = Epoch::default();
            epoch.sessions.resize_with(4, NodeLp::default);
            epoch.sessions[0].set_deadline(Some(Instant::now()));
            let mut f = subtree::Frontier::new();
            let stop = epoch.subtrees(
                &mut t,
                &Default::default(),
                &mut f.dives,
                &mut f.closed,
                &mut f.unresolved,
                Instant::now(),
            );
            assert_eq!(stop, Some(false));
            assert_eq!(epoch.active_slot, Some(1));
            assert!(t.stats.subtree_nodes > 0);
            assert_eq!(t.stats.neighborhood_nodes, 0);
            assert!(t.global_lower_bound <= -8.);
        })
        .unwrap();
    }

    #[test]
    fn restricted_search_cannot_change_the_proof_or_exceed_the_budget() {
        let p = disjoint_packing();
        let n = p.num_cols;
        let run = |threads, cap| {
            execution::run(threads, || {
                let mut t = MipSolver::with_config(
                    p.clone(),
                    MipConfig {
                        threads: 4,
                        node_limit: cap,
                        cuts_enabled: false,
                        gap_tolerance: 0.,
                        ..Default::default()
                    },
                );
                t.structural_search = true;
                let x: Vec<_> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
                t.update_incumbent(x, -8., &Instant::now());
                let r = t.solve_without_presolve();
                assert_eq!(r.status, MipStatus::NodeLimit, "{r:?}");
                assert!(r.lower_bound <= -8. && r.upper_bound == -8.);
                assert!(r.stats.nodes_explored <= cap);
                assert!(r.stats.subtree_nodes > 0 && r.stats.neighborhood_nodes > 0);
                assert!(
                    r.stats.subtree_nodes + r.stats.neighborhood_nodes <= r.stats.nodes_explored
                );
                (
                    r.stats.nodes_explored,
                    r.lower_bound,
                    r.stats.neighborhood_nodes,
                )
            })
            .unwrap()
        };
        for cap in [51, 109, 254] {
            assert_eq!(run(2, cap), run(4, cap));
        }
    }

    #[test]
    fn deadline_during_worker_dispatch_restores_the_entire_frontier() {
        execution::run(4, || {
            let mut t = MipSolver::with_config(
                packing(0),
                MipConfig {
                    threads: 4,
                    ..Default::default()
                },
            );
            t.stats.nodes_explored = 30;
            t.next_node_id = 16;
            // Expire the node LPs while the coordinator still has time.
            t.lp_solver.set_deadline(Some(Instant::now()));
            let mut state = subtree::Frontier::new();
            for id in 0..16 {
                let node = Node {
                    id,
                    depth: 4,
                    lower_bound: -100. - id as f64,
                    parent: Some(0),
                    branch_var: None,
                    branch_value: 0.,
                    branch_dir: BranchDirection::Up,
                    local_bounds: (0..4)
                        .map(|j| {
                            let b = ((id >> j) & 1) as f64;
                            (j, b, b)
                        })
                        .collect(),
                };
                if id == 15 {
                    state.dives.push_back(node)
                } else {
                    t.node_queue.push(node)
                }
            }
            let status = t.search(
                Instant::now(),
                &mut Default::default(),
                None,
                &mut state,
                false,
                None,
            );
            assert_eq!(status, MipStatus::TimeLimit);
            assert_eq!(t.global_lower_bound, -115.);
            assert_eq!(t.stats.parallel_batches, 1);
            assert_eq!(t.stats.nodes_explored, 30);
            let mut ids: Vec<_> = t.node_queue.into_iter().map(|n| n.id).collect();
            ids.sort_unstable();
            assert_eq!(ids, (0..16).collect::<Vec<_>>());
        })
        .unwrap();
    }
}
