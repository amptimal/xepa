//! Diverse, bounded root work on one immutable minimization model.
//! Workers return proposals. Only the coordinator may install a bound,
//! accept an incumbent or add a row to the global cut pool.
use super::*;
use rayon::prelude::*;
use xepa_core::{certificate::affine_support, execution};
use xepa_simplex::{DualSimplexSolver, SimplexConfig, SimplexStatus};

#[derive(Default)]
struct Report {
    candidate: Option<Vec<f64>>,
    support: Option<f64>,
    cuts: Vec<Cut>,
    bounds: Vec<(usize, f64, f64)>,
    solves: usize,
}

fn expired(end: Instant) -> bool {
    execution::cancelled() || Instant::now() >= end
}

fn separate(p: &LpProblem, cfg: &MipConfig, end: Instant, interior: bool) -> Report {
    let mut report = Report::default();
    let seconds = end.saturating_duration_since(Instant::now()).as_secs_f64();
    let (x, y) = if interior {
        let Some((x, y, _)) = root_barrier::point(p, seconds) else {
            return report;
        };
        (x, y)
    } else {
        report.solves = 1;
        let result = DualSimplexSolver::new(SimplexConfig {
            time_limit: seconds * 0.7,
            use_presolve: true,
            ..Default::default()
        })
        .solve_lp(p);
        if result.status != SimplexStatus::Optimal {
            return report;
        }
        (result.x, result.y)
    };
    report.solves = 1;
    if expired(end) {
        return report;
    }
    // Reprice using every original row and both variable endpoints.
    report.support = affine_support(p, &y, &[], false).map(|v| v.0);
    if cfg.cuts_enabled && cfg.root_cut_rounds > 0 && !expired(end) {
        let sep = cmir::CmirSeparator::new(p);
        report.cuts = sep.separate(p, &x, 24);
        if !expired(end) {
            if interior {
                report.cuts.extend(patterns::separate(p, &sep.csr, &x, end));
            } else {
                report
                    .cuts
                    .extend(CoverCutGenerator::new().separate(p, &x, &sep.csr));
            }
        }
        report.cuts = MipSolver::rank_cuts(report.cuts, &x, true);
    }
    if cfg.heuristics_enabled && !expired(end) {
        report.candidate = if heuristics::valid_incumbent(p, &x) {
            Some(x)
        } else {
            trail::portfolio(
                p,
                Some(&x),
                end.saturating_duration_since(Instant::now()),
                f64::INFINITY,
            )
        };
    }
    report
}

// Exact LP probes on wide general integers complement propagation on
// binary domains. The LP objective or status alone never tightens a box.
fn extrema(p: &LpProblem, end: Instant) -> Report {
    let mut report = Report::default();
    let a = &p.a_matrix;
    let mut vars: Vec<_> = (0..p.num_cols)
        .filter(|&j| {
            p.integrality[j] != Integrality::Continuous
                && p.col_upper[j] - p.col_lower[j] > 1.
                && a.col_ptrs[j + 1] > a.col_ptrs[j]
        })
        .collect();
    vars.sort_unstable_by_key(|&j| (std::cmp::Reverse(a.col_ptrs[j + 1] - a.col_ptrs[j]), j));
    let mut cost = vec![0.; p.num_cols];
    for j in vars.into_iter().take(8) {
        let (mut l, mut u) = (p.col_lower[j], p.col_upper[j]);
        for sign in [1i8, -1] {
            if expired(end) {
                return report;
            }
            cost[j] = sign as f64;
            let r = DualSimplexSolver::new(SimplexConfig {
                time_limit: end.saturating_duration_since(Instant::now()).as_secs_f64(),
                max_iterations: 512,
                ..Default::default()
            })
            .solve(
                p.num_rows,
                p.num_cols,
                &a.col_ptrs,
                &a.row_indices,
                &a.values,
                &cost,
                &p.col_lower,
                &p.col_upper,
                &p.row_lower,
                &p.row_upper,
            );
            cost[j] = 0.;
            report.solves += 1;
            if let Some(b) = metal::lower_bound(p, j, sign, &r.y) {
                if sign > 0 {
                    l = l.max(b.ceil());
                } else {
                    u = u.min((-b).floor());
                }
            }
        }
        if l <= u && (l > p.col_lower[j] || u < p.col_upper[j]) {
            report.bounds.push((j, l, u));
        }
    }
    report
}

pub(super) fn prepare(tree: &mut MipSolver, start: Instant) {
    let p = &tree.problem;
    let cfg = &tree.config;
    if cfg.threads < 4
        || cfg.node_limit == 0
        || cfg.time_limit < Duration::from_secs(3)
        || p.num_cols < 96
        || p.num_rows < 64
        || p.num_cols.max(p.num_rows) > 65536
        || p.a_matrix.nnz() > 500_000
        || execution::cancelled()
    {
        return;
    }
    let budget = (cfg.time_limit.saturating_sub(start.elapsed()) / 20).min(Duration::from_secs(4));
    let end = Instant::now() + budget;
    let token = execution::token();
    let work = || {
        (0..4)
            .into_par_iter()
            .map(|i| {
                execution::with_stop(token.clone(), || {
                    if expired(end) {
                        return Report::default();
                    }
                    match i {
                        0 => separate(p, cfg, end, false),
                        1 => separate(p, cfg, end, true),
                        2 => extrema(p, end),
                        _ if cfg.heuristics_enabled => Report {
                            candidate: trail::portfolio(
                                p,
                                None,
                                end.saturating_duration_since(Instant::now()),
                                f64::INFINITY,
                            ),
                            ..Default::default()
                        },
                        _ => Report::default(),
                    }
                })
            })
            .collect::<Vec<_>>()
    };
    let reports = if rayon::current_thread_index().is_some() && rayon::current_num_threads() >= 4 {
        work()
    } else {
        let Ok(v) = execution::run(4, work) else {
            return;
        };
        v
    };
    if execution::cancelled() {
        return;
    }
    for r in reports {
        tree.stats.lp_solves += r.solves;
        tree.stats.portfolio_lps += r.solves;
        if let Some(x) = r.candidate
            && heuristics::valid_incumbent(&tree.problem, &x)
        {
            let cost = compute_objective(&tree.problem, &x);
            if cost.is_finite() && cost < tree.best_objective {
                tree.update_incumbent(x, cost, &start);
                tree.stats.heuristic_solutions += 1;
            }
        }
        if let Some(v) = r.support
            && v.is_finite()
            && v <= tree.best_objective
        {
            tree.global_lower_bound = tree.global_lower_bound.max(v);
        }
        for (j, l, u) in r.bounds {
            if tree
                .best_solution
                .as_ref()
                .is_some_and(|s| s.x[j] < l || s.x[j] > u)
            {
                continue;
            }
            let p = std::sync::Arc::make_mut(&mut tree.problem);
            p.col_lower[j] = l;
            p.col_upper[j] = u;
            tree.stats.root_tightenings += 1;
        }
        for row in r.cuts {
            if tree.cut_pool.is_full() {
                break;
            }
            if tree
                .best_solution
                .as_ref()
                .is_some_and(|s| row.violation(&s.x) > 1e-7)
            {
                continue;
            }
            if tree.cut_pool.add(row, tree.problem.num_cols) {
                tree.stats.cuts_added += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomposition::Rows;

    #[test]
    fn pooled_bounds_and_candidates_preserve_the_integer_optimum() {
        let mut rows = Rows::default();
        // Repeated blocks with a variable taking the values 2,3,4 and
        // a free choice of an independent binary variable.
        for i in 0..64 {
            rows.add([(i, 2.)], 3., 9.);
        }
        let mut p = rows.model(vec![1.; 128], vec![0.; 128], vec![10.; 128]);
        p.integrality.fill(Integrality::Integer);
        p.col_upper[64..].fill(1.);
        p.offset = -41.;
        let mut tree = MipSolver::with_config(
            p,
            MipConfig {
                threads: 4,
                ..Default::default()
            },
        );
        prepare(&mut tree, Instant::now());
        assert!(tree.stats.root_tightenings > 0);
        assert_eq!(
            (tree.problem.col_lower[0], tree.problem.col_upper[0]),
            (2., 4.)
        );
        assert!(tree.global_lower_bound <= 87.);
        let solution = tree.solve_without_presolve();
        assert_eq!(solution.status, MipStatus::Optimal);
        assert_eq!(solution.solution.unwrap().objective, 87.);
    }
}
