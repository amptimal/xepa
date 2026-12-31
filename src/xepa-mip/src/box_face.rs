//! Seek an incumbent at the objective bound of the original variable box.
//! Only that independent bound can close the gap. The restricted LP and
//! its reductions supply a proposal, never a proof of infeasibility.
use super::*;

fn point(p: &LpProblem, end: Instant, stats: &mut MipStats) -> Option<Vec<f64>> {
    let mut face = p.clone();
    for (j, &c) in p.cost.iter().enumerate() {
        if c > 0. {
            face.col_upper[j] = p.col_lower[j];
        } else if c < 0. {
            face.col_lower[j] = p.col_upper[j];
        }
    }
    let ps = xepa_presolve::Presolver::with_max_passes(8).presolve_until(&face, Some(end))?;
    if ps.infeasible || ps.unbounded || Instant::now() >= end || xepa_core::execution::cancelled() {
        return None;
    }
    if ps.reduced.num_cols == 0 {
        return Some(ps.postsolve(&[]));
    }
    let mut lp = NodeLp::default();
    lp.set_deadline(Some(end));
    stats.lp_solves += 1;
    let r = lp.solve_node(&ps.reduced, &[], &[]);
    if r.status != LpStatus::Optimal || r.solution.len() != ps.reduced.num_cols {
        return None;
    }
    let candidate = if is_integer_feasible(&ps.reduced, &r.solution) {
        r.solution
    } else {
        trail::portfolio(
            &ps.reduced,
            Some(&r.solution),
            end.saturating_duration_since(Instant::now()),
            f64::INFINITY,
        )?
    };
    Some(ps.postsolve(&candidate))
}

pub(super) fn search(solver: &mut MipSolver, start: Instant, end: Instant) -> Option<MipResult> {
    let p = &solver.problem;
    if !solver.config.heuristics_enabled
        || p.num_cols > 150_000
        || p.num_rows > 150_000
        || p.a_matrix.nnz() > 1_000_000
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
    {
        return None;
    }
    let movable = |j: usize| p.col_lower[j] < p.col_upper[j];
    if !(0..p.num_cols).any(|j| p.cost[j] == 0. && movable(j))
        || !(0..p.num_cols).any(|j| p.cost[j] != 0. && movable(j))
    {
        return None;
    }
    let bound = safe_dual::box_bound(p)?;
    let mut x = point(p, end, &mut solver.stats)?;
    for (v, &kind) in x.iter_mut().zip(&p.integrality) {
        if kind != Integrality::Continuous {
            *v = v.round();
        }
    }
    solver.close_at_bound(x, bound, start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    // Even columns have an objective. For each pair the odd column can
    // complete the equality in either direction.
    fn pairs(sense: ObjSense) -> LpProblem {
        let n = 64;
        let rows: Vec<_> = (0..n).map(|j| j / 2).collect();
        let cols: Vec<_> = (0..n).collect();
        LpProblem {
            name: "pairs".into(),
            num_cols: n,
            num_rows: n / 2,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &vec![1.; n], n / 2, n),
            row_lower: vec![1.; n / 2],
            row_upper: vec![1.; n / 2],
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            integrality: vec![Integrality::Binary; n],
            offset: 7.,
            sense,
            cost: (0..n).map(|j| if j % 2 == 0 { 1. } else { 0. }).collect(),
            col_names: vec![],
            row_names: vec![],
        }
    }

    #[test]
    fn optimal_face_verifies_original_bounds_and_sense() {
        for (sense, optimum) in [(ObjSense::Maximize, 39.), (ObjSense::Minimize, 7.)] {
            let p = pairs(sense);
            let mut solver = MipSolver::new(p.clone());
            let start = Instant::now();
            let result = search(&mut solver, start, start + Duration::from_secs(1)).unwrap();
            assert_eq!(result.status, MipStatus::Optimal);
            assert!(result.lower_bound <= optimum && result.upper_bound >= optimum);
            let sol = result.solution.unwrap();
            assert!(heuristics::valid_incumbent(&p, &sol.x));
            assert_eq!(compute_objective(&p, &sol.x), optimum);
            assert_eq!(sol.objective, optimum);
        }
    }

    #[test]
    fn restricted_infeasibility_does_not_prune_the_unrestricted_tree() {
        let mut p = pairs(ObjSense::Minimize);
        p.col_upper[1] = 0.;
        let mut solver = MipSolver::new(p.clone());
        let start = Instant::now();
        assert!(search(&mut solver, start, start + Duration::from_secs(1)).is_none());
        assert_eq!(solver.global_lower_bound, f64::NEG_INFINITY);
        assert!(solver.best_solution.is_none());
        assert_eq!(solver.problem.col_lower, p.col_lower);
        assert_eq!(solver.problem.col_upper, p.col_upper);
        let result = solver.solve();
        assert_eq!(result.status, MipStatus::Optimal);
        assert_eq!(result.solution.unwrap().objective, 8.);
    }

    #[test]
    fn expired_unbounded_or_disabled_search_never_supplies_a_proof() {
        let mut solver = MipSolver::new(pairs(ObjSense::Minimize));
        let now = Instant::now();
        assert!(search(&mut solver, now, now).is_none());
        solver.config.heuristics_enabled = false;
        assert!(search(&mut solver, now, now + Duration::from_secs(1)).is_none());
        solver.config.heuristics_enabled = true;
        std::sync::Arc::make_mut(&mut solver.problem).col_lower[0] = f64::NEG_INFINITY;
        assert!(search(&mut solver, now, now + Duration::from_secs(1)).is_none());
        assert!(solver.best_solution.is_none());
        assert_eq!(solver.stats.lp_solves, 0);
    }
}
