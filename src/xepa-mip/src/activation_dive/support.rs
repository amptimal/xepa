//! Zero-cost binary switches can carry significant continuous activity
//! even at very small fractions. Dive on their positive support, repairing
//! the continuous values before deciding which switches to open next.
use crate::{Integrality, LpProblem, compute_objective, heuristics};
use std::time::Instant;
use xepa_simplex::{SimplexConfig, SimplexStatus};

pub(crate) fn dive(p: &LpProblem, root: &[f64], end: Instant) -> Option<Vec<f64>> {
    let stop = || Instant::now() >= end || xepa_core::execution::cancelled();
    if stop()
        || p.num_cols > 100_000
        || p.num_rows > 50_000
        || p.a_matrix.nnz() > 2_000_000
        || root.len() != p.num_cols
    {
        return None;
    }
    let mut switches = Vec::new();
    let mut candidates = Vec::new();
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind == Integrality::Continuous {
            continue;
        }
        if p.cost[j] != 0.
            || !(p.col_lower[j] == 0. || p.col_lower[j] == 1.)
            || !(p.col_upper[j] == 0. || p.col_upper[j] == 1.)
        {
            return None;
        }
        switches.push(j);
        if root[j] > 1e-9 && root[j] < 1. - 1e-9 {
            candidates.push(j);
        }
    }
    // Restrict to mixed models dominated by tiny positive switches.
    if switches.len() == p.num_cols
        || candidates.len() < 8
        || candidates.iter().filter(|&&j| root[j] < 0.05).count() * 2 < candidates.len()
    {
        return None;
    }
    // Fix inactive switches before refactoring. Substitution can remove
    // most linking rows and avoid a sequence of degenerate full LPs.
    let mut lp = p.clone();
    lp.integrality.fill(Integrality::Continuous);
    let mut best = None;
    let mut cost = f64::INFINITY;
    let goal = compute_objective(p, root);
    let mut x = root.to_vec();
    for &j in &switches {
        if x[j] <= 1e-9 || x[j] >= 1. - 1e-9 {
            lp.col_lower[j] = x[j].round();
            lp.col_upper[j] = x[j].round();
        }
    }
    // First obtain a complete rounded schedule if possible. Revisit that
    // rounding once the number of unfixed fractional switches is small.
    for step in 0..36 {
        if stop() {
            break;
        }
        if candidates.is_empty() {
            if let Some(v) = heuristics::refine_recourse(p, &x, false)
                && heuristics::valid_incumbent(p, &v)
                && compute_objective(p, &v) < cost
            {
                best = Some(v);
            }
            break;
        }
        candidates.sort_unstable_by(|&j, &k| x[k].total_cmp(&x[j]).then(j.cmp(&k)));
        if step == 0 || candidates.len() <= 12 {
            let mut fixed = lp.clone();
            for &j in &switches {
                let v = x[j].round();
                fixed.col_lower[j] = v;
                fixed.col_upper[j] = v;
            }
            if let Some(v) = relax(&fixed, end)
                && heuristics::valid_incumbent(p, &v)
            {
                let z = compute_objective(p, &v);
                if z < cost {
                    best = Some(v);
                    cost = z;
                    if cost <= goal + 1e-8 {
                        break;
                    }
                }
            }
        }
        // Prefer large positive activities. Back off if the restriction
        // would leave the root objective face. At a singleton try the
        // other direction before abandoning this dive. No restriction or
        // LP bound from this private model is installed in the tree.
        let mut batch = (candidates.len() / 2).max(1);
        let mut open = true;
        loop {
            if stop() {
                return best;
            }
            let mut trial = lp.clone();
            for &j in &candidates[..batch] {
                let v = f64::from(open);
                trial.col_lower[j] = v;
                trial.col_upper[j] = v;
            }
            if let Some(next) = relax(&trial, end)
                && (compute_objective(p, &next) <= goal + 1e-7 || (batch == 1 && !open))
            {
                lp = trial;
                x = next;
                candidates.clear();
                for &j in &switches {
                    if x[j] > 1e-9 && x[j] < 1. - 1e-9 {
                        candidates.push(j);
                    }
                }
                break;
            }
            if batch > 1 {
                batch /= 2;
            } else if open {
                open = false;
            } else {
                return best;
            }
        }
    }
    best
}

fn relax(fixed: &LpProblem, end: Instant) -> Option<Vec<f64>> {
    if Instant::now() >= end || xepa_core::execution::cancelled() {
        return None;
    }
    let ps = xepa_presolve::Presolver::default().presolve_until(fixed, Some(end))?;
    if ps.infeasible || ps.unbounded {
        return None;
    }
    let r = xepa_simplex::solve::DualSimplexSolver::new(SimplexConfig {
        time_limit: end.checked_duration_since(Instant::now())?.as_secs_f64(),
        use_perturbation: false,
        ..Default::default()
    })
    .solve_lp(&ps.reduced);
    if r.status != SimplexStatus::Optimal
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
    {
        return None;
    }
    Some(ps.postsolve(&r.x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn a_fractional_capacity_switch_requires_exact_redispatch() {
        let mut rows = crate::decomposition::Rows::default();
        // All fractional switches need to open except the first one,
        // whose activation is impossible. Its lost capacity costs one.
        for j in 0..10 {
            rows.add([(j, 100.), (10 + j, 1.)], 1., f64::INFINITY);
        }
        rows.add([(0, 1.)], 0., 0.1);
        let mut p = rows.model(vec![0.; 20], vec![0.; 20], vec![1.; 20]);
        p.integrality[..10].fill(Integrality::Binary);
        p.cost[10..].fill(1.);

        let mut x = vec![0.; 20];
        x[..10].fill(0.01);
        assert!(dive(&p, &x, Instant::now()).is_none());
        let v = dive(&p, &x, Instant::now() + Duration::from_secs(2)).unwrap();
        assert!(heuristics::valid_incumbent(&p, &v));
        assert_eq!(compute_objective(&p, &v), 1.);
        p.cost[0] = 0.5;
        assert!(dive(&p, &x, Instant::now() + Duration::from_secs(2)).is_none());
    }
}
