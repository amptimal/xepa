//! Open capacity before rounding the remaining binary decisions. Closing
//! many lightly used facilities at once can disconnect the relaxation.
//! The incidences here are only hints. No inference enters the search tree.
use super::{Integrality, LpProblem, LpSolver, heuristics};
use std::time::Instant;
use xepa_simplex::{SimplexConfig, SimplexStatus};

pub(super) mod support;

fn directions(p: &LpProblem, a: &xepa_core::CsrMatrix, end: Instant) -> Option<Vec<i32>> {
    let mut votes = vec![0; p.num_cols];
    for i in 0..p.num_rows {
        if i.is_multiple_of(1024) && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return None;
        }
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 {
            continue;
        }
        for (sense, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
            if !rhs.is_finite() || rhs < 0. {
                continue;
            }
            let mut gate = None;
            let mut load = false;
            for (&j, &v) in js.iter().zip(vs) {
                let c = sense * v;
                if c == 0. {
                    continue;
                }
                if c > 0. && p.col_lower[j] >= 0. && p.integrality[j] == Integrality::Continuous {
                    load = true;
                } else if gate.is_none()
                    && p.integrality[j] != Integrality::Continuous
                    && p.col_lower[j] == 0.
                    && p.col_upper[j] == 1.
                    && ((c < 0. && rhs == 0.) || (c > 0. && rhs == c))
                {
                    gate = Some((j, if c < 0. { 1 } else { -1 }));
                } else {
                    load = false;
                    break;
                }
            }
            if load && let Some((j, vote)) = gate {
                votes[j] += vote;
            }
        }
    }
    Some(votes)
}

pub(super) fn run(
    p: &LpProblem,
    root: &[f64],
    solver: &dyn LpSolver,
    bounds: &[(usize, f64, f64)],
    end: Instant,
) -> Option<Vec<f64>> {
    if root.len() != p.num_cols
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
        || !p.integrality.contains(&Integrality::Continuous)
    {
        return None;
    }
    let integers: Vec<_> = (0..p.num_cols)
        .filter(|&j| p.integrality[j] != Integrality::Continuous)
        .collect();
    let fractional = |v: f64| (v - v.round()).abs() > 1e-6;
    let count = integers.iter().filter(|&&j| fractional(root[j])).count();
    if count < 64
        || integers
            .iter()
            .any(|&j| p.col_lower[j] < 0. || p.col_upper[j] > 1.)
    {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let votes = directions(p, &a, end)?;
    // Only pay for a private factor snapshot if a substantial majority
    // of the fractional decisions have an identifiable open side.
    let guided = integers
        .iter()
        .filter(|&&j| fractional(root[j]) && votes[j] != 0)
        .count();
    if 4 * guided < 3 * count || Instant::now() >= end {
        return None;
    }
    let mut lp = solver.projection_start(p)?;
    let mut locked = vec![false; p.num_cols];
    for &(j, lo, hi) in bounds {
        if !lp.restrict_col(j, lo, hi) {
            return None;
        }
        locked[j] |= lo > 0. || hi < 1.;
    }
    let restricted = locked.clone();
    let mut x = root.to_vec();
    let mut candidates = Vec::new();
    for _ in 0..48 {
        candidates.clear();
        for &j in &integers {
            if !fractional(x[j]) {
                continue;
            }
            if locked[j] || p.col_lower[j] != 0. || p.col_upper[j] != 1. {
                return None;
            }
            let target = match votes[j].cmp(&0) {
                std::cmp::Ordering::Greater => 1.,
                std::cmp::Ordering::Less => 0.,
                _ => x[j].round(),
            };
            candidates.push((j, target, (target - x[j]).abs()));
        }
        if candidates.is_empty() {
            let best = heuristics::refine_recourse(p, &x, true)
                .or_else(|| heuristics::project_with_rows(p, &a, &x, end))?;
            if p.sense != super::ObjSense::Minimize {
                return Some(best);
            }
            let mut enabled = vec![false; p.num_cols];
            for &j in &integers {
                let open = if votes[j] > 0 { 1. } else { 0. };
                enabled[j] = !restricted[j]
                    && votes[j] != 0
                    && p.col_lower[j] == 0.
                    && p.col_upper[j] == 1.
                    && best[j] == open
                    && (root[j] - open).abs() > 0.4;
            }
            return Some(polish(p, &a, &mut lp, best, enabled, end));
        }
        candidates.sort_unstable_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
        let mut batch = candidates.len().div_ceil(2);
        loop {
            let remaining = end.checked_duration_since(Instant::now())?;
            if remaining.is_zero() || xepa_core::execution::cancelled() {
                return None;
            }
            for &(j, v, _) in &candidates[..batch] {
                if !lp.restrict_col(j, v, v) {
                    return None;
                }
            }
            let r = lp.solve(SimplexConfig {
                use_crash: false,
                use_perturbation: false,
                time_limit: remaining.as_secs_f64(),
                max_iterations: 12000,
                ..Default::default()
            });
            if r.status == SimplexStatus::Optimal {
                for &(j, _, _) in &candidates[..batch] {
                    locked[j] = true;
                }
                x = r.x;
                break;
            }
            if batch == 1 || r.status != SimplexStatus::Infeasible {
                return None;
            }
            // All candidates were unfixed binaries in [0,1] before
            // this batch. Earlier successful batches remain locked.
            for &(j, _, _) in &candidates[..batch] {
                lp.set_col_bounds(j, 0., 1.);
            }
            batch /= 2;
        }
    }
    None
}

/// Split a proposed set of closures into local moves. A short constraint
/// coupling two switches (possibly through continuous variables) is a
/// reason to move them together, never a proof that they must agree.
fn groups(p: &LpProblem, a: &xepa_core::CsrMatrix, mut enabled: Vec<bool>) -> Vec<Vec<usize>> {
    let mut result = Vec::new();
    for j in 0..p.num_cols {
        if !std::mem::take(&mut enabled[j]) {
            continue;
        }
        let mut block = vec![j];
        let mut cursor = 0;
        while cursor < block.len() {
            for &i in p.a_matrix.col_slice(block[cursor]).0 {
                let (cols, _) = a.row_slice(i);
                if cols.len() > 4 {
                    continue;
                }
                let mut others = cols
                    .iter()
                    .copied()
                    .filter(|&k| k != block[cursor] && p.integrality[k] != Integrality::Continuous);
                if let Some(k) = others.next()
                    && others.next().is_none()
                    && std::mem::take(&mut enabled[k])
                {
                    block.push(k);
                }
            }
            cursor += 1;
        }
        result.push(block);
    }
    result
}

/// Keep a feasible fallback throughout. Fix the integer assignment and
/// reoptimize continuous recourse after each proposed component flip.
fn polish(
    p: &LpProblem,
    a: &xepa_core::CsrMatrix,
    lp: &mut xepa_simplex::session::LpSession,
    mut best: Vec<f64>,
    enabled: Vec<bool>,
    end: Instant,
) -> Vec<f64> {
    if !enabled.iter().any(|&v| v) || Instant::now() >= end {
        return best;
    }
    let prices = lp.reduced_cost_hint().unwrap_or_default();
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind != Integrality::Continuous {
            lp.set_col_bounds(j, best[j], best[j]);
        }
    }
    let mut value = heuristics::compute_objective(p, &best);
    let mut blocks = groups(p, a, enabled);
    // Price only orders the trials. All gains are measured on the
    // original objective after repairing and checking the candidate.
    let score = |block: &[usize]| {
        block
            .iter()
            .map(|&j| prices.get(j).copied().unwrap_or(0.) * (2. * best[j] - 1.))
            .sum::<f64>()
    };
    blocks.sort_by(|a, b| score(b).total_cmp(&score(a)));
    for block in blocks.into_iter().take(64) {
        let Some(budget) = end.checked_duration_since(Instant::now()) else {
            break;
        };
        if budget.is_zero() || xepa_core::execution::cancelled() {
            break;
        }
        let Some(checkpoint) = lp.checkpoint() else {
            break;
        };
        for &j in &block {
            let v = 1. - best[j];
            lp.set_col_bounds(j, v, v);
        }
        let trial = lp.solve_node_with_prices(
            SimplexConfig {
                use_crash: false,
                use_perturbation: false,
                max_iterations: 1024,
                time_limit: budget.as_secs_f64(),
                ..Default::default()
            },
            false,
        );
        if trial.status == SimplexStatus::Optimal
            && trial.objective < value
            && let Some(x) = heuristics::refine_recourse(p, &trial.x, false)
                .or_else(|| heuristics::project_with_rows(p, a, &trial.x, end))
        {
            let next = heuristics::compute_objective(p, &x);
            if next < value {
                value = next;
                best = x;
                continue;
            }
        }
        for &j in &block {
            lp.set_col_bounds(j, best[j], best[j]);
        }
        if !lp.restore(&checkpoint) {
            break;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::{CscMatrix, ObjSense};
    use xepa_simplex::session::LpSession;

    struct Trial;

    impl LpSolver for Trial {
        fn projection_start(&self, p: &LpProblem) -> Option<LpSession> {
            Some(LpSession::new(p.clone()))
        }
        fn solve_lp(
            &self,
            _: &LpProblem,
            _: &[(usize, f64, f64)],
            _: &[super::super::Cut],
        ) -> super::super::LpRelaxResult {
            panic!("activation dives use a private session")
        }
    }

    #[test]
    fn failed_closure_restores_the_basis_before_a_coupled_improvement() {
        // The first proposed closure violates b0 >= 1. Neither of the
        // next two switches can move alone because b1 == b2.
        let p = LpProblem {
            name: "switches".into(),
            num_cols: 3,
            num_rows: 2,
            cost: vec![10., 1., 1.],
            row_lower: vec![1., 0.],
            row_upper: vec![f64::INFINITY, 0.],
            col_lower: vec![0.; 3],
            col_upper: vec![1.; 3],
            integrality: vec![Integrality::Binary; 3],
            offset: 0.,
            sense: ObjSense::Minimize,
            row_names: vec![],
            col_names: vec![],
            a_matrix: CscMatrix::from_coo(&[0, 1, 1], &[0, 1, 2], &[1., 1., -1.], 2, 3),
        };
        let a = p.a_matrix.to_csr();
        assert_eq!(groups(&p, &a, vec![true; 3]), vec![vec![0], vec![1, 2]]);
        let mut lp = LpSession::new(p.clone());
        for j in 0..3 {
            lp.set_col_bounds(j, 1., 1.);
        }
        let seed = lp.solve(SimplexConfig::default()).x;
        assert_eq!(seed, [1., 1., 1.]);
        let improved = polish(
            &p,
            &a,
            &mut lp,
            seed,
            vec![true; 3],
            Instant::now() + Duration::from_secs(2),
        );
        assert_eq!(improved, [1., 0., 0.]);
        assert!(heuristics::valid_incumbent(&p, &improved));
    }

    #[test]
    fn opposite_capacity_directions_respect_node_bounds_and_cancellation() {
        // Half the loads are enabled by b and half by its complement.
        let n = 64;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        let mut upper = vec![0.; n];
        for (j, rhs) in upper.iter_mut().enumerate() {
            let complement = j % 2 == 1;
            rows.extend([j, j]);
            cols.extend([j, n + j]);
            values.extend([if complement { 1. } else { -1. }, 1.]);
            if complement {
                *rhs = 1.;
            }
        }
        let mut p = LpProblem {
            name: "activation".into(),
            num_cols: 2 * n,
            num_rows: n,
            cost: vec![0.; 2 * n],
            row_lower: vec![f64::NEG_INFINITY; n],
            row_upper: upper,
            col_lower: vec![0.; 2 * n],
            col_upper: vec![1.; 2 * n],
            integrality: vec![Integrality::Continuous; 2 * n],
            offset: 0.,
            sense: ObjSense::Minimize,
            row_names: vec![],
            col_names: vec![],
            a_matrix: CscMatrix::from_coo(&rows, &cols, &values, n, 2 * n),
        };
        p.integrality[..n].fill(Integrality::Binary);
        p.col_lower[n..].fill(0.5);
        let x = vec![0.5; 2 * n];
        let end = Instant::now() + Duration::from_secs(2);
        assert!(run(&p, &x, &Trial, &[], Instant::now()).is_none());
        assert!(run(&p, &x, &Trial, &[(0, 0., 0.)], end).is_none());
        let z = run(&p, &x, &Trial, &[], end).unwrap();
        assert!(heuristics::valid_incumbent(&p, &z));
        assert!(z[..n].chunks_exact(2).all(|v| v == [1., 0.]));
        assert_eq!(p.col_lower[0], 0.);
    }
}
