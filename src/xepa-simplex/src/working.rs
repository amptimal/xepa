//! Cold LP reduction with full-space validation. Replace a free epigraph
//! variable t by a slack z = t - (a*x + b) for one supporting plane. Other
//! planes become inequalities in z and x. Each substitution trades one
//! free column and one row for a nonnegative column.
use crate::{
    DualSimplexSolver, SimplexBasis, SimplexConfig, SimplexResult, SimplexStatus, VarStatus,
    session::check_solution,
};
use std::time::Instant;
use xepa_core::{CscMatrix, LpProblem, ObjSense};

#[derive(Debug, Default)]
pub struct WorkingStats {
    pub epigraphs: usize,
    pub deferred: usize,
    pub restored: usize,
    pub rounds: usize,
    pub pivots: usize,
    pub accepted: bool,
}
struct Plane {
    t: usize,
    j: usize,
    i: usize,
    slope: f64,
    intercept: f64,
}
fn planes(p: &LpProblem) -> Vec<Plane> {
    let a = p.a_matrix.to_csr();
    let mut out = Vec::new();
    'columns: for t in 0..p.num_cols {
        if p.col_lower[t] != f64::NEG_INFINITY || p.col_upper[t] != f64::INFINITY || p.cost[t] <= 0.
        {
            continue;
        }
        let (rows, vals) = p.a_matrix.col_slice(t);
        if rows.is_empty() || rows.len() > 64 {
            continue;
        }
        let mut other = None;
        let mut best = f64::NEG_INFINITY;
        let mut ref_row = None;
        for (&i, &v) in rows.iter().zip(vals) {
            let (js, vs) = a.row_slice(i);
            if v != 1.
                || js.len() != 2
                || p.row_upper[i] != f64::INFINITY
                || !p.row_lower[i].is_finite()
            {
                continue 'columns;
            }
            let k = usize::from(js[0] == t);
            let j = js[k];
            if j == t
                || other.is_some_and(|r| r != j)
                || !p.col_lower[j].is_finite()
                || !p.col_upper[j].is_finite()
            {
                continue 'columns;
            }
            other = Some(j);
            let slope = -vs[k];
            let intercept = p.row_lower[i];
            let val = slope * (p.col_lower[j] + p.col_upper[j]) * 0.5 + intercept;
            if val > best && val.is_finite() {
                best = val;
                ref_row = Some(Plane {
                    t,
                    j,
                    i,
                    slope,
                    intercept,
                })
            }
        }
        if let Some(plane) = ref_row {
            out.push(plane)
        }
    }
    out
}

pub(crate) fn subset(q: &LpProblem, rows: &[usize]) -> LpProblem {
    let mut map = vec![usize::MAX; q.num_rows];
    let mut lo = vec![];
    let mut hi = vec![];
    for (i, &r) in rows.iter().enumerate() {
        map[r] = i;
        lo.push(q.row_lower[r]);
        hi.push(q.row_upper[r])
    }
    let mut a = CscMatrix::empty(rows.len(), q.num_cols);
    for j in 0..q.num_cols {
        let (ii, vv) = q.a_matrix.col_slice(j);
        for (&i, &v) in ii.iter().zip(vv) {
            if map[i] != usize::MAX && v != 0. {
                a.row_indices.push(map[i]);
                a.values.push(v)
            }
        }
        a.col_ptrs[j + 1] = a.values.len();
    }
    LpProblem {
        name: q.name.clone(),
        num_rows: rows.len(),
        num_cols: q.num_cols,
        a_matrix: a,
        cost: q.cost.clone(),
        col_lower: q.col_lower.clone(),
        col_upper: q.col_upper.clone(),
        row_lower: lo,
        row_upper: hi,
        offset: q.offset,
        sense: q.sense,
        col_names: vec![],
        row_names: vec![],
        integrality: q.integrality.clone(),
    }
}

fn attempt(
    p: &LpProblem,
    cfg: &SimplexConfig,
    defer: bool,
    start: Instant,
    stats: &mut WorkingStats,
) -> Option<SimplexResult> {
    if !p.is_lp() || p.sense != ObjSense::Minimize || p.num_rows == 0 {
        return None;
    }
    let refs = planes(p);
    if refs.is_empty() && !defer {
        return None;
    }
    let mut q = p.clone();
    let n = p.num_cols;
    let mut dropped = vec![false; p.num_rows];
    let mut support = vec![false; p.num_rows];
    for plane in &refs {
        let Plane {
            t,
            j,
            i,
            slope,
            intercept,
        } = *plane;
        dropped[i] = true;
        q.col_lower[t] = 0.;
        q.cost[j] += p.cost[t] * slope;
        q.offset += p.cost[t] * intercept;
        let col = p.a_matrix.col_slice(j).0;
        for &r in p.a_matrix.col_slice(t).0 {
            support[r] = true;
            if r == i {
                continue;
            }
            let k = col.binary_search(&r).ok()? + p.a_matrix.col_ptrs[j];
            q.a_matrix.values[k] += slope;
            q.row_lower[r] -= intercept;
        }
    }
    stats.epigraphs = refs.len();
    if !q.offset.is_finite()
        || q.cost
            .iter()
            .chain(&q.a_matrix.values)
            .any(|v| !v.is_finite())
    {
        return None;
    }
    let mut active = vec![true; p.num_rows];
    if defer {
        let x: Vec<_> = (0..n)
            .map(|j| {
                let l = q.col_lower[j];
                let h = q.col_upper[j];
                if q.cost[j] > 0. && l.is_finite() {
                    l
                } else if q.cost[j] < 0. && h.is_finite() {
                    h
                } else {
                    0f64.clamp(l, h)
                }
            })
            .collect();
        let mut z = vec![0.; p.num_rows];
        q.a_matrix.matvec(&x, &mut z);
        for i in 0..p.num_rows {
            if !dropped[i]
                && q.row_lower[i] < q.row_upper[i]
                && (support[i] || (z[i] > q.row_lower[i] + 1e-7 && z[i] < q.row_upper[i] - 1e-7))
            {
                active[i] = false;
                stats.deferred += 1
            }
        }
        // Keep constraints that bound a direction of unlimited improvement.
        for j in 0..n {
            if q.cost[j] > 0. && !q.col_lower[j].is_finite()
                || q.cost[j] < 0. && !q.col_upper[j].is_finite()
            {
                for &i in q.a_matrix.col_slice(j).0 {
                    if !active[i] {
                        active[i] = true;
                        stats.deferred -= 1
                    }
                }
            }
        }
    }
    if stats.deferred == 0 && refs.is_empty() {
        return None;
    }
    let mut activity = vec![0.; p.num_rows];
    for round in 0..=3 {
        let rows: Vec<_> = (0..p.num_rows)
            .filter(|&i| !dropped[i] && active[i])
            .collect();
        let sub = subset(&q, &rows);
        let mut local = cfg.clone();
        local.time_limit = (cfg.time_limit * 0.6 - start.elapsed().as_secs_f64()).max(0.);
        local.max_iterations = cfg.max_iterations.saturating_sub(stats.pivots);
        if local.time_limit == 0. || local.max_iterations == 0 {
            return None;
        }
        local.use_presolve = false;
        local.dual_tol = local.dual_tol.min(1e-9);
        local.use_perturbation = false;
        let mut r = DualSimplexSolver::new(local).solve_lp(&sub);
        stats.rounds += 1;
        stats.pivots += r.iterations;
        if r.status != SimplexStatus::Optimal {
            return None;
        }
        q.a_matrix.matvec(&r.x, &mut activity);
        let mut violated = false;
        for i in 0..p.num_rows {
            if !active[i]
                && (activity[i] < q.row_lower[i] - 1e-8 || activity[i] > q.row_upper[i] + 1e-8)
            {
                active[i] = true;
                stats.restored += 1;
                violated = true
            }
        }
        if violated {
            if round == 2 {
                active.fill(true)
            }
            continue;
        }
        let mut y = vec![0.; p.num_rows];
        let mut basis = SimplexBasis::new(n + p.num_rows, p.num_rows);
        basis.var_status[..n].copy_from_slice(&r.basis.var_status[..n]);
        basis.var_status[n..].fill(VarStatus::Basic);
        for (k, &i) in rows.iter().enumerate() {
            y[i] = r.y[k];
            basis.var_status[n + i] = r.basis.var_status[n + k]
        }
        for &Plane {
            t,
            j,
            i,
            slope,
            intercept,
        } in &refs
        {
            r.x[t] += slope * r.x[j] + intercept;
            y[i] = p.cost[t] - p.a_matrix.col_slice(t).0.iter().map(|&r| y[r]).sum::<f64>();
            // The reference slack in [A I] is -z.
            basis.var_status[n + i] = match basis.var_status[t] {
                VarStatus::Basic => VarStatus::Basic,
                VarStatus::AtLower => VarStatus::AtUpper,
                _ => return None,
            };
            basis.var_status[t] = VarStatus::Basic;
        }
        basis.basic_vars = (0..n + p.num_rows).filter(|&j| basis.is_basic(j)).collect();
        if basis.basic_vars.len() != p.num_rows {
            return None;
        }
        basis.rebuild_index();
        let check = check_solution(p, &r.x, &y)?;
        if !check.acceptable(1e-7)
            || (check.objective - r.objective).abs() > 1e-7 * check.objective.abs().max(1.)
        {
            return None;
        }
        r.y = y;
        r.basis = basis;
        r.objective = check.objective;
        stats.accepted = true;
        return Some(r);
    }
    None
}

/// Restricted failures never decide the full LP. Both paths share a budget.
pub fn solve(p: &LpProblem, mut cfg: SimplexConfig, defer: bool) -> (SimplexResult, WorkingStats) {
    let start = Instant::now();
    let mut stats = WorkingStats::default();
    let mut r = attempt(p, &cfg, defer, start, &mut stats).unwrap_or_else(|| {
        cfg.time_limit = (cfg.time_limit - start.elapsed().as_secs_f64()).max(0.);
        cfg.max_iterations = cfg.max_iterations.saturating_sub(stats.pivots);
        let mut r = DualSimplexSolver::new(cfg).solve_lp(p);
        r.iterations += stats.pivots;
        r
    });
    if stats.accepted {
        r.iterations = stats.pivots
    }
    r.solve_time = start.elapsed();
    (r, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
  "NAME epi\nROWS\n N cost\n G a\n G b\n G demand\nCOLUMNS\n x cost -2 a -1\n x b -3 demand 1\n t cost 1 a 1\n t b 1\nRHS\n rhs b -4 demand 1\nBOUNDS\n UP b x 6\n FR b t\nENDATA\n"
  ).unwrap())
    }
    #[test]
    fn kink_recovers_full_prices_and_basis() {
        let p = model();
        let (r, stats) = solve(&p, SimplexConfig::default(), false);
        assert!(stats.accepted);
        assert_eq!(stats.epigraphs, 1);
        assert!((r.x[0] - 2.).abs() < 1e-8 && (r.x[1] - 2.).abs() < 1e-8);
        assert!(check_solution(&p, &r.x, &r.y).unwrap().acceptable(1e-8));
        let mut session = crate::session::LpSession::new(p.clone());
        let mut rows = r.basis.var_status[2..].to_vec();
        for v in &mut rows {
            *v = match *v {
                VarStatus::AtLower => VarStatus::AtUpper,
                VarStatus::AtUpper => VarStatus::AtLower,
                other => other,
            };
        }
        assert!(session.import_basis(&r.basis.var_status[..2], &rows));
        assert!((session.solve(SimplexConfig::default()).objective + 2.).abs() < 1e-8);
    }
    #[test]
    fn deferred_violation_is_restored() {
        let mut p = model();
        p.cost[0] = -1.5;
        let (r, stats) = solve(&p, SimplexConfig::default(), true);
        assert!(stats.accepted && stats.restored > 0);
        assert!((r.x[0] - 2.).abs() < 1e-7 && (r.x[1] - 2.).abs() < 1e-7);
        assert!(check_solution(&p, &r.x, &r.y).unwrap().acceptable(1e-8));
    }
    #[test]
    fn restored_solution_respects_demand() {
        let mut p = model();
        p.cost[0] = 0.;
        let (r, stats) = solve(&p, SimplexConfig::default(), true);
        assert!(stats.restored > 0);
        assert_eq!(r.status, SimplexStatus::Optimal);
        assert!((r.objective - 1.).abs() < 1e-8);
    }
}
