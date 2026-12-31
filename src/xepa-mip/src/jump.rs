//! Bounded pre-root feasibility search. Row weights and incremental
//! activities are heuristic only. Never derive fixings or bounds here.
mod project;
use super::{Duration, Instant, Integrality, LpProblem, is_integer_feasible};

pub(super) fn repair(p: &LpProblem, budget: Duration) -> Option<Vec<f64>> {
    repair_with_limit(p, budget, 2_000_000)
}

fn repair_with_limit(p: &LpProblem, budget: Duration, max_walk_nnz: usize) -> Option<Vec<f64>> {
    let deadline = Instant::now().checked_add(budget)?;
    if budget.is_zero() || p.num_rows == 0 || xepa_core::execution::cancelled() {
        return None;
    }
    let mut x = Vec::with_capacity(p.num_cols);
    let limits = |j: usize| {
        let (l, u) = (p.col_lower[j], p.col_upper[j]);
        if p.integrality[j] == Integrality::Continuous {
            (l, u)
        } else {
            (l.ceil(), u.floor())
        }
    };
    for j in 0..p.num_cols {
        if j % 8192 == 0 && (Instant::now() >= deadline || xepa_core::execution::cancelled()) {
            return None;
        }
        let (l, u) = limits(j);
        if l > u || l.is_nan() || u.is_nan() {
            return None;
        }
        x.push(0f64.max(l).min(u));
    }
    // The box projection only needs the original columns. Keep the memory
    // cap on constructing CSR, the activity queue and the local walk.
    if p.a_matrix.nnz() > max_walk_nnz {
        if max_walk_nnz == 0
            || p.a_matrix.nnz() > 12_000_000
            || p.num_rows > 1_000_000
            || p.num_cols > 1_000_000
        {
            return is_integer_feasible(p, &x).then_some(x);
        }
        return project::repair(p, x, deadline);
    }
    if is_integer_feasible(p, &x) {
        return Some(super::polish_start::improve(p, x, deadline));
    }
    if Instant::now() >= deadline {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut activity = vec![0.; p.num_rows];
    p.a_matrix.matvec(&x, &mut activity);
    let error = |i: usize, v: f64| (p.row_lower[i] - v).max(v - p.row_upper[i]).max(0.);
    let mut weights = vec![1.; p.num_rows];
    let mut bad = Vec::new();
    let mut pos = vec![usize::MAX; p.num_rows];
    for i in 0..p.num_rows {
        let (_, vs) = a.row_slice(i);
        let norm = vs.iter().fold(1e-12_f64, |m, v| m.max(v.abs()));
        weights[i] = 1. / norm;
        if error(i, activity[i]) > 1e-7 {
            pos[i] = bad.len();
            bad.push(i);
        }
    }
    let mut last = None;
    let mut rng = 0x9e3779b9u32;
    let mut work = 0;
    for _ in 0..50_000 {
        if bad.is_empty() {
            return is_integer_feasible(p, &x)
                .then(|| super::polish_start::improve(p, x, deadline));
        }
        if Instant::now() >= deadline {
            break;
        }
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let i = bad[(rng as usize) % bad.len()];
        let residual = if activity[i] < p.row_lower[i] {
            p.row_lower[i] - activity[i]
        } else {
            p.row_upper[i] - activity[i]
        };
        let (js, vs) = a.row_slice(i);
        if js.is_empty() {
            return None;
        }
        let mut best = None;
        let mut best_gain = f64::NEG_INFINITY;
        let mut best_cost = f64::INFINITY;
        let start = (rng as usize >> 8) % js.len();
        for t in 0..js.len().min(256) {
            let k = (start + t) % js.len();
            let (j, c) = (js[k], vs[k]);
            if c == 0. {
                continue;
            }
            let (l, u) = limits(j);
            let mut step = residual / c;
            if p.integrality[j] != Integrality::Continuous {
                step = if step > 0. { step.ceil() } else { step.floor() };
            }
            let next = (x[j] + step).max(l).min(u);
            let d = next - x[j];
            if d == 0. || !d.is_finite() {
                continue;
            }
            let (rows, vals) = p.a_matrix.col_slice(j);
            work += rows.len();
            if work >= 8192 {
                work = 0;
                if Instant::now() >= deadline {
                    return None;
                }
            }
            let mut gain = 0.;
            for (&r, &v) in rows.iter().zip(vals) {
                gain += weights[r] * (error(r, activity[r]) - error(r, d.mul_add(v, activity[r])));
            }
            if Some(j) == last {
                gain -= 1e-6;
            }
            let cost = if p.sense == xepa_core::ObjSense::Minimize {
                d * p.cost[j]
            } else {
                -d * p.cost[j]
            };
            if gain > best_gain + 1e-10 || ((gain - best_gain).abs() <= 1e-10 && cost < best_cost) {
                best = Some((j, next));
                best_gain = gain;
                best_cost = cost;
            }
        }
        if best_gain <= 1e-10 {
            weights[i] = (weights[i] * 1.5).min(1e15);
        }
        let Some((j, next)) = best else { continue };
        last = Some(j);
        let (rows, vals) = p.a_matrix.col_slice(j);
        for (&r, &v) in rows.iter().zip(vals) {
            activity[r] = (next - x[j]).mul_add(v, activity[r]);
            let violated = error(r, activity[r]) > 1e-7;
            if violated && pos[r] == usize::MAX {
                pos[r] = bad.len();
                bad.push(r);
            } else if !violated && pos[r] != usize::MAX {
                let old = pos[r];
                bad.swap_remove(old);
                pos[r] = usize::MAX;
                if old < bad.len() {
                    pos[bad[old]] = old;
                }
            }
        }
        x[j] = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mixed() -> LpProblem {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n L a\n E b\nCOLUMNS\n x obj 1 a -1\n y b 2\nRHS\n rhs a -0.8 b 1\nBOUNDS\n UP b x 1\nENDATA\n").unwrap());
        p.integrality[0] = Integrality::Binary;
        p
    }

    #[test]
    fn mixed_repair_handles_signed_rows_and_fractional_recourse() {
        let p = mixed();
        assert!(repair(&p, Duration::ZERO).is_none());
        assert_eq!(repair(&p, Duration::from_secs(1)).unwrap(), vec![1., 0.5]);
    }

    #[test]
    fn box_start_does_not_require_a_row_walk() {
        let mut p = mixed();
        let budget = Duration::from_secs(1);
        assert!(repair_with_limit(&p, budget, 0).is_none());
        // Project zero into integer and continuous intervals. Check both
        // the lower row and the equality before returning any proposal.
        p.col_lower[0] = 0.1;
        p.col_lower[1] = 0.5;
        assert_eq!(repair_with_limit(&p, budget, 0), Some(vec![1., 0.5]));
        p.col_lower[1] = 0.6;
        assert!(repair_with_limit(&p, budget, 0).is_none());
    }

    #[test]
    fn no_false_incumbent_when_integer_domain_is_empty() {
        let mut p = mixed();
        p.col_lower[0] = 0.1;
        p.col_upper[0] = 0.9;
        assert!(repair(&p, Duration::from_secs(1)).is_none());
    }
}
