//! Independently replay a presolve terminal claim on the input relaxation.
//! This verifier only uses original rows and column bounds. It never uses
//! integrality, a reduced objective, or an approximate substitution.

use crate::basis::{SimplexBasis, VarStatus};
use crate::solve::{SimplexResult, SimplexStatus, SimplexTiming};
use std::time::Instant;
use xepa_core::{
    LpProblem,
    certificate::{self, Model},
    execution,
};

pub(super) fn verify(
    p: &LpProblem,
    unbounded: bool,
    start: Instant,
    end: Option<Instant>,
) -> Option<SimplexResult> {
    let stopped = || execution::cancelled() || end.is_some_and(|d| Instant::now() >= d);
    if stopped() {
        return None;
    }
    let (status, x) = if unbounded {
        let base = axis_ray(p, &stopped)?;
        (SimplexStatus::Unbounded, base)
    } else if contradiction(p, &stopped) {
        (SimplexStatus::Infeasible, vec![0.; p.num_cols])
    } else {
        return None;
    };
    let n = p.num_cols;
    let m = p.num_rows;
    let mut basis = SimplexBasis::new(n + m, m);
    for j in 0..n {
        basis.var_status[j] = match (p.col_lower[j], p.col_upper[j]) {
            (l, u) if l == u => VarStatus::Fixed,
            (l, _) if l.is_finite() => VarStatus::AtLower,
            (_, u) if u.is_finite() => VarStatus::AtUpper,
            _ => VarStatus::FreeNonbasic,
        };
    }
    basis.basic_vars.extend(n..n + m);
    basis.var_status[n..].fill(VarStatus::Basic);
    basis.rebuild_index();
    Some(SimplexResult {
        x,
        y: vec![0.; m],
        basis,
        iterations: 0,
        status,
        objective: if unbounded {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        },
        solve_time: start.elapsed(),
        timing: SimplexTiming::default(),
    })
}

// The caller normalizes to minimization. A free improving column alone
// cannot exclude an infeasible set of unrelated constraints.
fn axis_ray(p: &LpProblem, stopped: &impl Fn() -> bool) -> Option<Vec<f64>> {
    for (j, &cost) in p.cost.iter().enumerate() {
        if j % 1024 == 0 && stopped() {
            return None;
        }
        let sign = if cost < 0. && p.col_upper[j] == f64::INFINITY {
            1.
        } else if cost > 0. && p.col_lower[j] == f64::NEG_INFINITY {
            -1.
        } else {
            continue;
        };
        let (rows, values) = p.a_matrix.col_slice(j);
        if rows.iter().zip(values).any(|(&i, &v)| {
            (sign * v > 0. && p.row_upper[i].is_finite())
                || (sign * v < 0. && p.row_lower[i].is_finite())
        }) {
            continue;
        }
        let mut d = vec![0.; p.num_cols];
        d[j] = sign;
        // Every candidate uses the same anchor. Do not repeatedly
        // scan the matrix if this anchor cannot certify feasibility.
        if !certificate::improving_ray(&Model::from(p), &d, None) {
            return None;
        }
        return Some(
            p.col_lower
                .iter()
                .zip(&p.col_upper)
                .map(|(&l, &u)| 0f64.clamp(l, u))
                .collect(),
        );
    }
    None
}

fn contradiction(p: &LpProblem, stopped: &impl Fn() -> bool) -> bool {
    let mut lower = p.col_lower.clone();
    let mut upper = p.col_upper.clone();
    let crossed = |l: f64, u: f64| l > u + 1e-7;
    if lower.iter().zip(&upper).any(|(&l, &u)| crossed(l, u)) {
        return true;
    }
    let a = p.a_matrix.to_csr();
    let mut terms = Vec::new();
    // For each oriented row, enclose rhs - sum(min a_j x_j) from above.
    // Use the same snapshot of the terms for every implied bound in it.
    for _ in 0..8 {
        let mut changed = false;
        for i in 0..p.num_rows {
            if i % 256 == 0 && stopped() {
                return false;
            }
            if crossed(p.row_lower[i], p.row_upper[i]) {
                return true;
            }
            let (js, vs) = a.row_slice(i);
            if !js.windows(2).all(|w| w[0] < w[1]) || vs.iter().any(|&v| !v.is_finite()) {
                continue;
            }
            for (sign, b) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !b.is_finite() {
                    continue;
                }
                terms.clear();
                let mut margin = b;
                let mut infinite = 0;
                for (&j, &a) in js.iter().zip(vs) {
                    if a == 0. {
                        continue;
                    }
                    let v = sign * a;
                    let endpoint = if v > 0. { lower[j] } else { upper[j] };
                    let term = (v * endpoint).next_down();
                    if term.is_finite() {
                        margin = (margin - term).next_up();
                    } else {
                        infinite += 1;
                    }
                    terms.push((j, v, term));
                }
                if infinite > 1 || !margin.is_finite() {
                    continue;
                }
                if infinite == 0 && margin < -1e-7 {
                    return true;
                }
                for &(j, v, term) in &terms {
                    let residual = if infinite == 0 {
                        (margin + term).next_up()
                    } else if term.is_finite() {
                        continue;
                    } else {
                        margin
                    };
                    let candidate = residual / v;
                    if !candidate.is_finite() {
                        continue;
                    }
                    if v > 0. && candidate.next_up() < upper[j] {
                        upper[j] = candidate.next_up();
                        changed = true;
                    } else if v < 0. && candidate.next_down() > lower[j] {
                        lower[j] = candidate.next_down();
                        changed = true;
                    }
                    if crossed(lower[j], upper[j]) {
                        return true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve::{DualSimplexSolver, SimplexConfig};
    use xepa_core::{CscMatrix, Integrality, ObjSense};
    fn model() -> LpProblem {
        // x>=3, y>=x+1, y<=2. z has an improving ray.
        LpProblem {
            name: String::new(),
            num_cols: 3,
            num_rows: 3,
            a_matrix: CscMatrix::from_coo(&[0, 1, 1, 2], &[0, 0, 1, 1], &[1., -1., 1., 1.], 3, 3),
            row_lower: vec![3., 1., f64::NEG_INFINITY],
            row_upper: vec![f64::INFINITY, f64::INFINITY, 2.],
            col_lower: vec![0.; 3],
            col_upper: vec![f64::INFINITY; 3],
            cost: vec![0., 0., -1.],
            offset: 0.,
            sense: ObjSense::Minimize,
            integrality: vec![Integrality::Continuous; 3],
            col_names: vec![],
            row_names: vec![],
        }
    }

    #[test]
    fn separate_a_chain_but_reject_an_unanchored_ray() {
        let mut p = model();
        assert!(contradiction(&p, &|| false));
        assert!(axis_ray(&p, &|| false).is_none());
        p.row_upper[2] = 4.;
        assert!(!contradiction(&p, &|| false));
        p.col_lower[0] = 3.;
        p.col_lower[1] = 4.;
        assert!(axis_ray(&p, &|| false).is_some());
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_presolve: true,
            ..Default::default()
        });
        let r = solver.solve_lp(&p);
        assert_eq!(r.status, SimplexStatus::Unbounded);
        assert_eq!(r.iterations, 0);
        p.sense = ObjSense::Maximize;
        p.cost[2] = 1.;
        let r = solver.solve_lp(&p);
        assert_eq!(r.status, SimplexStatus::Unbounded);
        assert_eq!(r.objective, f64::INFINITY);
    }

    #[test]
    fn presolve_can_close_original_infeasibility_without_a_pivot() {
        let mut p = model();
        p.cost[2] = 1.;
        let solver = DualSimplexSolver::new(SimplexConfig {
            use_presolve: true,
            ..Default::default()
        });
        let r = solver.solve_lp(&p);
        assert_eq!(r.status, SimplexStatus::Infeasible);
        assert_eq!(r.iterations, 0);
        assert_eq!(r.basis.basic_vars, vec![3, 4, 5]);
        assert!(verify(&p, false, Instant::now(), Some(Instant::now())).is_none());
    }
}
