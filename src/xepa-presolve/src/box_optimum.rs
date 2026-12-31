//! Look for a feasible point on the optimal face of the variable box.
//! A successful projection proves optimality without a simplex basis.
//! Failure says nothing about feasibility or the optimum.
use std::time::Instant;
use xepa_core::{LpProblem, ObjSense};

/// Solve the continuous relaxation only. In particular, this point is not
/// necessarily integer feasible and must never be used as a MIP incumbent.
pub fn continuous(p: &LpProblem, deadline: Instant) -> Option<Vec<f64>> {
    if Instant::now() >= deadline {
        return None;
    }
    let mut x = Vec::with_capacity(p.num_cols);
    let mut movable = vec![false; p.num_cols];
    for (j, free) in movable.iter_mut().enumerate() {
        let (lo, hi, c) = (p.col_lower[j], p.col_upper[j], p.cost[j]);
        if !(lo.is_finite() && hi.is_finite() && c.is_finite() && lo <= hi) {
            return None;
        }
        *free = c == 0. && hi > lo;
        x.push(if c == 0. {
            lo.midpoint(hi)
        } else if (c > 0.) == (p.sense == ObjSense::Minimize) {
            lo
        } else {
            hi
        });
    }
    let rows = p.a_matrix.to_csr();
    // Keep singleton equalities fixed during subsequent projections.
    for i in 0..p.num_rows {
        let (idx, val) = rows.row_slice(i);
        if let &[j] = idx
            && p.row_lower[i] == p.row_upper[i]
            && movable[j]
            && val[0] != 0.
        {
            let v = p.row_lower[i] / val[0];
            if !(v >= p.col_lower[j] && v <= p.col_upper[j]) {
                return None;
            }
            movable[j] = false;
            x[j] = v;
        }
    }
    let passes = 128.min(6_000_000 / (p.num_rows + rows.values.len()).max(1));
    for _ in 0..passes {
        let mut changed = false;
        for i in 0..p.num_rows {
            if i % 1024 == 0 && Instant::now() >= deadline {
                return None;
            }
            let (idx, val) = rows.row_slice(i);
            let y = idx.iter().zip(val).map(|(&j, &a)| a * x[j]).sum::<f64>();
            let delta = if y > p.row_upper[i] {
                p.row_upper[i] - y
            } else if y < p.row_lower[i] {
                p.row_lower[i] - y
            } else {
                continue;
            };
            if delta.abs() <= 1e-10 {
                continue;
            }
            let can_move = |j: usize, a: f64| {
                movable[j]
                    && (if delta * a > 0. {
                        x[j] < p.col_upper[j]
                    } else {
                        x[j] > p.col_lower[j]
                    })
            };
            let norm = idx
                .iter()
                .zip(val)
                .filter(|&(&j, &a)| can_move(j, a))
                .map(|(_, &a)| a * a)
                .sum::<f64>();
            if norm <= 1e-24 || !norm.is_finite() {
                return None;
            }
            let step = delta / norm;
            for (&j, &a) in idx.iter().zip(val) {
                if movable[j] {
                    x[j] = (x[j] + step * a).clamp(p.col_lower[j], p.col_upper[j]);
                }
            }
            changed = true;
        }
        if !changed {
            // Check in original CSC order. Every nonzero-cost coordinate
            // must still be exactly at its cost-minimizing endpoint.
            let ax = p.a_matrix.checked_activity(&x);
            let ok = x.iter().enumerate().all(|(j, &v)| {
                let c = p.cost[j];
                v.is_finite()
                    && v >= p.col_lower[j]
                    && v <= p.col_upper[j]
                    && (c == 0.
                        || v == if (c > 0.) == (p.sense == ObjSense::Minimize) {
                            p.col_lower[j]
                        } else {
                            p.col_upper[j]
                        })
            }) && ax.iter().enumerate().all(|(i, &y)| {
                y.is_finite() && y >= p.row_lower[i] - 1e-9 && y <= p.row_upper[i] + 1e-9
            });
            return ok.then_some(x);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::{CscMatrix, Integrality};
    fn model() -> LpProblem {
        // x+y+z=1.25 and z=0.25. The endpoints x=0 and x=1
        // are both attainable in the continuous relaxation.
        LpProblem {
            name: "face".into(),
            num_rows: 2,
            num_cols: 3,
            a_matrix: CscMatrix {
                nrows: 2,
                ncols: 3,
                col_ptrs: vec![0, 1, 2, 4],
                row_indices: vec![0, 0, 0, 1],
                values: vec![1.; 4],
            },
            row_lower: vec![1.25, 0.25],
            row_upper: vec![1.25, 0.25],
            cost: vec![1., 0., 0.],
            col_lower: vec![0.; 3],
            col_upper: vec![1.; 3],
            sense: ObjSense::Minimize,
            integrality: vec![Integrality::Binary; 3],
            offset: 42.,
            row_names: vec![],
            col_names: vec![],
        }
    }
    #[test]
    fn verify_projection_before_accepting_a_box_optimum() {
        let mut p = model();
        p.col_lower.fill(1.);
        p.a_matrix.values = vec![1e16, 1., -1e16, 1.];
        p.row_lower = vec![f64::NEG_INFINITY, 1.];
        p.row_upper = vec![0., 1.];
        assert!(continuous(&p, Instant::now() + Duration::from_secs(1)).is_none());
    }

    #[test]
    fn preserves_cost_endpoints_and_singletons() {
        let end = Instant::now() + Duration::from_secs(1);
        let mut p = model();
        assert_eq!(continuous(&p, end).unwrap(), [0., 1., 0.25]);
        p.sense = ObjSense::Maximize;
        assert_eq!(continuous(&p, end).unwrap(), [1., 0., 0.25]);
        p.cost[0] = -1.;
        assert_eq!(continuous(&p, end).unwrap(), [0., 1., 0.25]);
    }
    #[test]
    fn decline_when_bound_is_unattainable_or_time_expires() {
        let mut p = model();
        assert!(continuous(&p, Instant::now()).is_none());
        let end = Instant::now() + Duration::from_secs(1);
        p.col_upper[1] = 0.9;
        assert!(continuous(&p, end).is_none());
        p.col_upper[1] = f64::INFINITY;
        assert!(continuous(&p, end).is_none());
    }
}
