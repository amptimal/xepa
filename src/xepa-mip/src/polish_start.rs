//! Improve a feasible point with bounded coordinate moves. Each pass starts
//! from the same point, so different orders can exchange scarce row slack.
//! All incremental activities are heuristic. Recheck the original matrix
//! before retaining any improvement.
use super::{Integrality, LpProblem, ObjSense, compute_objective, is_integer_feasible};
use std::time::Instant;

pub(super) fn improve(p: &LpProblem, start: Vec<f64>, end: Instant) -> Vec<f64> {
    if Instant::now() >= end || p.num_cols == 0 {
        return start;
    }
    let sign = if p.sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut order: Vec<_> = (0..p.num_cols)
        .filter(|&j| {
            let c = sign * p.cost[j];
            (c < 0. && start[j] < p.col_upper[j]) || (c > 0. && start[j] > p.col_lower[j])
        })
        .collect();
    if order.is_empty() {
        return start;
    }
    let mut best = start.clone();
    let mut value = sign * compute_objective(p, &best);
    let mut base = vec![0.; p.num_rows];
    p.a_matrix.matvec(&start, &mut base);
    let mut activity = base.clone();
    let mut x = start.clone();
    let mut random = 0x9e3779b97f4a7c15u64;
    let mut draw = || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random as usize
    };
    let passes = (4_000_000 / (p.a_matrix.nnz() + p.num_cols).max(1)).clamp(1, 128);
    for pass in 0..passes {
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            break;
        }
        if pass == 0 {
            order.sort_unstable_by(|&i, &j| p.cost[j].abs().total_cmp(&p.cost[i].abs()));
        } else {
            for k in (1..order.len()).rev() {
                order.swap(k, draw() % (k + 1));
            }
            // Alternate independent starts with retaining a random subset
            // of the previous best moves ahead of the remaining candidates.
            if pass % 2 == 0 {
                let mut prefix = 0;
                for i in 0..order.len() {
                    let j = order[i];
                    if best[j] != start[j] && draw() & 1 != 0 {
                        order.swap(i, prefix);
                        prefix += 1;
                    }
                }
            }
            x.copy_from_slice(&start);
            activity.copy_from_slice(&base);
        }
        for (k, &j) in order.iter().enumerate() {
            if k % 1024 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
                return best;
            }
            let d = if sign * p.cost[j] < 0. { 1. } else { -1. };
            let mut step = if d > 0. {
                p.col_upper[j] - x[j]
            } else {
                x[j] - p.col_lower[j]
            };
            let (rows, coefficients) = p.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(coefficients) {
                let v = a * d;
                if v > 0. {
                    step = step.min((p.row_upper[i] - activity[i]) / v);
                } else if v < 0. {
                    step = step.min((p.row_lower[i] - activity[i]) / v);
                }
                if step <= 0. {
                    break;
                }
            }
            if p.integrality[j] != Integrality::Continuous {
                step = step.floor();
            }
            if step <= 0. || !step.is_finite() {
                continue;
            }
            x[j] += d * step;
            for (&i, &a) in rows.iter().zip(coefficients) {
                activity[i] = (d * step).mul_add(a, activity[i]);
            }
        }
        let z = sign * compute_objective(p, &x);
        if z.is_finite() && z < value && is_integer_feasible(p, &x) {
            best.copy_from_slice(&x);
            value = z;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::CscMatrix;

    fn example() -> LpProblem {
        // The first item consumes both resources. Picking the two cheaper
        // items first gives a better integer point. The last move decreases
        // a continuous variable using a negative coefficient.
        LpProblem {
            name: String::new(),
            num_rows: 3,
            num_cols: 4,
            a_matrix: CscMatrix::from_raw(
                vec![0, 2, 3, 4, 5],
                vec![0, 1, 0, 1, 2],
                vec![1., -1., 1., -1., -2.],
                3,
                4,
            ),
            row_lower: vec![0., -1., 0.],
            row_upper: vec![1., 0., 1.],
            col_lower: vec![0., 0., 0., -5.],
            col_upper: vec![1., 1., 1., 0.],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Integer,
                Integrality::Continuous,
            ],
            sense: ObjSense::Minimize,
            cost: vec![-5., -4., -3., 1.],
            offset: 17.,
            row_names: vec![],
            col_names: vec![],
        }
    }

    #[test]
    fn exchange_moves_and_signed_rows_in_both_senses() {
        let mut p = example();
        for _ in 0..2 {
            let x = improve(&p, vec![0.; 4], Instant::now() + Duration::from_secs(1));
            assert!(is_integer_feasible(&p, &x));
            assert_eq!(x, vec![0., 1., 1., -0.5]);
            p.sense = ObjSense::Maximize;
            p.cost.iter_mut().for_each(|c| *c = -*c);
        }
    }

    #[test]
    fn deadline_and_cancellation_preserve_the_supplied_incumbent() {
        let p = example();
        let x = vec![1., 0., 0., 0.];
        assert_eq!(improve(&p, x.clone(), Instant::now()), x);
        let stop = xepa_core::execution::Stop::new(true.into());
        xepa_core::execution::with_stop(Some(stop), || {
            assert_eq!(
                improve(&p, x.clone(), Instant::now() + Duration::from_secs(1)),
                x
            );
        });
    }
}
