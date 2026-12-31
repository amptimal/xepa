//! Short certificates for terminal presolve results. Work only with
//! original rows, cost and integer domains. A direction without a feasible
//! integer base point does not establish unboundedness.
use super::{Integrality, LpProblem};
use xepa_core::certificate::{Model, improving_ray};

fn domain(p: &LpProblem, j: usize) -> (f64, f64) {
    let (l, u) = (p.col_lower[j], p.col_upper[j]);
    match p.integrality[j] {
        Integrality::Continuous => (l, u),
        Integrality::Binary => (l.ceil().max(0.), u.floor().min(1.)),
        Integrality::Integer => (l.ceil(), u.floor()),
    }
}

pub(super) fn contradiction(p: &LpProblem) -> bool {
    let mut min = vec![0.; p.num_rows];
    let mut max = vec![0.; p.num_rows];
    let a = &p.a_matrix;
    for j in 0..p.num_cols {
        let (l, u) = domain(p, j);
        if l > u {
            return true;
        }
        for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
            let i = a.row_indices[k];
            let c = a.values[k];
            if c == 0. {
                continue;
            }
            let (low, high) = if c > 0. { (l, u) } else { (u, l) };
            min[i] = c.mul_add(low, min[i]).next_down();
            max[i] = c.mul_add(high, max[i]).next_up();
        }
    }
    (0..p.num_rows).any(|i| {
        min[i] > p.row_upper[i] || max[i] < p.row_lower[i] || p.row_lower[i] > p.row_upper[i]
    })
}

pub(super) fn recession(p: &LpProblem) -> bool {
    let mut anchor = Vec::with_capacity(p.num_cols);
    let mut ray = vec![0.; p.num_cols];
    let mut found = false;
    // The tree normalizes maximization before invoking presolve.
    for (j, d) in ray.iter_mut().enumerate() {
        let (l, u) = domain(p, j);
        if l > u {
            return false;
        }
        anchor.push(0_f64.clamp(l, u));
        if !found
            && ((p.cost[j] < 0. && u == f64::INFINITY)
                || (p.cost[j] > 0. && l == f64::NEG_INFINITY))
        {
            let sign = -p.cost[j].signum();
            let a = &p.a_matrix;
            if (a.col_ptrs[j]..a.col_ptrs[j + 1]).all(|k| {
                let i = a.row_indices[k];
                let v = sign * a.values[k];
                (v <= 0. || p.row_upper[i] == f64::INFINITY)
                    && (v >= 0. || p.row_lower[i] == f64::NEG_INFINITY)
            }) {
                *d = sign;
                found = true;
            }
        }
    }
    found && improving_ray(&Model::from(p), &ray, Some(&anchor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomposition::Rows;
    #[test]
    fn an_improving_direction_needs_an_integer_anchor() {
        let mut rows = Rows::default();
        rows.add([(0, 1.)], 0.5, 0.5);
        let mut p = rows.model(vec![0., -1.], vec![0.; 2], vec![1., f64::INFINITY]);
        p.integrality[0] = Integrality::Integer;
        assert!(!recession(&p));
        p.row_lower[0] = 0.;
        assert!(recession(&p));
        p.col_lower[0] = 0.1;
        assert!(contradiction(&p));
        p.row_upper[0] = 1.;
        assert!(!contradiction(&p));
    }
}
