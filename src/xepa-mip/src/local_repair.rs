//! Sparse feasibility correction for near-feasible integer assignments.
//!
//! Work in *changes* to the dispatch. Keeping unrelated variables fixed
//! lets a tiny LP repair a long chain of binding constraints at once.
//! Failure to solve a restriction has no implications for the tree.
use std::time::Instant;
use xepa_core::{CsrMatrix, Integrality, LpProblem, ObjSense};
use xepa_simplex::solve::{DualSimplexSolver, SimplexConfig, SimplexStatus};

// Low-degree recourse can outnumber the rows it repairs. Bound the
// storage separately so wide, sparse neighborhoods can still be tried.
const MAX_COLS: usize = 16384;
const MAX_NNZ: usize = 262144;
const MAX_ROWS: usize = 16384;

// A violation can often be absorbed by a local slack whose other entry
// feeds a shared accounting row. Solve the leaves before their totals.
// Unlike a box around each LP correction, this permits a total to move
// by the sum of hundreds of same-sign residuals. Never relax a model bound.
fn repair_leaves(
    p: &LpProblem,
    rows: &CsrMatrix,
    x: &[f64],
    activity: &[f64],
    frontier: &[usize],
    end: Instant,
) -> Option<Vec<f64>> {
    let mut y = x.to_vec();
    let mut ax = activity.to_vec();
    let sign = if p.sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    for pass in 0..2 {
        let count = if pass == 0 {
            frontier.len()
        } else {
            p.num_rows
        };
        for k in 0..count {
            if k % 512 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
                return None;
            }
            let i = if pass == 0 { frontier[k] } else { k };
            let delta = ax[i].clamp(p.row_lower[i], p.row_upper[i]) - ax[i];
            if delta.abs() <= 2e-9 {
                continue;
            }
            let (js, vs) = rows.row_slice(i);
            let mut choice = None;
            let mut best = f64::INFINITY;
            for (&j, &v) in js.iter().zip(vs) {
                let degree = p.a_matrix.col_ptrs[j + 1] - p.a_matrix.col_ptrs[j];
                if degree > 2 - pass || p.integrality[j] != Integrality::Continuous || v == 0. {
                    continue;
                }
                let next = y[j] + delta / v;
                if !next.is_finite() || next < p.col_lower[j] || next > p.col_upper[j] {
                    continue;
                }
                let change = sign * p.cost[j] * (next - y[j]);
                if change < best {
                    choice = Some((j, next));
                    best = change;
                }
            }
            let Some((j, next)) = choice else {
                if pass == 1 {
                    return None;
                }
                continue;
            };
            let (is, coeffs) = p.a_matrix.col_slice(j);
            for (&r, &v) in is.iter().zip(coeffs) {
                ax[r] = v.mul_add(next - y[j], ax[r]);
            }
            y[j] = next;
        }
    }
    crate::heuristics::valid_incumbent(p, &y).then_some(y)
}

pub fn repair(p: &LpProblem, rows: &CsrMatrix, x: &[f64], end: Instant) -> Option<Vec<f64>> {
    let mut activity = vec![0.; p.num_rows];
    p.a_matrix.matvec(x, &mut activity);
    let mut frontier = Vec::new();
    let mut radius = 0_f64;
    for (i, &v) in activity.iter().enumerate() {
        let residual = (v - p.row_upper[i]).max(p.row_lower[i] - v);
        if !v.is_finite() || residual > 1e-4 {
            return None;
        }
        if residual > 2e-9 {
            if frontier.len() >= MAX_ROWS {
                return None;
            }
            frontier.push(i);
            radius = radius.max(residual);
        }
    }
    if frontier.is_empty() {
        return None;
    }
    if frontier.len() >= 64
        && let Some(repaired) = repair_leaves(p, rows, x, &activity, &frontier, end)
    {
        return Some(repaired);
    }
    // Scale corrections near unity even for residuals below 1e-7.
    // Powers of two preserve the significand of ordinary bound differences.
    let unit = 2_f64.powi(radius.log2().ceil() as i32);
    let mut seen = vec![false; p.num_cols];
    let mut local = vec![usize::MAX; p.num_rows];
    let mut cols = Vec::new();
    let mut starts = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    let (mut lhs, mut rhs) = (Vec::new(), Vec::new());
    for depth in 0..32 {
        let mut next = Vec::new();
        let before = cols.len();
        'expand: for i in frontier {
            if Instant::now() >= end || xepa_core::execution::cancelled() {
                return None;
            }
            // Expand through two-variable links. For wider rows, first
            // try recourse in at most one other row. For dense aggregates
            // add only singleton slacks. This avoids opening the entire
            // connected component for one tiny residual.
            let ids = rows.row_slice(i).0;
            let degree_limit = match ids.len() {
                _ if depth == 0 => usize::MAX,
                0..=2 => usize::MAX,
                3..=64 => 2,
                _ => 1,
            };
            for &j in ids {
                let (ids, coeffs) = p.a_matrix.col_slice(j);
                if ids.len() > degree_limit {
                    continue;
                }
                if p.integrality[j] != Integrality::Continuous
                    || p.col_lower[j] == p.col_upper[j]
                    || std::mem::replace(&mut seen[j], true)
                {
                    continue;
                }
                if cols.len() == MAX_COLS || indices.len() + ids.len() > MAX_NNZ {
                    // A partial neighborhood is still a valid restriction.
                    break 'expand;
                }
                cols.push(j);
                lo.push(((p.col_lower[j] - x[j]) / unit).max(-64.));
                hi.push(((p.col_upper[j] - x[j]) / unit).min(64.));
                for (&k, &a) in ids.iter().zip(coeffs) {
                    if local[k] == usize::MAX {
                        if lhs.len() == MAX_ROWS {
                            return None;
                        }
                        local[k] = lhs.len();
                        let l = (p.row_lower[k] - activity[k]) / unit;
                        let u = (p.row_upper[k] - activity[k]) / unit;
                        lhs.push(l);
                        rhs.push(u);
                        if l >= -64. || u <= 64. {
                            next.push(k);
                        }
                    }
                    indices.push(local[k]);
                    values.push(a);
                }
                starts.push(indices.len());
            }
        }
        if cols.len() == before {
            break;
        }
        let cfg = SimplexConfig {
            time_limit: end.checked_duration_since(Instant::now())?.as_secs_f64(),
            max_iterations: 4096,
            use_crash: false,
            use_perturbation: false,
            ..Default::default()
        };
        // Minimize the change in the original objective. A feasibility-only
        // solve can put a costly slack at either edge of the correction box.
        // The unit is common to all columns, so it cancels. Normalize the
        // largest coefficient before solving in the simplex minimization API.
        let scale = cols.iter().map(|&j| p.cost[j].abs()).fold(0.0, f64::max);
        let sign = if p.sense == ObjSense::Minimize {
            1.0
        } else {
            -1.0
        };
        let costs: Vec<_> = cols
            .iter()
            .map(|&j| {
                if scale == 0.0 {
                    0.0
                } else {
                    sign * (p.cost[j] / scale)
                }
            })
            .collect();
        let r = DualSimplexSolver::new(cfg).solve(
            lhs.len(),
            cols.len(),
            &starts,
            &indices,
            &values,
            &costs,
            &lo,
            &hi,
            &lhs,
            &rhs,
        );
        if r.status == SimplexStatus::Optimal {
            let mut repaired = x.to_vec();
            for (&j, &d) in cols.iter().zip(&r.x) {
                repaired[j] = unit.mul_add(d, x[j]).clamp(p.col_lower[j], p.col_upper[j]);
            }
            if crate::heuristics::valid_incumbent(p, &repaired) {
                return Some(repaired);
            }
        }
        frontier = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::{CscMatrix, ObjSense};

    #[test]
    fn shared_total_can_move_by_more_than_the_local_trust_radius() {
        // Every leaf needs a correction, and the last row charges their sum.
        let n = 257;
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        for j in 0..n {
            rows.extend([j, n]);
            cols.extend([j, j]);
            vals.extend([1., 1.]);
        }
        rows.push(n);
        cols.push(n);
        vals.push(-1.);
        let mut p = chain(1);
        p.num_rows = n + 1;
        p.num_cols = n + 2;
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, n + 1, n + 2);
        p.col_lower = vec![0.; n + 2];
        p.col_upper = vec![1.; n + 2];
        p.integrality = vec![Integrality::Continuous; n + 2];
        p.integrality[n + 1] = Integrality::Binary;
        p.cost = vec![0.; n + 2];
        p.cost[n] = 1e9;
        let correction = 2_f64.powi(-24);
        p.row_lower = vec![correction; n + 1];
        p.row_lower[n] = 0.;
        p.row_upper = p.row_lower.clone();
        let a = p.a_matrix.to_csr();
        let x = vec![0.; n + 2];
        let end = Instant::now() + Duration::from_secs(1);
        let y = repair(&p, &a, &x, end).unwrap();
        assert_eq!(y[n], n as f64 * correction);
        assert_eq!(y[n + 1], 0.);
        assert!(crate::heuristics::valid_incumbent(&p, &y));
        p.col_upper[n] = correction;
        assert!(repair(&p, &a, &x, end).is_none());
        p.col_upper[n] = 1.;
        p.integrality[n] = Integrality::Binary;
        assert!(repair(&p, &a, &x, end).is_none());
    }

    fn chain(n: usize) -> LpProblem {
        // x_0 <= 1, x_i - x_(i-1) <= 0. A feasible correction
        // requires compensating every x_i with its own dispatch y_i.
        let mut r = vec![];
        let mut c = vec![];
        let mut a = vec![];
        for i in 0..n {
            let mut push = |row, col, v| {
                r.push(row);
                c.push(col);
                a.push(v);
            };
            push(i, i, 1.);
            if i != 0 {
                push(i, i - 1, -1.);
            }
            push(n + i, i, 1.);
            push(n + i, n + i, 1.);
            push(n + i, 2 * n, 1.);
        }
        let mut hi = vec![0.; 2 * n];
        hi[0] = 1.;
        hi[n..].fill(3.);
        let mut lo = hi.clone();
        lo[..n].fill(f64::NEG_INFINITY);
        let mut kinds = vec![Integrality::Continuous; 2 * n + 1];
        kinds[2 * n] = Integrality::Binary;
        LpProblem {
            name: String::new(),
            num_rows: 2 * n,
            num_cols: 2 * n + 1,
            a_matrix: CscMatrix::from_coo(&r, &c, &a, 2 * n, 2 * n + 1),
            cost: vec![0.; 2 * n + 1],
            col_lower: vec![0.; 2 * n + 1],
            col_upper: vec![2.; 2 * n + 1],
            row_lower: lo,
            row_upper: hi,
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: kinds,
        }
    }

    #[test]
    fn repair_uses_the_cheaper_dispatch_in_both_objective_senses() {
        for (sense, sign) in [(ObjSense::Minimize, 1.), (ObjSense::Maximize, -1.)] {
            for expensive in [0, 1] {
                let mut p = chain(1);
                p.sense = sense;
                p.row_upper[0] = 2.;
                p.cost[expensive] = sign * 1e9;
                p.cost[1 - expensive] = sign;
                let x = [1., 1. - 5e-7, 1.];
                let y = repair(
                    &p,
                    &p.a_matrix.to_csr(),
                    &x,
                    Instant::now() + Duration::from_secs(1),
                )
                .unwrap();
                assert!(crate::heuristics::valid_incumbent(&p, &y));
                assert!(y[expensive] < x[expensive]);
                assert_eq!(y[2], 1.);
            }
        }
    }

    #[test]
    fn repair_keeps_wide_sparse_recourse() {
        let rows = 128;
        let n = rows * 34;
        let mut p = chain(n / 2);
        // Independent dispatch balances with many adjustable quantities.
        // The number of columns alone used to exhaust the work budget.
        p.num_rows = rows;
        p.row_lower = vec![34.; rows];
        p.row_upper = p.row_lower.clone();
        let r: Vec<_> = (0..n).map(|j| j % rows).collect();
        let c: Vec<_> = (0..n).collect();
        p.a_matrix = CscMatrix::from_coo(&r, &c, &vec![1.; n], rows, n + 1);
        let mut x = vec![1.; n + 1];
        x[..rows].fill(1. + 3e-8);
        assert!(!crate::heuristics::valid_incumbent(&p, &x));
        let y = repair(
            &p,
            &p.a_matrix.to_csr(),
            &x,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap();
        assert!(crate::heuristics::valid_incumbent(&p, &y));
    }

    #[test]
    fn joint_repair_preserves_integers_and_incident_rows() {
        let n = 24;
        let p = chain(n);
        let mut x = vec![1.; 2 * n + 1];
        for i in 0..n {
            x[i] += 4.73e-8 * (i + 1) as f64;
            x[n + i] = 2. - x[i];
        }
        let rows = p.a_matrix.to_csr();
        assert!(!crate::heuristics::valid_incumbent(&p, &x));
        let y = repair(&p, &rows, &x, Instant::now() + Duration::from_secs(1)).unwrap();
        assert_eq!(y[2 * n], 1.);
        assert!(crate::heuristics::valid_incumbent(&p, &y));
        assert!(repair(&p, &rows, &x, Instant::now()).is_none());
    }

    #[test]
    fn never_uses_an_integer_to_repair_the_relaxation() {
        let mut p = chain(1);
        p.col_upper[1] = 1. - 5e-8;
        let x = [1. + 5e-8, 1. - 5e-8, 1.];
        assert!(
            repair(
                &p,
                &p.a_matrix.to_csr(),
                &x,
                Instant::now() + Duration::from_secs(1)
            )
            .is_none()
        );
    }
}
