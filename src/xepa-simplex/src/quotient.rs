//! Compress interchangeable variables and constraints by repeated colour
//! refinement. A group is only a proposal. Verify lifted primal and dual
//! vectors on every original row and column before returning a result.
use crate::{
    SimplexConfig, SimplexStatus,
    session::{LpSession, check_solution},
};
use std::collections::HashMap;
use std::time::Instant;
use xepa_core::{CscMatrix, Integrality, LpProblem, ObjSense};
mod lift;
pub use lift::{FoldPlan, Vertex};

// These commutative fingerprints cheaply propose equitable partitions.
// Collisions or incomplete refinement can only cost a failed attempt, as
// the full KKT check below is mandatory even for a one-row quotient.
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x.wrapping_mul(0x94d049bb133111eb) ^ (x >> 31)
}
fn group(keys: impl Iterator<Item = (usize, u64)>, ids: &mut [usize]) -> Vec<usize> {
    let mut id = HashMap::new();
    let mut rep = Vec::new();
    for (i, (k, x)) in keys.enumerate() {
        ids[i] = *id.entry((k, x)).or_insert_with(|| {
            rep.push(i);
            rep.len() - 1
        });
    }
    rep
}
fn token(x: f64) -> u64 {
    if x == 0. { 0 } else { mix(x.to_bits()) }
}
fn pair(x: f64, y: f64) -> u64 {
    token(x) ^ token(y).rotate_left(31)
}
fn coeff(x: f64) -> u64 {
    if x.abs() < 1e8 && x.fract() == 0. {
        x as i64 as u64
    } else {
        token(x)
    }
}
/// Sparsify an optimal dual before expanding it over many copies of
/// each row. Keep the barrier primal, whose symmetry can be lost at a
/// vertex. If the pair is incompatible, keep both barrier vectors.
/// The caller must still check the expanded vectors on the original LP.
pub fn sparse_prices(
    q: LpProblem,
    x: &[f64],
    y: &[f64],
    end: Instant,
) -> Option<(Vec<f64>, usize)> {
    sparse_vertex(q, x, y, end).map(|v| (v.prices, v.iterations))
}

pub fn sparse_vertex(q: LpProblem, x: &[f64], y: &[f64], end: Instant) -> Option<Vertex> {
    let start = Instant::now();
    let left = end.checked_duration_since(start)?.as_secs_f64();
    let wide = q.num_cols > 2 * q.num_rows && q.num_rows >= 64;
    if q.num_cols == 0
        || (!wide && q.num_rows < 8 * q.num_cols)
        || left <= 0.
        || xepa_core::execution::cancelled()
        || !check_solution(&q, x, y)?.acceptable(1e-7)
    {
        return None;
    }
    let mut session = LpSession::new(q);
    let (_, r) = if wide {
        // On a wide quotient a vertex can break primal symmetry. Try only
        // sparse crossover for prices and reserve time for the full basis.
        let budget = std::time::Duration::from_secs_f64((left * 0.2).min(2.));
        session.try_crossover(x, y, start + budget)?
    } else {
        let seconds = end
            .checked_duration_since(Instant::now())?
            .as_secs_f64()
            .min(left * 0.75);
        session.crossover(x, y, seconds)
    };
    if r.status != SimplexStatus::Optimal
        || !session.has_basis()
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
        || !check_solution(session.model(), x, &r.y)?.acceptable(1e-7)
    {
        return None;
    }
    Vertex::from_session(&session, r)
}

/// Try a compressed relaxation using simplex. No full-size basis is implied.
pub fn solve(p: &LpProblem, end: Instant) -> Option<(Vec<f64>, Vec<f64>, f64, usize)> {
    with_solver(p, end, |q, t| {
        let mut lp = LpSession::new(q);
        let t = t.min(end.saturating_duration_since(Instant::now()).as_secs_f64());
        if t <= 0. {
            return None;
        }
        let result = lp.solve(SimplexConfig {
            use_perturbation: false,
            time_limit: t,
            ..Default::default()
        });
        (result.status == SimplexStatus::Optimal).then_some((result.x, result.y, result.iterations))
    })
}
/// Solve a proposed quotient with the caller's selected LP solver.
/// Return a lifted primal, row multipliers, objective and iteration count
/// only after checking the original LP. Never export infeasibility from a
/// restriction or rely on the solver's reported objective.
pub fn with_solver(
    p: &LpProblem,
    end: Instant,
    solver: impl FnOnce(LpProblem, f64) -> Option<(Vec<f64>, Vec<f64>, usize)>,
) -> Option<(Vec<f64>, Vec<f64>, f64, usize)> {
    with_partition(p, end, false, solver).map(|(x, y, obj, it, _)| (x, y, obj, it))
}

pub type FoldedSolution = (Vec<f64>, Vec<f64>, f64, usize, Option<FoldPlan>);

/// Retain the partition only for clients that will request a basis.
pub fn with_partition(
    p: &LpProblem,
    end: Instant,
    retain: bool,
    solver: impl FnOnce(LpProblem, f64) -> Option<(Vec<f64>, Vec<f64>, usize)>,
) -> Option<FoldedSolution> {
    let (m, n) = (p.num_rows, p.num_cols);
    if p.sense != ObjSense::Minimize
        || n < 32
        || m < 32
        || n > 500_000
        || m > 1_200_000
        || Instant::now() >= end
    {
        return None;
    }
    let mut cols = vec![0; n];
    let mut rows = vec![0; m];
    let mut cr = group(
        (0..n).map(|j| {
            (
                0,
                pair(p.col_lower[j], p.col_upper[j]) ^ token(p.cost[j]).rotate_left(17),
            )
        }),
        &mut cols,
    );
    let mut rr = group(
        (0..m).map(|i| (0, pair(p.row_lower[i], p.row_upper[i]))),
        &mut rows,
    );
    let mut row_sig = vec![0u64; m];
    let mut col_sig = vec![0u64; n];
    for _ in 0..12 {
        let old = (rr.len(), cr.len());
        if xepa_core::execution::cancelled()
            || Instant::now() >= end
            || cr.len() * 2 > n
            || cr.len() > 16000
        {
            return None;
        }
        row_sig.fill(0);
        for j in 0..n {
            let (is, vs) = p.a_matrix.col_slice(j);
            let key = mix(cols[j] as u64 + 1);
            for (&i, &v) in is.iter().zip(vs) {
                row_sig[i] = row_sig[i].wrapping_add(key.wrapping_mul(coeff(v)));
            }
        }
        let oldrows = rows.clone();
        rr = group(oldrows.into_iter().zip(row_sig.iter().copied()), &mut rows);
        for j in 0..n {
            let (is, vs) = p.a_matrix.col_slice(j);
            col_sig[j] = is.iter().zip(vs).fold(0u64, |s, (&i, &v)| {
                s.wrapping_add(mix(rows[i] as u64 + 1).wrapping_mul(coeff(v)))
            });
        }
        let oldcols = cols.clone();
        cr = group(oldcols.into_iter().zip(col_sig.iter().copied()), &mut cols);
        if old == (rr.len(), cr.len()) {
            break;
        }
    }
    let (r, c) = (rr.len(), cr.len());
    if Instant::now() >= end || c * 2 > n || r > 90000 || c > 12000 {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut ii = vec![];
    let mut jj = vec![];
    let mut vv = vec![];
    let mut work = vec![0.; c];
    let mut touched = vec![];
    let mut mark = vec![usize::MAX; c];
    for (k, &i) in rr.iter().enumerate() {
        let (js, vs) = a.row_slice(i);
        for (&j, &v) in js.iter().zip(vs) {
            let g = cols[j];
            if mark[g] != k {
                mark[g] = k;
                touched.push(g);
            }
            work[g] += v;
        }
        for g in touched.drain(..) {
            if work[g] != 0. {
                ii.push(k);
                jj.push(g);
                vv.push(work[g]);
            }
            work[g] = 0.;
        }
    }
    // Grouped variables share one value, so their costs add. Each
    // representative row gets one price, divided evenly when lifting.
    let mut cost = vec![0.; c];
    let mut count = vec![0usize; r];
    for &i in &rows {
        count[i] += 1;
    }
    for j in 0..n {
        cost[cols[j]] += p.cost[j];
    }
    let q = LpProblem {
        name: String::new(),
        num_rows: r,
        num_cols: c,
        offset: p.offset,
        sense: p.sense,
        cost,
        col_lower: cr.iter().map(|&j| p.col_lower[j]).collect(),
        col_upper: cr.iter().map(|&j| p.col_upper[j]).collect(),
        row_lower: rr.iter().map(|&j| p.row_lower[j]).collect(),
        row_upper: rr.iter().map(|&j| p.row_upper[j]).collect(),
        a_matrix: CscMatrix::from_coo(&ii, &jj, &vv, r, c),
        integrality: vec![Integrality::Continuous; c],
        row_names: vec![],
        col_names: vec![],
    };
    if Instant::now() >= end {
        return None;
    }
    let reduced = retain.then(|| q.clone());
    let (sx, sy, it) = solver(
        q,
        end.saturating_duration_since(Instant::now()).as_secs_f64(),
    )?;
    if Instant::now() >= end || sx.len() != c || sy.len() != r {
        return None;
    }
    let x: Vec<_> = cols.iter().map(|&j| sx[j]).collect();
    let y: Vec<_> = rows.iter().map(|&i| sy[i] / count[i] as f64).collect();
    let check = crate::session::check_grouped(p, &a, &x, &y)?;
    if !check.acceptable(1e-7) || xepa_core::execution::cancelled() {
        return None;
    }
    let plan = reduced.and_then(|reduced| {
        let mut col_count = vec![0usize; c];
        for &g in &cols {
            col_count[g] += 1;
        }
        let plan = FoldPlan {
            rows,
            cols,
            row_rep: rr,
            col_rep: cr,
            row_count: count,
            col_count,
            reduced,
        };
        plan.verify(p, &a, end)?;
        Some(plan)
    });
    Some((x, y, check.objective, it, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    fn repeated(n: usize) -> LpProblem {
        let ids: Vec<_> = (0..n).collect();
        let perm: Vec<_> = ids.iter().map(|i| (i * 7 + 1) % n).collect();
        LpProblem {
            name: "".into(),
            num_rows: n,
            num_cols: n,
            a_matrix: CscMatrix::from_coo(&ids, &perm, &vec![1.; n], n, n),
            col_lower: vec![0.; n],
            col_upper: vec![2.; n],
            row_lower: vec![1.; n],
            row_upper: vec![f64::INFINITY; n],
            cost: vec![2.; n],
            offset: -9.,
            sense: ObjSense::Minimize,
            integrality: vec![Integrality::Continuous; n],
            row_names: vec![],
            col_names: vec![],
        }
    }
    #[test]
    fn wide_prices_still_certify_the_interior_primal() {
        let mut q = repeated(192);
        q.num_rows = 64;
        q.row_lower = vec![1.; 64];
        q.row_upper = vec![f64::INFINITY; 64];
        let columns = (0..192).collect::<Vec<_>>();
        let rows = columns.iter().map(|j| j / 3).collect::<Vec<_>>();
        q.a_matrix = CscMatrix::from_coo(&rows, &columns, &[1.; 192], 64, 192);
        let x = [1. / 3.; 192];
        let y = [2.; 64];
        let end = Instant::now() + Duration::from_secs(5);
        assert!(sparse_prices(q.clone(), &x, &y, Instant::now()).is_none());
        assert!(sparse_prices(q.clone(), &[0.; 192], &y, end).is_none());
        let (prices, _) = sparse_prices(q.clone(), &x, &y, end).unwrap();
        assert!(check_solution(&q, &x, &prices).unwrap().acceptable(1e-9));
    }

    #[test]
    fn sparse_prices_concentrate_duplicate_row_multipliers() {
        let mut q = repeated(1);
        q.num_rows = 64;
        q.row_lower = vec![1.; 64];
        q.row_upper = vec![f64::INFINITY; 64];
        q.a_matrix = CscMatrix::from_coo(&(0..64).collect::<Vec<_>>(), &[0; 64], &[1.; 64], 64, 1);
        let y = [2. / 64.; 64];
        let end = Instant::now() + Duration::from_secs(5);
        assert!(sparse_prices(q.clone(), &[1.], &y, Instant::now()).is_none());
        assert!(sparse_prices(q.clone(), &[0.], &y, end).is_none());
        assert!(sparse_prices(q.clone(), &[1.], &[0.; 64], end).is_none());
        let (prices, _) = sparse_prices(q.clone(), &[1.], &y, end).unwrap();
        assert_eq!(prices.iter().filter(|&&v| v != 0.).count(), 1);
        assert!(check_solution(&q, &[1.], &prices).unwrap().acceptable(1e-9));
    }

    #[test]
    fn check_long_row_without_losing_small_terms() {
        let mut p = repeated(3);
        p.a_matrix = CscMatrix::from_coo(&[0, 0, 0], &[0, 1, 2], &[1e12, 1e-5, -1e12], 3, 3);
        p.row_lower = vec![1e-5, 0., 0.];
        p.row_upper = p.row_lower.clone();
        p.cost.fill(0.);
        let a = p.a_matrix.to_csr();
        let verify = |x: &[f64]| crate::session::check_grouped(&p, &a, x, &[0.; 3]).unwrap();
        assert!(verify(&[1.; 3]).acceptable(1e-9));
        assert!(!verify(&[1., 0., 1.]).acceptable(1e-7));
    }

    #[test]
    fn split_prices_and_sum_costs_for_permuted_copies() {
        let p = repeated(64);
        let (x, y, v, _) = solve(&p, Instant::now() + Duration::from_secs(2)).unwrap();
        assert_eq!(x, vec![1.; 64]);
        assert_eq!(y, vec![2.; 64]);
        assert_eq!(v, 119.);
    }
    #[test]
    fn refine_when_one_row_has_a_different_rhs() {
        let mut p = repeated(64);
        p.row_lower[1] = 1.5;
        let (x, y, v, _) = solve(&p, Instant::now() + Duration::from_secs(2)).unwrap();
        assert_eq!(v, 120.);
        assert_eq!(x[8], 1.5);
        assert!(check_solution(&p, &x, &y).unwrap().acceptable(1e-9));
    }
    #[test]
    fn reject_invalid_lifts_and_expired_attempts() {
        let p = repeated(64);
        let end = Instant::now() + Duration::from_secs(2);
        for (x, y) in [(1., 0.), (0., 128.), (f64::NAN, 128.), (1., f64::INFINITY)] {
            assert!(with_solver(&p, end, |_, _| Some((vec![x], vec![y], 1))).is_none());
        }
        assert!(with_solver(&p, end, |_, _| Some((vec![], vec![], 0))).is_none());
        assert!(with_solver(&p, Instant::now(), |_, _| panic!()).is_none());
    }
}
