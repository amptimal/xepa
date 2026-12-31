//! Try a monotone continuous completion followed by discrete covering moves.
//! All row activities are approximate and local to candidate generation.
use super::*;
use std::collections::VecDeque;
use xepa_core::CsrMatrix;

const WORK_LIMIT: usize = 8_000_000;

fn interrupted(end: Instant) -> bool {
    Instant::now() >= end || xepa_core::execution::cancelled()
}

pub(super) fn start(p: &LpProblem, end: Instant) -> Option<(Vec<f64>, f64)> {
    if p.num_rows > 200_000
        || p.num_cols > 100_000
        || p.a_matrix.nnz() > 1_000_000
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
        || !p.integrality.contains(&Integrality::Continuous)
    {
        return None;
    }
    let mut x = Vec::with_capacity(p.num_cols);
    for j in 0..p.num_cols {
        if j % 1024 == 0 && interrupted(end) {
            return None;
        }
        let v = if p.integrality[j] == Integrality::Continuous {
            if p.cost[j] != 0. {
                return None;
            }
            p.col_lower[j]
        } else {
            if p.col_lower[j] != 0. || p.col_upper[j] != 1. {
                return None;
            }
            if p.cost[j] < 0. { 1. } else { 0. }
        };
        if !v.is_finite() {
            return None;
        }
        x.push(v);
    }
    let a = p.a_matrix.to_csr();
    let mut activity = vec![0.; p.num_rows];
    p.a_matrix.matvec(&x, &mut activity);
    let mut queue = order(p, &activity, &a, end)?;
    let mut pending = vec![false; p.num_rows];
    for &i in &queue {
        pending[i] = true;
    }
    let mut work = 0usize;
    let mut visits = 0;
    // A cycle or a saturated continuous column may prevent completion.
    // Neither case is a reason to prune the original model.
    while let Some(i) = queue.pop_front() {
        visits += 1;
        if visits % 256 == 0 && interrupted(end) {
            return None;
        }
        pending[i] = false;
        let r = residual(p, i, activity[i]);
        if r.abs() <= 1e-9 {
            continue;
        }
        let (cols, values) = a.row_slice(i);
        work += cols.len() + 1;
        if work > WORK_LIMIT {
            return None;
        }
        let mut choice = None;
        for (&j, &v) in cols.iter().zip(values) {
            if p.integrality[j] == Integrality::Continuous && v * r > 0. && x[j] < p.col_upper[j] {
                choice = Some((j, (r / v).min(p.col_upper[j] - x[j])));
                break;
            }
        }
        let Some((j, d)) = choice else {
            continue;
        };
        x[j] += d;
        let (rows, values) = p.a_matrix.col_slice(j);
        work += rows.len();
        for (&k, &v) in rows.iter().zip(values) {
            activity[k] = v.mul_add(d, activity[k]);
            if !pending[k] && residual(p, k, activity[k]).abs() > 1e-9 {
                pending[k] = true;
                queue.push_back(k);
            }
        }
    }
    let y = cover(p, &a, &mut x, &mut activity, work, end)?;
    if interrupted(end) {
        return None;
    }
    let bound = relaxation::enclosed_bound(p, &y, &p.col_lower, &p.col_upper)?;
    Some((x, bound))
}

fn residual(p: &LpProblem, i: usize, v: f64) -> f64 {
    if v < p.row_lower[i] {
        p.row_lower[i] - v
    } else if v > p.row_upper[i] {
        p.row_upper[i] - v
    } else {
        0.
    }
}

// Repair remaining rows using flips ordered by cost per unit of
// violation removed. Skip moves that worsen any other row. Marginal
// prices are only hints for the independent interval support check.
fn cover(
    p: &LpProblem,
    a: &CsrMatrix,
    x: &mut [f64],
    activity: &mut [f64],
    mut work: usize,
    end: Instant,
) -> Option<Vec<f64>> {
    let mut y = vec![0.; p.num_rows];
    let mut options = Vec::new();
    for i in 0..p.num_rows {
        if i % 256 == 0 && interrupted(end) {
            return None;
        }
        let r = residual(p, i, activity[i]);
        if r.abs() <= 1e-9 {
            continue;
        }
        let (cols, values) = a.row_slice(i);
        if cols.len() > 2048 {
            return None;
        }
        options.clear();
        for (&j, &v) in cols.iter().zip(values) {
            if p.integrality[j] == Integrality::Continuous {
                continue;
            }
            let d = 1. - 2. * x[j];
            let gain = d * v * r.signum();
            if gain > 0. {
                options.push((j, d, gain, p.cost[j] * d / gain));
            }
        }
        options.sort_unstable_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.2.total_cmp(&a.2)));
        let mut need = r.abs();
        for &(j, d, gain, price) in &options {
            if gain > need + 1e-8 {
                continue;
            }
            let (rows, values) = p.a_matrix.col_slice(j);
            work += rows.len();
            if work > WORK_LIMIT || interrupted(end) {
                return None;
            }
            if rows.iter().zip(values).any(|(&k, &v)| {
                let after = residual(p, k, v.mul_add(d, activity[k]));
                after.abs() > residual(p, k, activity[k]).abs() + 1e-9
            }) {
                continue;
            }
            x[j] += d;
            for (&k, &v) in rows.iter().zip(values) {
                activity[k] = v.mul_add(d, activity[k]);
            }
            need -= gain;
            y[i] = r.signum() * price.max(0.);
            if need <= 1e-9 {
                break;
            }
        }
        if need > 1e-9 {
            return None;
        }
    }
    Some(y)
}

// Seed the work queue in dependency order. When increasing x can
// repair row i but worsens row k, settle i before k. Only initially
// violated rows need ordering. Cycles go on the ordinary repair queue.
fn order(p: &LpProblem, activity: &[f64], a: &CsrMatrix, end: Instant) -> Option<VecDeque<usize>> {
    let mut sign = vec![0.; p.num_rows];
    let mut pending = vec![0usize; p.num_rows];
    let mut incoming = vec![0usize; p.num_cols];
    let mut active = Vec::new();
    for (i, &v) in activity.iter().enumerate() {
        if i % 2048 == 0 && interrupted(end) {
            return None;
        }
        if v < p.row_lower[i] {
            sign[i] = 1.;
        } else if v > p.row_upper[i] {
            sign[i] = -1.;
        } else {
            continue;
        }
        active.push(i);
    }
    for j in 0..p.num_cols {
        if j % 1024 == 0 && interrupted(end) {
            return None;
        }
        if p.integrality[j] != Integrality::Continuous {
            continue;
        }
        let (idx, vals) = p.a_matrix.col_slice(j);
        incoming[j] = idx
            .iter()
            .zip(vals)
            .filter(|&(&i, &v)| sign[i] * v > 0.)
            .count();
        if incoming[j] > 0 {
            for (&i, &v) in idx.iter().zip(vals) {
                if sign[i] * v < 0. {
                    pending[i] += 1;
                }
            }
        }
    }

    let mut q: VecDeque<_> = active
        .iter()
        .copied()
        .filter(|&i| pending[i] == 0)
        .collect();
    let mut head = 0;
    while head < q.len() {
        if head % 512 == 0 && interrupted(end) {
            return None;
        }
        let i = q[head];
        head += 1;
        let (cols, vals) = a.row_slice(i);
        for (&j, &v) in cols.iter().zip(vals) {
            if sign[i] * v <= 0. || incoming[j] == 0 {
                continue;
            }
            incoming[j] -= 1;
            if incoming[j] == 0 {
                let (rows, weights) = p.a_matrix.col_slice(j);
                for (&k, &a) in rows.iter().zip(weights) {
                    if sign[k] * a < 0. {
                        pending[k] -= 1;
                        if pending[k] == 0 {
                            q.push_back(k);
                        }
                    }
                }
            }
        }
    }
    q.extend(active.into_iter().filter(|&i| pending[i] > 0));
    Some(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    // Chain rows have both orientations. A binary with a superficially
    // attractive price cannot be selected without breaking its side row.
    fn chain(n: usize, stride: usize) -> LpProblem {
        let mut rows = vec![];
        let mut cols = vec![];
        let mut values = vec![];
        let mut lower = vec![f64::NEG_INFINITY; n + 2];
        let mut upper = vec![f64::INFINITY; n + 2];
        let mut add = |i, j, v| {
            rows.push(i);
            cols.push(j);
            values.push(v);
        };
        for j in 0..n {
            let i = j * stride % n;
            let sign = if i % 2 == 0 { 1. } else { -1. };
            add(i, j, sign);
            if j > 0 {
                add(i, j - 1, -sign);
            }
            if sign == 1. {
                lower[i] = 2.;
            } else {
                upper[i] = -2.;
            }
        }
        for j in n..n + 3 {
            add(n, j, 1.);
        }
        lower[n] = 2.;
        upper[n + 1] = 2. * n as f64;
        add(n + 1, n - 1, 1.);
        add(n + 1, n, 1.);
        let mut cost = vec![0.; n];
        cost.extend([1.; 3]);
        let mut kind = vec![Integrality::Continuous; n];
        kind.extend([Integrality::Binary; 3]);
        let mut hi = vec![f64::INFINITY; n];
        hi.extend([1.; 3]);
        LpProblem {
            name: "chain".into(),
            num_rows: n + 2,
            num_cols: n + 3,
            cost,
            integrality: kind,
            row_lower: lower,
            row_upper: upper,
            col_lower: vec![0.; n + 3],
            col_upper: hi,
            sense: ObjSense::Minimize,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &values, n + 2, n + 3),
            offset: 3.,
            row_names: vec![],
            col_names: vec![],
        }
    }

    #[test]
    fn signed_dependencies_survive_row_reordering_and_block_a_cover_move() {
        for stride in 1..37 {
            let p = chain(37, stride);
            let end = Instant::now() + Duration::from_secs(1);
            let (x, lower) = start(&p, end).unwrap();
            assert!(heuristics::valid_incumbent(&p, &x));
            assert_eq!(&x[36..], &[74., 0., 1., 1.]);
            assert!(lower <= 5. && lower > 4.999999);
            let mut solver = MipSolver::new(p);
            let result = solver.solve();
            assert_eq!(result.status, MipStatus::Optimal);
            if crate::DIAGNOSTIC {
                assert_eq!(result.stats.lp_solves, 0);
            }
            assert_eq!(result.upper_bound, 5.);
        }
    }

    #[test]
    fn expired_unsupported_and_blocked_proposals_leave_domains_intact() {
        let mut p = chain(37, 36);
        assert!(start(&p, Instant::now()).is_none());
        let end = Instant::now() + Duration::from_secs(1);
        p.cost[0] = 1.;
        assert!(start(&p, end).is_none());
        p.cost[0] = 0.;
        p.col_upper[36] = 73.;
        assert!(start(&p, end).is_none());
        assert!(p.col_lower.iter().all(|&v| v == 0.));
        assert_eq!(p.col_upper[36], 73.);
    }
}
