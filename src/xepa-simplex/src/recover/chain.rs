//! Recover a basis through interleaved singleton, forcing and parallel rows.
//! The stack supplies pivot proposals only. The original matrix supplies
//! the rank test, exact triangular back substitution and KKT check.
use super::{LpProblem, ObjSense, PostsolveStep, PresolveResult, SimplexBasis, VarStatus};
use crate::{SimplexConfig, SimplexResult, session};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use std::time::Instant;

fn stopped(end: impl Into<Option<Instant>>) -> bool {
    xepa_core::execution::cancelled() || end.into().is_some_and(|t| Instant::now() >= t)
}

fn propose(
    p: &LpProblem,
    ps: &PresolveResult,
    reduced_y: &[f64],
    mut basis: SimplexBasis,
    x: &[f64],
    activity: &[f64],
    end: Instant,
) -> Option<(SimplexBasis, Vec<f64>)> {
    use PostsolveStep::*;
    let n = p.num_cols;
    let sign = if p.sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut y = vec![0.; p.num_rows];
    for (&i, &v) in ps.row_mapping.iter().zip(reduced_y) {
        y[i] = v;
    }
    let mut lower = p.row_lower.clone();
    let mut upper = p.row_upper.clone();
    let mut basic: Vec<_> = basis
        .var_status
        .iter()
        .map(|&s| s == VarStatus::Basic)
        .collect();

    // A singleton column has already redistributed its cost to the
    // surviving columns. Include that contribution even when the column
    // will only be reinserted much later in the reverse walk.
    for (k, step) in ps.postsolve_stack.iter().enumerate() {
        if k % 1024 == 0 && stopped(end) {
            return None;
        }
        match *step {
            SingletonColumn { col, .. } | FreeColSingleton { col, .. } => {
                step.restore_row_price(&mut y, p.sense)?;
                basic[col] = true;
            }
            FixedVariable { col, .. } | DominatedColumn { col, .. } => basic[col] = false,
            SingletonRow { col, row, .. } if !basic[n + row] => {
                basic[col] = false;
                basic[n + row] = true;
            }
            ParallelRow {
                row_kept: i,
                row_removed: r,
                scale,
                lower_from_removed,
                upper_from_removed,
            } => {
                if lower_from_removed {
                    lower[i] = if scale > 0. { lower[r] } else { upper[r] } / scale;
                }
                if upper_from_removed {
                    upper[i] = if scale > 0. { upper[r] } else { lower[r] } / scale;
                }
            }
            BoundTightened { .. }
            | SingletonRow { .. }
            | EmptyRow { .. }
            | RedundantRow { .. }
            | ForcingRow { .. } => {}
            // A substitution changing the matrix needs the general lift.
            _ => return None,
        }
    }
    for (k, step) in ps.postsolve_stack.iter().rev().enumerate() {
        if k % 1024 == 0 && stopped(end) {
            return None;
        }
        match *step {
            ParallelRow {
                row_kept,
                row_removed,
                ..
            } => {
                step.restore_row_price(&mut y, p.sense)?;
                if y[row_removed] != 0. {
                    basic[n + row_removed] = false;
                    basic[n + row_kept] = true;
                }
            }
            SingletonRow {
                col,
                row,
                coeff,
                old_lower,
                old_upper,
            } => {
                if basic[col]
                    || (activity[row] - lower[row])
                        .abs()
                        .min((activity[row] - upper[row]).abs())
                        > 1e-7
                {
                    continue;
                }
                let rc = session::price(p, col, &y);
                let above = x[col] > old_lower + 1e-7;
                let below = x[col] < old_upper - 1e-7;
                if (above && below) || (above && sign * rc > 0.) || (below && sign * rc < 0.) {
                    y[row] = rc / coeff;
                    basic[col] = true;
                    basic[n + row] = false;
                }
            }
            ForcingRow {
                row,
                ref fixed_vars,
            } => {
                let mut at_min = (activity[row] - upper[row]).abs() <= 1e-7;
                let mut lead = None;
                let mut best = 0.;
                for (idx, &(j, v)) in fixed_vars.iter().enumerate() {
                    let (rows, values) = p.a_matrix.col_slice(j);
                    let a = rows
                        .iter()
                        .zip(values)
                        .filter(|&(&i, _)| i == row)
                        .map(|(_, v)| *v)
                        .sum::<f64>();
                    if a == 0. {
                        return None;
                    }
                    if idx == 0 && at_min && (activity[row] - lower[row]).abs() <= 1e-7 {
                        at_min = (a > 0.) == (v == p.col_lower[j]);
                    }
                    let delta = session::price(p, j, &y) / a;
                    let gain = if at_min { -sign * delta } else { sign * delta };
                    if gain > best {
                        best = gain;
                        lead = Some((j, delta));
                    }
                }
                if let Some((j, delta)) = lead {
                    y[row] = delta;
                    basic[j] = true;
                    basic[n + row] = false;
                }
            }
            _ => {}
        }
    }
    basis.basic_vars.clear();
    for (j, &member) in basic.iter().enumerate() {
        if member {
            basis.var_status[j] = VarStatus::Basic;
            basis.basic_vars.push(j);
        } else {
            let (v, l, u) = if j < n {
                (x[j], p.col_lower[j], p.col_upper[j])
            } else {
                let i = j - n;
                (-activity[i], -p.row_upper[i], -p.row_lower[i])
            };
            basis.var_status[j] = if l == u {
                VarStatus::Fixed
            } else if (v - l).abs() <= 1e-7 && (v - l).abs() <= (v - u).abs() {
                VarStatus::AtLower
            } else if (v - u).abs() <= 1e-7 {
                VarStatus::AtUpper
            } else if !l.is_finite() && !u.is_finite() && v.abs() <= 1e-7 {
                VarStatus::FreeNonbasic
            } else {
                return None;
            };
        }
    }
    if basis.basic_vars.len() != p.num_rows || y.iter().any(|v| !v.is_finite()) {
        return None;
    }
    basis.rebuild_index();
    Some((basis, y))
}

struct Triangle {
    pivots: Vec<(usize, usize, f64)>,
    active: Vec<bool>,
    basic: Vec<bool>,
}

impl Triangle {
    // Unit logical columns are implicit. A row with a single remaining
    // structural entry is an exact pivot regardless of its column norm.
    fn split(p: &LpProblem, b: &SimplexBasis, end: Option<Instant>) -> Option<Self> {
        let n = p.num_cols;
        if b.var_status.len() != n + p.num_rows {
            return None;
        }
        let mut basic: Vec<_> = b.var_status[..n]
            .iter()
            .map(|&s| s == VarStatus::Basic)
            .collect();
        let mut active: Vec<_> = b.var_status[n..]
            .iter()
            .map(|&s| s != VarStatus::Basic)
            .collect();
        let mut degree = vec![0usize; p.num_rows];
        let mut index = vec![0usize; p.num_rows];
        for (j, &member) in basic.iter().enumerate() {
            if member {
                for &i in p.a_matrix.col_slice(j).0 {
                    degree[i] += 1;
                    index[i] ^= j;
                }
            }
        }
        let mut queue: Vec<_> = (0..p.num_rows)
            .filter(|&i| active[i] && degree[i] == 1)
            .collect();
        let mut pivots = Vec::new();
        while let Some(i) = queue.pop() {
            if pivots.len() % 256 == 0 && stopped(end) {
                return None;
            }
            let j = index[i];
            if degree[i] != 1 || !basic[j] {
                return None;
            }
            basic[j] = false;
            active[i] = false;
            let (rows, vals) = p.a_matrix.col_slice(j);
            let mut pivot = 0.;
            for (&r, &a) in rows.iter().zip(vals) {
                if r == i {
                    pivot = a;
                }
                degree[r] -= 1;
                index[r] ^= j;
                if active[r] && degree[r] == 1 {
                    queue.push(r);
                }
            }
            if pivot == 0. {
                return None;
            }
            pivots.push((i, j, pivot));
        }
        Some(Self {
            pivots,
            active,
            basic,
        })
    }

    fn vertex(
        &self,
        p: &LpProblem,
        basis: &SimplexBasis,
        threshold: f64,
        y: &mut [f64],
    ) -> Option<Vec<f64>> {
        use VarStatus::*;
        y.fill(0.);
        let mut rhs: Vec<_> = basis.var_status[p.num_cols..]
            .iter()
            .enumerate()
            .map(|(i, s)| match s {
                AtUpper | Fixed => p.row_lower[i],
                AtLower => p.row_upper[i],
                _ => 0.,
            })
            .collect();
        let mut x = vec![0.; p.num_cols];
        let subtract = |rhs: &mut [f64], j: usize, v: f64| {
            let (rows, values) = p.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(values) {
                rhs[i] = (-a).mul_add(v, rhs[i]);
            }
        };
        for (j, v) in x.iter_mut().enumerate() {
            *v = match basis.var_status[j] {
                AtLower | Fixed => p.col_lower[j],
                AtUpper => p.col_upper[j],
                _ => continue,
            };
            subtract(&mut rhs, j, *v);
        }
        for &(i, j, a) in &self.pivots {
            x[j] = rhs[i] / a;
            subtract(&mut rhs, j, x[j]);
        }

        let mut count = 0;
        let map: Vec<_> = self
            .active
            .iter()
            .map(|&active| {
                if active {
                    count += 1;
                    count - 1
                } else {
                    usize::MAX
                }
            })
            .collect();
        let mut ptr = vec![0];
        let mut idx = Vec::new();
        let mut val = Vec::new();
        for (j, &member) in self.basic.iter().enumerate() {
            if !member {
                continue;
            }
            let (rows, values) = p.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(values) {
                if self.active[i] {
                    idx.push(map[i]);
                    val.push(a);
                }
            }
            ptr.push(idx.len());
        }
        if ptr.len() != count + 1 {
            return None;
        }
        if count != 0 {
            let lu = crate::lu::markowitz::factorize(count, &ptr, &idx, &val, threshold)?;
            let b: Vec<_> = rhs
                .iter()
                .zip(&self.active)
                .filter_map(|(&v, &keep)| keep.then_some(v))
                .collect();
            let mut values = vec![0.; count];
            lu.ftran(&b, &mut values);
            let costs: Vec<_> = p
                .cost
                .iter()
                .zip(&self.basic)
                .filter_map(|(&v, &keep)| keep.then_some(v))
                .collect();
            let mut prices = vec![0.; count];
            lu.btran(&costs, &mut prices);
            for (i, &row) in map.iter().enumerate() {
                if row != usize::MAX {
                    y[i] = prices[row];
                }
            }
            let mut vals = values.into_iter();
            for (v, &member) in x.iter_mut().zip(&self.basic) {
                if member {
                    *v = vals.next()?;
                }
            }
        }
        Some(x)
    }

    // Reconstruct multipliers without rounding between pivots. Even a
    // compensated dot cannot recover low bits lost when prices above 1e30
    // were independently rounded. Expand the affected columns only.
    fn prices(&self, p: &LpProblem, y: &mut [f64], end: Option<Instant>) -> Option<Vec<f64>> {
        let mut exact = vec![None; p.num_rows];
        let residual =
            |j: usize, exact: &[Option<BigRational>], y: &[f64]| -> Option<BigRational> {
                let (rows, vals) = p.a_matrix.col_slice(j);
                let mut rc = BigRational::from_float(p.cost[j])?;
                for (&i, &a) in rows.iter().zip(vals) {
                    if let Some(v) = &exact[i] {
                        rc -= BigRational::from_float(a)? * v;
                    } else if y[i] != 0. {
                        rc -= BigRational::from_float(a)? * BigRational::from_float(y[i])?;
                    }
                }
                Some(rc)
            };
        for (k, &(i, j, a)) in self.pivots.iter().rev().enumerate() {
            if k % 128 == 0 && stopped(end) {
                return None;
            }
            y[i] = 0.;
            let v = residual(j, &exact, y)? / BigRational::from_float(a)?;
            if v.numer().bits().max(v.denom().bits()) > 4096 {
                return None;
            }
            y[i] = v.to_f64()?;
            if !y[i].is_finite() || (y[i] == 0. && !v.is_zero()) {
                return None;
            }
            exact[i] = Some(v);
        }
        let mut costs = Vec::with_capacity(p.num_cols);
        for j in 0..p.num_cols {
            if j % 256 == 0 && stopped(end) {
                return None;
            }
            let rc = if p
                .a_matrix
                .col_slice(j)
                .0
                .iter()
                .any(|&i| exact[i].is_some())
            {
                residual(j, &exact, y)?.to_f64()?
            } else {
                session::price(p, j, y)
            };
            costs.push(rc);
        }
        Some(costs)
    }
}

pub(crate) fn reduced_costs(p: &LpProblem, r: &SimplexResult) -> Option<Vec<f64>> {
    let end = None;
    let triangle = Triangle::split(p, &r.basis, end)?;
    let mut y = r.y.clone();
    let rc = triangle.prices(p, &mut y, end)?;
    (y == r.y).then_some(rc)
}

pub(crate) fn recover(
    p: &LpProblem,
    ps: &PresolveResult,
    r: &mut SimplexResult,
    lift: &super::Lift,
    cfg: &SimplexConfig,
    end: Instant,
) -> Option<()> {
    if ps.stats.forcing_rows == 0 || ps.stats.singleton_rows == 0 || stopped(end) {
        return None;
    }
    let (basis, mut y) = propose(
        p,
        ps,
        &r.y,
        lift.basis.clone(),
        &lift.x,
        &lift.activity,
        end,
    )?;
    let triangle = Triangle::split(p, &basis, Some(end))?;
    let x = triangle.vertex(p, &basis, cfg.markowitz_threshold, &mut y)?;
    if x.iter()
        .zip(&lift.x)
        .any(|(&a, &b)| !a.is_finite() || (a - b).abs() > cfg.primal_tol * (1. + b.abs()))
    {
        return None;
    }
    let activity = p.a_matrix.checked_activity(&x);
    let rc = triangle.prices(p, &mut y, Some(end))?;
    if basis.basic_vars.iter().any(|&j| {
        if j < p.num_cols {
            rc[j].abs() > cfg.dual_tol
        } else {
            y[j - p.num_cols] != 0.
        }
    }) {
        return None;
    }
    let check = session::check_prices(p, &x, &y, &activity, |j| rc[j])?;
    if !check.satisfies(cfg)
        || (check.objective - r.objective).abs() > 1e-7 * r.objective.abs().max(1.)
        || stopped(end)
    {
        return None;
    }
    r.timing.triangular_pivots = triangle.pivots.len();
    r.basis = basis;
    r.x = x;
    r.y = y;
    r.objective = check.objective;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::{CscMatrix, Integrality};

    fn chain(n: usize) -> (LpProblem, SimplexBasis) {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(1.);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                vals.push(-10.);
            }
        }
        let p = LpProblem {
            name: "triangular".into(),
            num_cols: n,
            num_rows: n,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, n, n),
            cost: vec![1.; n],
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: vec![0.; n],
            row_upper: vec![0.; n],
            integrality: vec![Integrality::Continuous; n],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let mut b = SimplexBasis::new(2 * n, n);
        b.basic_vars.extend(0..n);
        b.var_status[..n].fill(VarStatus::Basic);
        b.var_status[n..].fill(VarStatus::Fixed);
        b.rebuild_index();
        (p, b)
    }

    #[test]
    fn prices_survive_exponential_growth_and_cancellation() {
        let n = 40;
        let (p, b) = chain(n);
        let end = Instant::now() + Duration::from_secs(5);
        let tr = Triangle::split(&p, &b, Some(end)).unwrap();
        assert_eq!(tr.pivots.len(), n);
        assert_eq!(
            tr.vertex(&p, &b, 0.1, &mut vec![0.; p.num_rows]).unwrap(),
            vec![0.; n]
        );
        let mut y = vec![0.; n];
        let rc = tr.prices(&p, &mut y, Some(end)).unwrap();
        assert!(y[0] > 1e38);
        assert!(session::price(&p, 0, &y).abs() > 1e-7);
        assert_eq!(rc, vec![0.; n]);
        assert!(Triangle::split(&p, &b, Some(Instant::now())).is_none());
    }

    #[test]
    fn triangular_replay_rejects_a_singular_core() {
        let (mut p, b) = chain(3);
        p.a_matrix = CscMatrix::from_coo(
            &[0, 1, 1, 2, 2],
            &[0, 1, 2, 1, 2],
            &[1., 2., 4., 3., 6.],
            3,
            3,
        );
        let tr = Triangle::split(&p, &b, Some(Instant::now() + Duration::from_secs(5))).unwrap();
        assert_eq!(tr.pivots.len(), 1);
        assert!(tr.vertex(&p, &b, 0.1, &mut vec![0.; p.num_rows]).is_none());
    }
}
