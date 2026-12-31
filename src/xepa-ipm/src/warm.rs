//! Convert an advisory original-space iterate into an interior boxed start.
//! No status or bound from the provider survives this transformation.
use super::*;
type Start = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

pub(super) fn interior(
    form: &BoxedForm,
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    kinds: &[VarKind],
    rs: &[f64],
    cs: &[f64],
    point: (&[f64], &[f64]),
) -> Option<Start> {
    let (xp, yp) = point;
    if xp.len() != form.col_map.len()
        || yp.len() != form.row_map.len()
        || xp.iter().chain(yp).any(|v| !v.is_finite())
    {
        return None;
    }
    let mut x = vec![0.; a.num_cols];
    let mut y = vec![0.; a.num_rows];
    for (map, &v) in form.col_map.iter().zip(xp) {
        match *map {
            ColMap::Fixed(_) => (),
            ColMap::Shifted { idx, shift } => x[idx] = (v - shift) / cs[idx],
            ColMap::Flipped { idx, upper } => x[idx] = (upper - v) / cs[idx],
            ColMap::Free { idx } => x[idx] = v / cs[idx],
        }
    }
    for (i, &v) in form.mapped_rows().zip(yp) {
        if let Some(i) = i {
            y[i] = form.sign * v / rs[i]
        }
    }
    let mut ax = vec![0.; b.len()];
    a.mul_vec(&x, &mut ax);
    for (i, &j) in form.row_slack_col.iter().enumerate() {
        if let Some(j) = j {
            x[j] = (b[i] - ax[i]) / a.values[a.col_ptrs[j]];
        }
    }
    let mut w = vec![0.; x.len()];
    let mut z = vec![0.; x.len()];
    let mut t = vec![0.; x.len()];
    let mut prices = vec![0.; x.len()];
    a.mul_transpose_vec(&y, &mut prices);
    let mut err = 0f64;
    for j in 0..x.len() {
        let rc = c[j] - prices[j];
        let floor = 1e-4 / (1. + rc.abs());
        let orig = x[j];
        match kinds[j] {
            VarKind::Free => err = err.max(rc.abs() / (1. + c[j].abs())),
            VarKind::NonNeg => {
                x[j] = orig.max(floor);
                z[j] = rc.max(1e-4 / (1. + x[j]));
                err = err.max((-rc) / (1. + c[j].abs()));
            }
            VarKind::Boxed(u) => {
                if !u.is_finite() || u <= 0. {
                    return None;
                }
                let margin = floor.min(0.25 * u);
                x[j] = orig.clamp(margin, u - margin);
                w[j] = u - x[j];
                if w[j] <= 0. || x[j] <= 0. {
                    return None;
                }
                let center = 1e-4 / (1. + u);
                z[j] = rc.max(0.) + center;
                t[j] = (-rc).max(0.) + center;
            }
        }
        err = err.max((orig - x[j]).abs() / (1. + x[j].abs()));
    }
    a.mul_vec(&x, &mut ax);
    for (&v, &rhs) in ax.iter().zip(b) {
        err = err.max((v - rhs).abs() / (1. + rhs.abs()))
    }
    if err > 0.25
        || x.iter()
            .chain(&w)
            .chain(&y)
            .chain(&z)
            .chain(&t)
            .chain(&ax)
            .chain(&prices)
            .any(|v| !v.is_finite() || v.abs() > 1e30)
    {
        return None;
    }
    Some((x, w, y, z, t))
}
/// Start a wide positive-cost LP close to the central path without
/// factoring a unit-weight Gram matrix. Allocate a fraction of each
/// column's cost among the incident rows, producing strictly positive
/// reduced costs for the structural and logical columns alike.
pub(super) fn central(
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    kinds: &[VarKind],
    n: usize,
) -> Option<Start> {
    let m = a.num_rows;
    if m == 0 || n == 0 || !c[..n].iter().all(|&v| v > 0. && v.is_finite()) {
        return None;
    }
    let mut y = vec![f64::INFINITY; m];
    let mut totals = vec![0.; n];
    for j in 0..n {
        let range = a.col_ptrs[j]..a.col_ptrs[j + 1];
        let norm: f64 = a.values[range.clone()].iter().map(|v| v.abs()).sum();
        if norm == 0. {
            continue;
        }
        totals[j] = norm;
        let share = 0.75 * c[j] / norm;
        for &i in &a.row_indices[range] {
            y[i] = y[i].min(share);
        }
    }
    for (v, &rhs) in y.iter_mut().zip(b) {
        *v = v.copysign(rhs);
    }
    for j in n..a.num_cols {
        let k = a.col_ptrs[j];
        let i = a.row_indices[k];
        y[i] = -y[i].copysign(a.values[k]);
    }
    if !y.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut z = vec![0.; a.num_cols];
    a.mul_transpose_vec(&y, &mut z);
    for (v, &cost) in z.iter_mut().zip(c) {
        *v = cost - *v;
        if !v.is_finite() || *v <= 0. {
            return None;
        }
    }
    // Match the aggregate absolute structural activity to the RHS.
    // For an open upper bound x = mu / d. For a box, use the smaller
    // root of d = mu/x - mu/(u-x), rationalized to avoid cancellation.
    let demand: f64 = b.iter().map(|v| v.abs()).sum();
    let activity: f64 = totals.iter().zip(&z).map(|(s, d)| s / d).sum();
    let mu = demand / activity;
    if !mu.is_finite() || mu <= 0. {
        return None;
    }
    let mut x = vec![0.; a.num_cols];
    let mut w = vec![0.; a.num_cols];
    let mut t = vec![0.; a.num_cols];
    for j in 0..a.num_cols {
        match kinds[j] {
            VarKind::Free => return None,
            VarKind::NonNeg => x[j] = mu / z[j],
            VarKind::Boxed(u) => {
                let h = 2. * mu / u;
                x[j] = 2. * mu / (z[j] + h + z[j].hypot(h));
                w[j] = u - x[j];
                t[j] = mu / w[j];
                z[j] += t[j];
                if !w[j].is_finite() || w[j] <= 0. || !t[j].is_finite() || t[j] <= 0. {
                    return None;
                }
            }
        }
        if !x[j].is_finite() || x[j] <= 0. || !z[j].is_finite() {
            return None;
        }
    }
    Some((x, w, y, z, t))
}

#[test]
fn central_start_preserves_box_and_dual_equations() {
    let a = CscMatrix {
        num_rows: 2,
        num_cols: 4,
        col_ptrs: vec![0, 2, 3, 4, 5],
        row_indices: vec![0, 1, 1, 0, 1],
        values: vec![3., 2., -0.5, -1., 1.],
    };
    let c = [1e7, 40., 0., 0.];
    let kinds = [
        VarKind::Boxed(1.),
        VarKind::Boxed(2.),
        VarKind::NonNeg,
        VarKind::NonNeg,
    ];
    let (x, w, y, z, t) = central(&a, &[1., 2.], &c, &kinds, 2).unwrap();
    let mut aty = [0.; 4];
    a.mul_transpose_vec(&y, &mut aty);
    let mu = x[0] * z[0];
    for j in 0..4 {
        assert!((aty[j] + z[j] - t[j] - c[j]).abs() < 1e-8);
        assert!((x[j] * z[j] - mu).abs() < 1e-9);
        if let VarKind::Boxed(u) = kinds[j] {
            assert!((x[j] + w[j] - u).abs() < 1e-12);
            assert!((w[j] * t[j] - mu).abs() < 1e-9);
        }
    }
    assert!(central(&a, &[1., 2.], &[-1., 40., 0., 0.], &kinds, 2).is_none());
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prices_and_both_sides_round_trip() {
        // max x + y. x is shifted, y is upper-only and z is free.
        let a = CscMatrix {
            num_cols: 4,
            num_rows: 3,
            col_ptrs: vec![0, 1, 2, 3, 4],
            row_indices: vec![0, 0, 1, 0],
            values: vec![1., 1., 1., 1.],
        };
        let p = BoxedLpInput {
            a: &a,
            row_lower: &[2., -3., f64::NEG_INFINITY],
            row_upper: &[6., -3., f64::INFINITY],
            col_lower: &[1., f64::NEG_INFINITY, f64::NEG_INFINITY, 1.],
            col_upper: &[4., 5., f64::INFINITY, 1.],
            cost: &[1., 1., 0., 0.],
            offset: 0.,
            minimize: false,
        };
        let solver = BoxedIpmSolver::with_defaults();
        for point in [
            &[2., 3., -3., 1.][..],
            &[f64::NAN][..],
            &[1e20, 1., 0., 1.][..],
        ] {
            let r = solver.solve_warm(&p, point, &[1., 0., 0.], None);
            assert_eq!(r.status, IPMStatus::Optimal);
            assert!((r.primal_objective - 5.).abs() < 1e-5);
        }
    }
}
