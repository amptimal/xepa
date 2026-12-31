//! Simplex-specific equilibration scaling.
//!
//! Applies row and column scaling to bring matrix coefficients close to 1.0,
//! plus cost scaling (nearest power of 2) to keep dual values well-conditioned.
//! This is lighter than Ruiz iteration and more suitable for simplex.

use crate::data::SimplexData;

/// Scaling factors computed for a SimplexData instance.
pub struct SimplexScaling {
    /// Row scaling factors (length num_rows). row[i] scales row i.
    pub row: Vec<f64>,
    /// Column scaling factors (length num_cols). col[j] scales structural column j.
    pub col: Vec<f64>,
    /// Cost scaling factor (power of 2). All costs divided by this.
    pub cost_scale: f64,
}

impl SimplexScaling {
    /// A change of units across either axis can amplify a unit roundoff
    /// past the accuracy required for prices on open bounds. In that
    /// regime prefer stronger pivoting and log least squares.
    pub(crate) fn sensitive_prices(&self) -> bool {
        [&self.col, &self.row].into_iter().any(|axis| {
            let (mut lo, mut hi) = (1_f64, 1_f64);
            for &factor in axis {
                lo = lo.min(factor);
                hi = hi.max(factor);
            }
            hi * f64::EPSILON > lo * 1e-9
        })
    }
}

/// Compute equilibration scaling factors using geometric-mean iteration.
///
/// For each row/column, compute sqrt(max_abs * min_abs_nonzero) as the scaling
/// target, then set scale = 1/target. Iterate a few times to converge.
/// Also computes cost_scale as nearest power of 2 to max nonzero cost.
pub fn compute_scaling(data: &SimplexData) -> SimplexScaling {
    let m = data.num_rows;
    let n = data.num_cols;

    let mut row_scale = vec![1.0; m];
    let mut col_scale = vec![1.0; n];

    // Check if costs should be included in equilibration (when costs are non-uniform)
    let min_nonzero_cost = data.cost[..n]
        .iter()
        .map(|&c| c.abs())
        .filter(|&c| c > 0.0)
        .fold(f64::INFINITY, f64::min);
    let include_costs = min_nonzero_cost < 0.1;

    // Alternate geometric means of the two extremes on each axis.
    for _round in 0..6 {
        // Row scaling: for each row, compute geometric mean of |a_ij * col_j|
        for i in 0..m {
            if data.row(i).len() == 0 {
                continue;
            }
            let mut max_abs = 0.0_f64;
            let mut min_abs = f64::INFINITY;
            for (coordinate, coefficient) in data.row(i) {
                let j = coordinate;
                let v = (coefficient * col_scale[j]).abs();
                if v > 0.0 {
                    max_abs = max_abs.max(v);
                    min_abs = min_abs.min(v);
                }
            }
            // Logical columns are rescaled implicitly with their rows.
            if max_abs > 0.0 && min_abs > 0.0 && min_abs < f64::INFINITY {
                let geomean = geometric_mean(min_abs, max_abs);
                row_scale[i] = nearest_power_of_2(1.0 / geomean);
            }
        }

        // Column scaling: for each col, compute geometric mean of |a_ij * row_i|
        for j in 0..n {
            if data.column(j).len() == 0 && !include_costs {
                continue;
            }
            let mut max_abs = 0.0_f64;
            let mut min_abs = f64::INFINITY;
            for (coordinate, coefficient) in data.column(j) {
                let i = coordinate;
                let v = (coefficient * row_scale[i]).abs();
                if v > 0.0 {
                    max_abs = max_abs.max(v);
                    min_abs = min_abs.min(v);
                }
            }
            // Include cost coefficient in equilibration when costs are non-uniform
            if include_costs {
                let cost_abs = data.cost[j].abs();
                if cost_abs > 0.0 {
                    max_abs = max_abs.max(cost_abs);
                    min_abs = min_abs.min(cost_abs);
                }
            }
            if max_abs > 0.0 && min_abs > 0.0 && min_abs < f64::INFINITY {
                let geomean = geometric_mean(min_abs, max_abs);
                col_scale[j] = nearest_power_of_2(1.0 / geomean);
            }
        }
    }

    finish(data, row_scale, col_scale)
}

pub(crate) fn scaling_for_model(
    data: &SimplexData,
    domain: &[xepa_core::Integrality],
) -> SimplexScaling {
    let policy = std::env::var("XEPA_SIMPLEX_SCALING");
    let logarithmic = || {
        xepa_core::equilibration::curtis_reid(
            data.matrix.as_ref(),
            domain,
            32,
            xepa_core::execution::cancelled,
        )
        .map(|f| finish(data, f.rows, f.cols))
    };
    if policy.as_deref() == Ok("curtis-reid")
        && let Some(factors) = logarithmic()
    {
        return factors;
    }
    let mut factors = compute_scaling(data);
    if policy.is_err()
        && factors.sensitive_prices()
        && let Some(factors) = logarithmic()
    {
        return factors;
    }
    if domain
        .iter()
        .any(|&v| v != xepa_core::Integrality::Continuous)
    {
        for (s, &kind) in factors.col.iter_mut().zip(domain) {
            if kind != xepa_core::Integrality::Continuous {
                *s = 1.;
            }
        }
        return finish(data, factors.row, factors.col);
    }
    factors
}

fn finish(data: &SimplexData, row_scale: Vec<f64>, col_scale: Vec<f64>) -> SimplexScaling {
    let n = data.num_cols;
    let max_cost = (0..n)
        .map(|j| data.cost[j].abs() * col_scale[j])
        .filter(|&c| c > 0.0)
        .fold(0.0_f64, f64::max);
    // Keep small prices visible after column equilibration. A large penalty
    // cost must not scale ordinary dispatch prices below the dual tolerance.
    let min_cost = (0..n)
        .map(|j| data.cost[j].abs() * col_scale[j])
        .filter(|&c| c > 0.)
        .fold(f64::INFINITY, f64::min);
    let cost_scale = if max_cost > 0.0 {
        nearest_power_of_2(max_cost.min(min_cost * 1e3))
    } else {
        1.0
    };

    SimplexScaling {
        row: row_scale,
        col: col_scale,
        cost_scale,
    }
}

/// Apply scaling to SimplexData in-place.
///
/// Scaled system: R * A * C, where R = diag(row), C = diag(col).
/// - a_ij' = row[i] * a_ij * col[j]
/// - cost[j]' = cost[j] * col[j] / cost_scale
/// - col_lower[j]' = col_lower[j] / col[j]
/// - col_upper[j]' = col_upper[j] / col[j]
/// - Slack bounds: row_lower'[i] = row_lower[i] * row[i], etc.
///   (slacks s = Ax - rhs, so slack bounds scale by row[i])
pub fn apply_scaling(data: &mut SimplexData, scaling: &SimplexScaling) {
    let m = data.num_rows;
    let n = data.num_cols;

    let matrix = std::sync::Arc::make_mut(&mut data.matrix);
    matrix.scale(&scaling.row, &scaling.col);
    // Scale costs: c[j]' = c[j] * col[j] / cost_scale
    for j in 0..n {
        data.cost[j] *= scaling.col[j] / scaling.cost_scale;
    }
    // Slack costs are zero, so no change needed for j >= n

    // Scale structural variable bounds: lb/ub divided by col scale
    for j in 0..n {
        if data.lower[j].is_finite() {
            data.lower[j] /= scaling.col[j];
        }
        if data.upper[j].is_finite() {
            data.upper[j] /= scaling.col[j];
        }
    }

    // Scale slack bounds: slack = row[i] * (original slack)
    // slack bounds [lo, hi] become [lo * row[i], hi * row[i]]
    // BUT: need to handle sign carefully since row scaling is always positive
    for i in 0..m {
        let r = scaling.row[i];
        data.lower[n + i] *= r;
        data.upper[n + i] *= r;
    }
}

/// Unscale the solution after solving the scaled problem.
///
/// x_orig[j] = x_scaled[j] * col[j]  (structural vars)
/// y_orig[i] = y_scaled[i] * row[i] * cost_scale  (duals)
/// obj_orig = obj_scaled * cost_scale
pub fn unscale_solution(
    x: &mut [f64],
    y: &mut [f64],
    objective: &mut f64,
    scaling: &SimplexScaling,
) {
    let n = scaling.col.len();
    // Unscale primal: x[j] = x_scaled[j] * col[j] (only structural vars in x)
    for j in 0..n.min(x.len()) {
        x[j] *= scaling.col[j];
    }

    // Unscale dual: y[i] = y_scaled[i] * row[i] * cost_scale
    for (i, yi) in y.iter_mut().enumerate() {
        *yi *= scaling.row[i] * scaling.cost_scale;
    }

    // Unscale objective
    *objective *= scaling.cost_scale;
}

/// A pair of finite coefficients may have an infinite or subnormal
/// product. Splitting the square root keeps those rows in equilibration.
#[inline]
fn geometric_mean(lo: f64, hi: f64) -> f64 {
    let product = lo * hi;
    if product.is_normal() {
        product.sqrt()
    } else {
        lo.sqrt() * hi.sqrt()
    }
}

use xepa_core::equilibration::power_of_two as nearest_power_of_2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nearest_power_of_2() {
        assert_eq!(nearest_power_of_2(1.0), 1.0);
        assert_eq!(nearest_power_of_2(3.0), 4.0);
        assert_eq!(nearest_power_of_2(0.3), 0.25);
        assert_eq!(nearest_power_of_2(1000.0), 1024.0);
        assert_eq!(nearest_power_of_2(0.001), (2.0_f64).powi(-10));
    }

    #[test]
    fn structural_extremes_are_not_diluted_by_implicit_unit_slacks() {
        let data = SimplexData::from_raw(
            4,
            4,
            &[0, 1, 2, 3, 4],
            &[0, 1, 2, 3],
            &[256., 1. / 256., 1e200, 1e-200],
            &[1.; 4],
            &[0.; 4],
            &[1.; 4],
            &[0.; 4],
            &[1.; 4],
        );
        let scaling = compute_scaling(&data);
        assert_eq!(
            scaling.row,
            [1. / 256., 256., 2f64.powi(-20), 2f64.powi(20)]
        );
        assert_eq!(scaling.col, [1., 1., 2f64.powi(-20), 2f64.powi(20)]);
    }

    #[test]
    fn test_scaling_identity_like() {
        // A matrix with entries near 1.0 should get scales near 1.0
        let data = SimplexData::from_raw(
            2,
            2,
            &[0, 1, 2],
            &[0, 1],
            &[1.0, 1.0],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            &[f64::NEG_INFINITY, f64::NEG_INFINITY],
            &[1.0, 1.0],
        );
        let scaling = compute_scaling(&data);
        // All scales should be 1.0 for a well-scaled problem
        for &r in &scaling.row {
            assert!((r - 1.0).abs() < 1e-10);
        }
        for &c in &scaling.col {
            assert!((c - 1.0).abs() < 1e-10);
        }
    }
}
