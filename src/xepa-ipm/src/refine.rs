//! Safeguarded stationary refinement for symmetric direct solvers.

/// Keep the best point in `out`. In particular, measure the *last*
/// correction too. A nearly singular factor can give an accurate initial
/// point and a wildly inaccurate correction.
pub(crate) fn refine(
    rhs: &[f64],
    out: &mut [f64],
    residual: &mut [f64],
    trial: &mut [f64],
    tol: f64,
    mut multiply: impl FnMut(&[f64], &mut [f64]),
    mut solve: impl FnMut(&[f64], &mut [f64]),
) {
    let mut best = f64::INFINITY;
    for pass in 0..=2 {
        let x: &[f64] = if pass == 0 { out } else { trial };
        if x.iter().any(|v| !v.is_finite()) {
            return;
        }
        multiply(x, residual);
        let mut error = 0_f64;
        for (r, &v) in residual.iter_mut().zip(rhs) {
            *r = v - *r;
            if !r.is_finite() {
                return;
            }
            error = error.max(r.abs() / (1. + v.abs()));
        }
        if error >= best {
            return;
        }
        if pass > 0 {
            out.copy_from_slice(trial);
        }
        if error <= tol || pass == 2 || error >= 0.9 * best {
            return;
        }
        best = error;
        solve(residual, trial);
        for (v, &base) in trial.iter_mut().zip(out.iter()) {
            *v += base;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_growth_and_nonfinite_corrections_including_final_pass() {
        for fail in [0, 1] {
            for bad in [f64::NAN, f64::INFINITY, 3., -1.] {
                let mut pass = 0;
                let mut out = [0.];
                refine(
                    &[1.],
                    &mut out,
                    &mut [0.],
                    &mut [0.],
                    1e-11,
                    |x, r| r.copy_from_slice(x),
                    |r, dx| {
                        dx[0] = r[0] * if pass == fail { bad } else { 0.5 };
                        pass += 1;
                    },
                );
                assert_eq!(out, [0.5 * fail as f64]);
            }
        }
    }
}
