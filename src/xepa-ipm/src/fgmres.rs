//! One cycle of right-preconditioned flexible GMRES on the original LP
//! Newton system. The preconditioner may change between solves. Keep each
//! preconditioned vector and never apply the inverse to their combination.
use super::{CscMatrix, IPMSettings, IPMStatus, KktSolver, dot};

const DEPTH: usize = 8;

#[derive(Default)]
pub(super) struct Workspace {
    basis: Vec<f64>,
    directions: Vec<f64>,
    trial: Vec<f64>,
    residual: Vec<f64>,
}

fn norm(v: &[f64]) -> f64 {
    let sum = dot(v, v);
    if sum.is_normal() {
        sum.sqrt()
    } else {
        v.iter().fold(0., |s, &x| s.hypot(x))
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter()
        .try_fold(0_f64, |s, &x| x.is_finite().then(|| s.max(x.abs())))
        .unwrap_or(f64::INFINITY)
}

impl Workspace {
    pub(super) fn for_lp(settings: &IPMSettings, n: usize, m: usize) -> Option<Self> {
        // Reserve at most one eighth of the factor budget. Storage is
        // allocated lazily, after the first failed residual check.
        // Enabled by default unless explicitly disabled via XEPA_IPM_FGMRES=0.
        let bytes = (n as u128 + m as u128) * (2 * DEPTH + 4) as u128 * 8;
        (bytes <= settings.memory_limit_bytes as u128 / 8
            && std::env::var("XEPA_IPM_FGMRES").as_deref() != Ok("0"))
        .then(Self::default)
    }

    /// The block signs match [-D A'; A 0]. Use the unshifted D here,
    /// including true zero entries for free columns. The regularized
    /// factors and any eliminated slacks stay private to KktSolver.
    pub(super) fn correct(
        &mut self,
        a: &CscMatrix,
        diagonal: &[f64],
        solver: &mut KktSolver<'_>,
        rhs: (&[f64], &[f64]),
        direction: (&mut [f64], &mut [f64]),
        tolerance: f64,
        interrupted: impl Fn() -> Option<IPMStatus>,
    ) -> Result<(), IPMStatus> {
        let n = a.num_cols;
        self.cycle(
            rhs,
            direction,
            tolerance,
            |x, y, ax| {
                let (u, v) = ax.split_at_mut(n);
                a.mul_transpose_vec(y, u);
                a.mul_vec(x, v);
                for ((r, &d), &x) in u.iter_mut().zip(diagonal).zip(x) {
                    *r = (-d).mul_add(x, *r);
                }
            },
            |r, z| {
                let (x, y) = z.split_at_mut(n);
                solver.solve(a, &r[..n], &r[n..], x, y)
            },
            interrupted,
        )
    }

    fn cycle(
        &mut self,
        (b, c): (&[f64], &[f64]),
        (x, y): (&mut [f64], &mut [f64]),
        tol: f64,
        mut multiply: impl FnMut(&[f64], &[f64], &mut [f64]),
        mut inverse: impl FnMut(&[f64], &mut [f64]) -> Result<(), IPMStatus>,
        interrupted: impl Fn() -> Option<IPMStatus>,
    ) -> Result<(), IPMStatus> {
        let d = b.len() + c.len();
        if let Some(reason) = interrupted() {
            return Err(reason);
        }
        self.residual.resize(d, 0.);
        let r = &mut self.residual;
        multiply(x, y, r);
        for (v, &rhs) in r.iter_mut().zip(b.iter().chain(c)) {
            *v = rhs - *v;
        }
        let initial = max_abs(r);
        if !initial.is_finite() || initial <= tol {
            return Ok(());
        }
        let beta = norm(r);
        if !beta.is_finite() || beta == 0. {
            return Ok(());
        }
        self.basis.resize((DEPTH + 1) * d, 0.);
        self.directions.resize(DEPTH * d, 0.);
        self.trial.resize(d, 0.);
        for (v, &ri) in self.basis.iter_mut().zip(r.iter()) {
            *v = ri / beta;
        }
        let mut h = [[0.; DEPTH + 1]; DEPTH];
        let mut rotations = [(0., 0.); DEPTH];
        let mut g = [0.; DEPTH + 1];
        g[0] = beta;
        for k in 0..DEPTH.min(d) {
            if let Some(reason) = interrupted() {
                return Err(reason);
            }
            let (basis, rest) = self.basis.split_at_mut((k + 1) * d);
            let w = &mut rest[..d];
            let z = &mut self.directions[k * d..(k + 1) * d];
            inverse(&basis[k * d..], z)?;
            if !max_abs(z).is_finite() {
                return Ok(());
            }
            multiply(&z[..b.len()], &z[b.len()..], w);
            let original = norm(w);
            if original == 0. || !original.is_finite() {
                return Ok(());
            }
            // Modified Gram-Schmidt with a second pass after substantial
            // cancellation, common with accurate direct preconditioners.
            let col = &mut h[k];
            let mut length = original;
            for _ in 0..2 {
                for (i, q) in basis.chunks_exact(d).enumerate() {
                    let a = dot(q, w);
                    col[i] += a;
                    for (v, &qi) in w.iter_mut().zip(q) {
                        *v -= a * qi;
                    }
                }
                length = norm(w);
                if length > 0.7 * original {
                    break;
                }
            }
            col[k + 1] = length;
            for (i, &(cs, sn)) in rotations[..k].iter().enumerate() {
                (col[i], col[i + 1]) =
                    (cs * col[i] + sn * col[i + 1], cs * col[i + 1] - sn * col[i]);
            }
            let pivot = col[k].hypot(length);
            if !pivot.is_finite() || pivot == 0. {
                return Ok(());
            }
            let (cs, sn) = (col[k] / pivot, length / pivot);
            rotations[k] = (cs, sn);
            col[k] = pivot;
            (g[k], g[k + 1]) = (cs * g[k], -sn * g[k]);
            let done = length <= f64::EPSILON * original || k + 1 == DEPTH.min(d);
            if done || g[k + 1].abs() <= tol {
                let mut alpha = g;
                for i in (0..=k).rev() {
                    alpha[i] /= h[i][i];
                    for j in 0..i {
                        alpha[j] -= alpha[i] * h[i][j];
                    }
                }
                let trial = &mut self.trial;
                trial[..b.len()].copy_from_slice(x);
                trial[b.len()..].copy_from_slice(y);
                for (z, &a) in self.directions.chunks_exact(d).zip(&alpha[..=k]) {
                    for (v, &zi) in trial.iter_mut().zip(z) {
                        *v += a * zi;
                    }
                }
                if !max_abs(trial).is_finite() {
                    return Ok(());
                }
                let (tx, ty) = trial.split_at(b.len());
                multiply(tx, ty, r);
                for (v, &rhs) in r.iter_mut().zip(b.iter().chain(c)) {
                    *v = rhs - *v;
                }
                // A small projected residual can hide cancellation in
                // the recovered primal direction. Check every original row.
                let error = max_abs(r);
                if error < initial && (done || error <= tol) {
                    x.copy_from_slice(tx);
                    y.copy_from_slice(ty);
                    return Ok(());
                }
                if done {
                    return Ok(());
                }
            }
            for v in w {
                *v /= length;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::KktMode;
    use super::*;

    #[test]
    fn unregularized_saddle_point_including_free_column() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 0],
            values: vec![1., 2.],
        };
        let mut kkt = KktSolver::new(&a, 2, &[None], KktMode::Augmented, 0.1).unwrap();
        kkt.factorize(&a, &[0.25, 3.25]).unwrap();
        let mut work = Workspace::default();
        for scale in [1., 1e5, 1e-4] {
            let b = [4. * scale, 2. * scale];
            let c = [5. * scale];
            let mut x = [0.; 2];
            let mut y = [0.];
            kkt.solve(&a, &b, &c, &mut x, &mut y).unwrap();
            assert!((y[0] - 4. * scale).abs() > 1e-6 * scale);
            work.correct(
                &a,
                &[0., 3.],
                &mut kkt,
                (&b, &c),
                (&mut x, &mut y),
                1e-12 * scale,
                || None,
            )
            .unwrap();
            for (v, t) in [x[0], x[1], y[0]].into_iter().zip([1., 2., 4.]) {
                assert!((v - t * scale).abs() < 1e-10 * scale);
            }
        }
    }

    #[test]
    fn flexible_inverse_uses_each_direction_once() {
        let mut w = Workspace::default();
        let mut calls = 0;
        let mut x = [0., 0.];
        w.cycle(
            (&[1., 2.], &[]),
            (&mut x, &mut []),
            1e-12,
            |x, _, out| out.copy_from_slice(x),
            |r, z| {
                calls += 1;
                z[0] = r[0] * calls as f64;
                z[1] = r[1] * 3.;
                Ok(())
            },
            || None,
        )
        .unwrap();
        assert_eq!(calls, 2);
        assert!((x[0] - 1.).abs().max((x[1] - 2.).abs()) < 1e-12);
    }

    #[test]
    fn interrupted_or_bad_preconditioner_cannot_replace_the_input() {
        let mut w = Workspace::default();
        for bad in [0., f64::INFINITY, f64::NAN] {
            let mut x = [2.];
            w.cycle(
                (&[1.], &[]),
                (&mut x, &mut []),
                1e-9,
                |u, _, v| v.copy_from_slice(u),
                |_, z| {
                    z[0] = bad;
                    Ok(())
                },
                || None,
            )
            .unwrap();
            assert_eq!(x, [2.]);
        }
        let mut x = [3.];
        let result = w.cycle(
            (&[1.], &[]),
            (&mut x, &mut []),
            1e-9,
            |u, _, v| v.copy_from_slice(u),
            |_, _| Err(IPMStatus::Cancelled),
            || None,
        );
        assert_eq!(result, Err(IPMStatus::Cancelled));
        assert_eq!(x, [3.]);
    }
}
