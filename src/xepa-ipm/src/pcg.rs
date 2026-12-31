//! Matrix-free normal equations for factor-limited boxed LPs.
//!
//! Eliminate dx to obtain (A Θ A' + δ I) dy = ry + A Θ rx.
//! The iteration requires only two matrix products and vectors. Jacobi
//! scaling is rebuilt for each barrier diagonal. A recursively small
//! residual is never enough: check the residual of the actual operator
//! before returning a direction to the predictor or corrector.

use super::{CscMatrix, IPMStatus, dot, norm_inf};

/// Never route an explicit direct request, a numerical error or an
/// interrupted analysis through a second solver. Keep both allocations lazy.
pub(super) fn select<T>(
    auto: bool,
    policy: &str,
    prefer_iterative: bool,
    direct: impl FnOnce() -> Result<T, IPMStatus>,
    iterative: impl FnOnce() -> Result<T, IPMStatus>,
) -> Result<T, IPMStatus> {
    if auto && (policy == "1" || (policy.is_empty() && prefer_iterative)) {
        return iterative();
    }
    match direct() {
        Err(IPMStatus::MemoryLimit) if auto && policy != "0" => iterative(),
        other => other,
    }
}

/// Wide matrices with many long columns can exhaust the factor budget
/// during analysis alone. Require a large average degree as well as a
/// projected dense row clique. One dense column in a network is not
/// evidence of a dense factor.
pub(super) fn prefer_matrix_free(a: &CscMatrix, budget: usize) -> bool {
    let (m, n) = (a.num_rows, a.num_cols);
    if m == 0 || n < m.saturating_mul(4) || a.nnz() / n < 64 {
        return false;
    }
    let (pairs, bytes) = crate::barrier::estimate_aat_memory(a);
    bytes > budget && pairs >= m.saturating_mul(m.saturating_add(1)) / 2
}

/// Compute A Θ A' x in column order without two full memory passes.
/// The inner product and scatter for each column share the same cache
/// lines. Preserve the summation order of both reference products.
fn normal_product(
    a: &CscMatrix,
    theta: &[f64],
    x: &[f64],
    out: &mut [f64],
    stop: &dyn Fn() -> Option<IPMStatus>,
) -> Result<(), IPMStatus> {
    out.fill(0.);
    let mut next_poll = 0;
    for (j, &weight) in theta.iter().enumerate() {
        let start = a.col_ptrs[j];
        if start >= next_poll {
            if let Some(status) = stop() {
                return Err(status);
            }
            next_poll = start.saturating_add(1 << 18);
        }
        let end = a.col_ptrs[j + 1];
        let rows = &a.row_indices[start..end];
        let values = &a.values[start..end];
        let mut sum = 0.;
        for (&row, &v) in rows.iter().zip(values) {
            sum += v * x[row];
        }
        let scaled = sum * weight;
        if scaled != 0. {
            for (&row, &v) in rows.iter().zip(values) {
                out[row] += v * scaled;
            }
        }
    }
    Ok(())
}

pub(super) struct Pcg<'a> {
    theta: Vec<f64>,
    diagonal: Vec<f64>,
    rhs: Vec<f64>,
    residual: Vec<f64>,
    search: Vec<f64>,
    product: Vec<f64>,
    pub reg: f64,
    stop: &'a dyn Fn() -> Option<IPMStatus>,
}

impl<'a> Pcg<'a> {
    pub fn new(
        a: &CscMatrix,
        budget: usize,
        reg: f64,
        stop: &'a dyn Fn() -> Option<IPMStatus>,
    ) -> Result<Self, IPMStatus> {
        let (m, n) = (a.num_rows, a.num_cols);
        let bytes = m
            .checked_mul(5)
            .and_then(|v| v.checked_add(n))
            .and_then(|v| v.checked_mul(size_of::<f64>()));
        if bytes.is_none_or(|v| v > budget) {
            return Err(IPMStatus::MemoryLimit);
        }
        if let Some(reason) = stop() {
            return Err(reason);
        }
        Ok(Self {
            theta: vec![0.; n],
            diagonal: vec![0.; m],
            rhs: vec![0.; m],
            residual: vec![0.; m],
            search: vec![0.; m],
            product: vec![0.; m],
            reg: reg.clamp(1e-12, 1e-4),
            stop,
        })
    }

    pub fn prepare(&mut self, a: &CscMatrix, inv: &[f64]) -> Result<(), String> {
        self.diagonal.fill(self.reg);
        for (j, &d) in inv.iter().enumerate() {
            let t = d.recip();
            if !(t.is_finite() && t > 0.) {
                return Err("invalid barrier weight".into());
            }
            self.theta[j] = t;
            for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let v = a.values[k];
                self.diagonal[a.row_indices[k]] += v * t * v;
            }
        }
        for d in &mut self.diagonal {
            if !d.is_finite() || *d <= 0. {
                return Err("invalid normal diagonal".into());
            }
            *d = d.recip();
        }
        Ok(())
    }

    fn apply(
        &mut self,
        a: &CscMatrix,
        dx: &mut [f64],
        point: Option<&[f64]>,
    ) -> Result<(), IPMStatus> {
        let x = point.unwrap_or(&self.search);
        if let Some(reason) = (self.stop)() {
            return Err(reason);
        }
        if rayon::current_num_threads() == 1 || a.nnz() < 150_000 {
            normal_product(a, &self.theta, x, &mut self.product, self.stop)?;
        } else {
            a.mul_transpose_vec(x, dx);
            for (v, t) in dx.iter_mut().zip(&self.theta) {
                *v *= t;
            }
            if let Some(reason) = (self.stop)() {
                return Err(reason);
            }
            a.mul_vec(dx, &mut self.product);
        }
        for (v, z) in self.product.iter_mut().zip(x) {
            *v += self.reg * z;
        }
        Ok(())
    }

    pub fn solve(
        &mut self,
        a: &CscMatrix,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
    ) -> Result<(), IPMStatus> {
        if let Some(reason) = (self.stop)() {
            return Err(reason);
        }
        for j in 0..dx.len() {
            dx[j] = rx[j] * self.theta[j];
        }
        a.mul_vec(dx, &mut self.rhs);
        for (b, r) in self.rhs.iter_mut().zip(ry) {
            *b += r;
        }
        if self.rhs.iter().any(|v| !v.is_finite()) {
            return Err(IPMStatus::NumericalError);
        }
        dy.fill(0.);
        self.residual.copy_from_slice(&self.rhs);
        // Late refinement right hand sides can be many orders of
        // magnitude smaller than the original right hand side.
        let scale = norm_inf(&self.rhs).max(1e-10);
        let target = 1e-12 * scale;
        let mut previous = 0.;
        let mut converged = norm_inf(&self.residual) <= target;
        let budget = dy.len().saturating_mul(2).saturating_add(16).min(512);
        for iteration in 0..budget {
            if converged {
                break;
            }
            let mut rho = 0.;
            for (i, &r) in self.residual.iter().enumerate() {
                rho += r * r * self.diagonal[i];
            }
            if !(rho > 0. && rho.is_finite()) {
                return Err(IPMStatus::NumericalError);
            }
            let beta = if previous == 0. { 0. } else { rho / previous };
            for i in 0..dy.len() {
                self.search[i] = self.residual[i] * self.diagonal[i] + beta * self.search[i];
            }
            previous = rho;
            self.apply(a, dx, None)?;
            let curvature = dot(&self.search, &self.product);
            if !(curvature > 0. && curvature.is_finite()) {
                return Err(IPMStatus::NumericalError);
            }
            let step = rho / curvature;
            for (i, y) in dy.iter_mut().enumerate() {
                *y += step * self.search[i];
                self.residual[i] -= step * self.product[i];
            }
            if norm_inf(&self.residual) <= target || iteration + 1 == budget {
                self.apply(a, dx, Some(dy))?;
                for i in 0..dy.len() {
                    self.residual[i] = self.rhs[i] - self.product[i];
                }
                if self.residual.iter().any(|v| !v.is_finite()) {
                    return Err(IPMStatus::NumericalError);
                }
                // A nearly free column can cause large cancellation when
                // applying the Schur product. Bound its roundoff scale by
                // |B_ij| <= sqrt(B_ii B_jj) for the SPD matrix B. Retain
                // an independent cap on the actual relative residual.
                let mut magnitude = 0.;
                let mut largest = 0_f64;
                for (&d, &y) in self.diagonal.iter().zip(dy.iter()) {
                    let root = d.sqrt().recip();
                    magnitude += root * y.abs();
                    largest = largest.max(root);
                }
                let noise = 8. * f64::EPSILON * largest * magnitude;
                converged = norm_inf(&self.residual) <= target.max(noise.min(1e-8 * scale.max(1.)));
                previous = 0.;
            }
        }
        if !converged {
            return Err(IPMStatus::NumericalError);
        }
        if let Some(reason) = (self.stop)() {
            return Err(reason);
        }
        a.mul_transpose_vec(dy, dx);
        for j in 0..dx.len() {
            dx[j] = (dx[j] - rx[j]) * self.theta[j];
        }
        if dx.iter().chain(dy.iter()).all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(IPMStatus::NumericalError)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn matrix_free_screen_requires_width_degree_fill_and_memory_pressure() {
        let mut a = CscMatrix {
            num_rows: 64,
            num_cols: 256,
            col_ptrs: (0..=256).map(|j| j * 64).collect(),
            row_indices: (0..64).cycle().take(64 * 256).collect(),
            values: vec![1.; 64 * 256],
        };
        assert!(prefer_matrix_free(&a, 32_000));
        assert!(!prefer_matrix_free(&a, usize::MAX));
        a.num_rows = 65;
        assert!(!prefer_matrix_free(&a, 32_000));
        assert!(!prefer_matrix_free(&example(), 1));
    }

    #[test]
    fn fused_normal_product_preserves_order_and_checks_cancellation() {
        let a = example();
        let mut product = vec![f64::NAN; a.num_rows];
        let theta = [1e-16, -2., 0., 1e16];
        for x in [[0.; 3], [1., 1., 1.], [-1e12, 1e-12, 3.]] {
            let mut t = [0.; 4];
            a.mul_transpose_vec(&x, &mut t);
            for (v, w) in t.iter_mut().zip(theta) {
                *v *= w;
            }
            let mut expected = [0.; 3];
            a.mul_vec(&t, &mut expected);
            normal_product(&a, &theta, &x, &mut product, &|| None).unwrap();
            assert_eq!(product, expected);
        }
        assert_eq!(
            normal_product(&a, &theta, &[1.; 3], &mut product, &|| Some(
                IPMStatus::Cancelled
            )),
            Err(IPMStatus::Cancelled)
        );
    }

    #[test]
    fn fallback_runs_once_only_on_storage_refusal() {
        let refused = || Err(IPMStatus::MemoryLimit);
        let unreachable = || -> Result<u8, IPMStatus> { panic!("unexpected allocation") };
        assert_eq!(select(true, "", true, unreachable, || Ok(7)), Ok(7));
        assert_eq!(select(true, "0", true, refused, unreachable), refused());
        assert_eq!(select(false, "", true, refused, unreachable), refused());
        assert_eq!(select(true, "", false, refused, || Ok(7)), Ok(7));
        assert_eq!(select(true, "", false, || Ok(3), unreachable), Ok(3));
        assert_eq!(select(true, "1", false, unreachable, || Ok(7)), Ok(7));
        assert_eq!(select(false, "1", false, refused, unreachable), refused());
        assert_eq!(select(true, "0", false, refused, unreachable), refused());
        for reason in [IPMStatus::NumericalError, IPMStatus::TimeLimit] {
            assert_eq!(
                select(true, "", false, || Err(reason), unreachable),
                Err(reason)
            );
        }
    }

    fn example() -> CscMatrix {
        CscMatrix {
            num_rows: 3,
            num_cols: 4,
            col_ptrs: vec![0, 2, 4, 6, 8],
            row_indices: vec![0, 1, 0, 2, 1, 2, 0, 2],
            values: vec![3., -1., 2., 4., -1., 0.5, 1., -2.],
        }
    }

    #[test]
    fn reuses_workspace_across_diagonals_with_direct_residual_checks() {
        let a = example();
        let mut s = Pcg::new(&a, 4096, 1e-7, &|| None).unwrap();
        for inv in [[1., 2., 3., 4.], [1e-2, 0.5, 100., 1e-3], [2., 2., 2., 2.]] {
            s.prepare(&a, &inv).unwrap();
            let rx = [-1., 2., 0., 0.5];
            let ry = [2., -1., 4.];
            let mut x = [0.; 4];
            let mut y = [0.; 3];
            s.solve(&a, &rx, &ry, &mut x, &mut y).unwrap();
            let mut primal = [0.; 3];
            let mut dual = [0.; 4];
            a.mul_vec(&x, &mut primal);
            a.mul_transpose_vec(&y, &mut dual);
            for i in 0..3 {
                assert!((primal[i] + s.reg * y[i] - ry[i]).abs() < 1e-8);
            }
            for j in 0..4 {
                assert!((dual[j] - inv[j] * x[j] - rx[j]).abs() < 1e-8);
            }
        }
        assert!(s.prepare(&a, &[1., 0., 1., 1.]).is_err());
        assert!(s.prepare(&a, &[1., 1., -1., 1.]).is_err());
    }

    #[test]
    fn checks_budget_before_allocating_and_stops_between_products() {
        let a = example();
        assert!(matches!(
            Pcg::new(&a, 151, 1e-8, &|| None),
            Err(IPMStatus::MemoryLimit)
        ));
        let polls = Cell::new(0usize);
        let stop = || {
            polls.set(polls.get() + 1);
            (polls.get() >= 4).then_some(IPMStatus::Cancelled)
        };
        let mut s = Pcg::new(&a, 152, 1e-8, &stop).unwrap();
        s.prepare(&a, &[1.; 4]).unwrap();
        assert_eq!(
            s.solve(&a, &[1.; 4], &[2.; 3], &mut [0.; 4], &mut [0.; 3]),
            Err(IPMStatus::Cancelled)
        );
        assert_eq!(polls.get(), 4);
    }
}
