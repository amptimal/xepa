//! Curvature under x = b + S u and subsequent column equilibration.
//! A sign change in either factor changes the sign of a cross term.
use super::{BoxedForm, ColMap};

pub(super) type Edge = (usize, usize, f64);

#[derive(Clone, Copy)]
pub(super) struct Terms<'a> {
    pub diagonal: &'a [f64],
    pub edges: &'a [Edge],
}

impl Terms<'_> {
    /// Accumulate Qx in an existing stationarity residual and return x'Qx/2.
    pub fn accumulate(self, x: &[f64], residual: &mut [f64]) -> f64 {
        let mut cost = 0.;
        for (j, &d) in self.diagonal.iter().enumerate() {
            let g = d * x[j];
            residual[j] += g;
            cost += 0.5 * x[j] * g;
        }
        for &(i, j, v) in self.edges {
            residual[i] = v.mul_add(x[j], residual[i]);
            residual[j] = v.mul_add(x[i], residual[j]);
            cost += x[i] * v * x[j];
        }
        cost
    }
}

fn affine(map: &ColMap) -> (f64, Option<(usize, f64)>) {
    match *map {
        ColMap::Fixed(v) => (v, None),
        ColMap::Shifted { idx, shift } => (shift, Some((idx, 1.))),
        ColMap::Flipped { idx, upper } => (upper, Some((idx, -1.))),
        ColMap::Free { idx } => (0., Some((idx, 1.))),
    }
}

pub(super) struct Curvature {
    pub diagonal: Vec<f64>,
    pub edges: Vec<Edge>,
}

impl Curvature {
    pub fn transform(q: Terms<'_>, form: &mut BoxedForm) -> Self {
        let mut diagonal = vec![0.; form.a.num_cols];
        for (&d, map) in q.diagonal.iter().zip(&form.col_map) {
            if d == 0. {
                continue;
            }
            let (base, var) = affine(map);
            form.obj_offset += 0.5 * d * base * base;
            if let Some((idx, sign)) = var {
                form.c[idx] += sign * d * base;
                diagonal[idx] = d;
            }
        }
        let mut edges = Vec::with_capacity(q.edges.len());
        for &(i, j, v) in q.edges {
            let (a, left) = affine(&form.col_map[i]);
            let (b, right) = affine(&form.col_map[j]);
            form.obj_offset += a * v * b;
            if let Some((k, s)) = left {
                form.c[k] += s * v * b;
            }
            if let Some((l, t)) = right {
                form.c[l] += t * v * a;
            }
            if let (Some((k, s)), Some((l, t))) = (left, right) {
                edges.push((k.min(l), k.max(l), s * t * v));
            }
        }
        Self { diagonal, edges }
    }

    pub fn scaled(&self, scale: &[f64]) -> Self {
        Self {
            diagonal: self
                .diagonal
                .iter()
                .zip(scale)
                .map(|(v, s)| v * s * s)
                .collect(),
            edges: self
                .edges
                .iter()
                .map(|&(i, j, v)| (i, j, scale[i] * v * scale[j]))
                .collect(),
        }
    }

    pub fn terms(&self) -> Terms<'_> {
        Terms {
            diagonal: &self.diagonal,
            edges: &self.edges,
        }
    }
}

impl Terms<'_> {
    /// Row lookup for the small subset of multipliers recovered from
    /// stationarity near active bounds. Keep the separable path allocation-free.
    pub fn adjacency(&self) -> Option<xepa_core::CscMatrix> {
        if self.edges.is_empty() {
            return None;
        }
        let n = self.diagonal.len();
        let mut rows = Vec::with_capacity(self.edges.len() * 2);
        let mut cols = Vec::with_capacity(rows.capacity());
        let mut values = Vec::with_capacity(rows.capacity());
        for &(i, j, v) in self.edges {
            rows.extend([i, j]);
            cols.extend([j, i]);
            values.extend([v, v]);
        }
        Some(xepa_core::CscMatrix::from_coo(&rows, &cols, &values, n, n))
    }

    /// With all effective rows gone, minimize along each box coordinate
    /// exactly. The tangent support certifies the entire box, independent
    /// of the size of the last step. Defer to the augmented method when
    /// the box is poorly conditioned or the support is unbounded.
    pub fn box_optimum(
        self,
        input: &super::View<'_>,
        form: &BoxedForm,
        tolerance: f64,
        interrupted: impl Fn() -> Option<super::IPMStatus>,
        timer: std::time::Instant,
    ) -> Option<super::IPMResult> {
        let n = input.cost.len();
        let mut x = vec![0.; n];
        for (j, v) in x.iter_mut().enumerate() {
            let (lo, hi) = (input.col_lower[j], input.col_upper[j]);
            if lo > hi || (matches!(form.col_map[j], ColMap::Fixed(_)) && lo != hi) {
                return None;
            }
            *v = 0f64.clamp(lo, hi);
        }
        let mut gradient = input.cost.to_vec();
        self.accumulate(&x, &mut gradient);
        let adjacent = self.adjacency()?;
        for sweep in 1..=64 {
            for j in 0..n {
                if j % 1024 == 0 && interrupted().is_some() {
                    return None;
                }
                let (lo, hi) = (input.col_lower[j], input.col_upper[j]);
                if lo == hi {
                    continue;
                }
                let v = if self.diagonal[j] > 0. {
                    (x[j] - gradient[j] / self.diagonal[j]).clamp(lo, hi)
                } else if gradient[j] > 0. {
                    lo
                } else if gradient[j] < 0. {
                    hi
                } else {
                    continue;
                };
                if !v.is_finite() {
                    return None;
                }
                let change = v - x[j];
                if change == 0. {
                    continue;
                }
                x[j] = v;
                let (rows, values) = adjacent.col_slice(j);
                for (&i, &a) in rows.iter().zip(values) {
                    gradient[i] = a.mul_add(change, gradient[i]);
                }
            }
            gradient.copy_from_slice(input.cost);
            let objective =
                input.offset + super::dot(input.cost, &x) + self.accumulate(&x, &mut gradient);
            if !objective.is_finite() {
                return None;
            }
            let mut gap = 0.;
            let mut dual = 0f64;
            for (j, &g) in gradient.iter().enumerate() {
                if g == 0. {
                    continue;
                }
                let side = if g > 0. {
                    input.col_lower[j]
                } else {
                    input.col_upper[j]
                };
                if x[j] != side {
                    gap += g * (x[j] - side);
                    dual = dual.max(g.abs());
                }
            }
            if dual <= tolerance && gap <= tolerance * (1. + objective.abs()) {
                return Some(super::IPMResult {
                    bounds: Some(form.exact_multipliers(&gradient)),
                    x,
                    y: vec![0.; input.a.num_rows],
                    s: gradient,
                    status: super::IPMStatus::Optimal,
                    iterations: sweep,
                    primal_objective: objective,
                    dual_objective: objective - gap,
                    primal_infeasibility: 0.,
                    dual_infeasibility: dual,
                    complementarity_gap: gap,
                    solve_time_secs: timer.elapsed().as_secs_f64(),
                });
            }
        }
        None
    }
}

/// Proximal recovery for a stalled Newton solve. Split both A x and x
/// into their boxes. The primal step uses a single quasi-definite factor:
/// [-Q-rho I, A'; A, I/rho]. No normal equations or dense Hessian.
pub(super) fn recover(
    p: &xepa_core::LpProblem,
    q: &xepa_core::model::SparseHessian,
    settings: &super::IPMSettings,
    prior: &super::IPMResult,
    timer: std::time::Instant,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Option<super::IPMResult> {
    use super::{AugmentedSystemSolver, CscMatrix, IPMStatus};
    let expired = || {
        timer.elapsed().as_secs_f64() >= settings.time_limit_secs
            || cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
    };
    let (n, m) = (p.num_cols, p.num_rows);
    if expired() || n + m > 8192 || n == 0 {
        return None;
    }
    let a = CscMatrix {
        num_rows: m,
        num_cols: n,
        col_ptrs: p.a_matrix.col_ptrs.clone(),
        row_indices: p.a_matrix.row_indices.clone(),
        values: p.a_matrix.values.clone(),
    };
    let rho = super::norm_inf(q.diagonal()).sqrt().clamp(1e-5, 1e5);
    let diagonal: Vec<_> = q.diagonal().iter().map(|&d| d + rho).collect();
    let mut system = AugmentedSystemSolver::with_couplings(&a, n, m, q.couplings()).ok()?;
    system.factorize(&a, &diagonal, rho.recip()).ok()?;
    let mut rhs = vec![0.; n + m];
    let mut step = rhs.clone();
    let mut dual = rhs.clone();
    let mut z: Vec<_> = p
        .col_lower
        .iter()
        .chain(&p.row_lower)
        .zip(p.col_upper.iter().chain(&p.row_upper))
        .map(|(&l, &u)| 0f64.clamp(l, u))
        .collect();
    let mut values = rhs.clone();
    let mut gradient = vec![0.; n];
    let mut aty = gradient.clone();
    let mut prices = vec![0.; m];
    let tol = settings.tolerance.clamp(1e-12, 1e-9);
    let limit = (20_000_000 / (a.nnz() + n + m + q.couplings().len())).min(20000);
    for iter in 1..=limit {
        if iter % 16 == 1 && expired() {
            return None;
        }
        for j in 0..n {
            rhs[j] = p.cost[j] - rho * (z[j] - dual[j]);
        }
        for i in n..n + m {
            rhs[i] = z[i] - dual[i];
        }
        system.solve_mut(&rhs, &mut step);
        values[..n].copy_from_slice(&step[..n]);
        a.mul_vec(&step[..n], &mut values[n..]);
        let sides = p
            .col_lower
            .iter()
            .chain(&p.row_lower)
            .zip(p.col_upper.iter().chain(&p.row_upper));
        for (j, (&lo, &hi)) in sides.enumerate() {
            let relaxed = 1.6 * values[j] - 0.6 * z[j];
            let arg = relaxed + dual[j];
            if !arg.is_finite() {
                return None;
            }
            z[j] = arg.clamp(lo, hi);
            dual[j] = arg - z[j];
        }
        if iter % 16 != 0 {
            continue;
        }
        // Projection fixes multiplier signs and identifies active sides.
        // Check stationarity and primal feasibility on the original data.
        let x = &z[..n];
        q.product(x, &mut gradient);
        let objective = p.offset + super::dot(&p.cost, x) + 0.5 * super::dot(x, &gradient);
        a.mul_vec(x, &mut values[n..]);
        for i in 0..m {
            prices[i] = -rho * dual[n + i];
        }
        a.mul_transpose_vec(&prices, &mut aty);
        let mut primal = 0f64;
        let mut stationarity = 0f64;
        let mut mismatch = 0.;
        for j in 0..n {
            gradient[j] += p.cost[j] - aty[j];
            let residual = gradient[j] + rho * dual[j];
            stationarity = stationarity.max(residual.abs());
            mismatch += residual * x[j];
        }
        for i in 0..m {
            let error = values[n + i] - z[n + i];
            primal = primal.max(error.abs());
            mismatch += prices[i] * error;
        }
        if primal <= tol
            && stationarity <= tol
            && mismatch.abs() <= tol * (1. + objective.abs())
            && objective.is_finite()
            && mismatch.is_finite()
            && gradient.iter().chain(&prices).all(|v| v.is_finite())
        {
            let (lower, upper) = (
                dual[..n].iter().map(|v| (-rho * v).max(0.)).collect(),
                dual[..n].iter().map(|v| (rho * v).max(0.)).collect(),
            );
            return Some(super::IPMResult {
                status: IPMStatus::Optimal,
                x: x.to_vec(),
                y: prices,
                s: gradient,
                bounds: Some(super::BoundMultipliers { lower, upper }),
                iterations: prior.iterations + iter,
                primal_objective: objective,
                dual_objective: objective - mismatch,
                primal_infeasibility: primal,
                dual_infeasibility: stationarity,
                complementarity_gap: mismatch.abs(),
                solve_time_secs: timer.elapsed().as_secs_f64(),
            });
        }
    }
    None
}
