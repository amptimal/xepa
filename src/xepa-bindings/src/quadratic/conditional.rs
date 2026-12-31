//! Bounded search when fixing the integers separates the continuous problem.
//! Project rows onto independent intervals, minimize each scalar quadratic,
//! then check a supporting bound against the original Hessian. If a leaf
//! cannot be certified, leave the full problem to outer approximation.
use super::*;

struct Search<'a> {
    p: &'a XepaModel,
    q: &'a SparseHessian,
    rows: xepa_core::CsrMatrix,
    discrete: Vec<usize>,
    end: Instant,
    tol: f64,
    best: XepaSolution,
    lo: Vec<f64>,
    hi: Vec<f64>,
    x: Vec<f64>,
    gradient: Vec<f64>,
    tangent: super::branch::Tangent,
}

impl Search<'_> {
    /// Enclose the range of each remaining continuous column. Expand
    /// subtraction and division separately, including for negative pivots.
    fn project(&mut self) -> Option<bool> {
        self.lo.copy_from_slice(&self.p.col_lower);
        self.hi.copy_from_slice(&self.p.col_upper);
        for &j in &self.discrete {
            self.lo[j] = self.x[j];
            self.hi[j] = self.x[j];
        }
        for i in 0..self.p.num_rows {
            let (cols, vals) = self.rows.row_slice(i);
            let (mut low, mut high) = (0_f64, 0_f64);
            let mut pivot = None;
            for (&j, &a) in cols.iter().zip(vals) {
                if a == 0. {
                    continue;
                }
                if self.lo[j] == self.hi[j] {
                    low = a.mul_add(self.lo[j], low).next_down();
                    high = a.mul_add(self.hi[j], high).next_up();
                } else if pivot.replace((j, a)).is_some() {
                    return None;
                }
            }
            if !low.is_finite() || !high.is_finite() {
                return None;
            }
            let l = (self.p.row_lower[i] - high).next_down();
            let u = (self.p.row_upper[i] - low).next_up();
            if let Some((j, a)) = pivot {
                let (l, u) = if a > 0. { (l, u) } else { (u, l) };
                self.lo[j] = self.lo[j].max((l / a).next_down());
                self.hi[j] = self.hi[j].min((u / a).next_up());
                if self.lo[j] > self.hi[j] {
                    return Some(false);
                }
            } else if l > 0. || u < 0. {
                return Some(false);
            }
        }
        Some(true)
    }

    fn leaf(&mut self) -> Option<()> {
        self.best.nodes += 1;
        if !self.project()? {
            return Some(());
        }
        for (j, v) in self.x.iter_mut().enumerate() {
            *v = if self.lo[j] == self.hi[j] {
                self.lo[j]
            } else {
                0.
            };
        }
        self.q.product(&self.x, &mut self.gradient);
        for (j, &d) in self.q.diagonal().iter().enumerate() {
            if self.lo[j] == self.hi[j] {
                continue;
            }
            let slope = self.p.cost[j] + self.gradient[j];
            let t = if d > 0. {
                -slope / d
            } else if slope < 0. {
                self.hi[j]
            } else {
                self.lo[j]
            };
            self.x[j] = t.clamp(self.lo[j], self.hi[j]);
        }
        let b = self
            .tangent
            .support(self.p, self.q, &self.x, &self.lo, &self.hi, &[])?;
        self.best.bound = self.best.bound.min(b);
        if b >= self.best.objective {
            return Some(());
        }
        for i in 0..self.p.num_rows {
            let (cols, vals) = self.rows.row_slice(i);
            let v = xepa_core::certificate::dot(
                0.,
                cols.iter().zip(vals).map(|(&j, &a)| (a, self.x[j])),
            );
            if !v.is_finite()
                || v < self.p.row_lower[i] - self.tol
                || v > self.p.row_upper[i] + self.tol
            {
                return None;
            }
        }
        self.q.product(&self.x, &mut self.gradient);
        let f = super::quadratic_cost(
            self.p.offset,
            &self.p.cost,
            &self.x,
            self.gradient.iter().copied(),
        );
        if !f.is_finite() || f < b - self.tol {
            return None;
        }
        if f < self.best.objective {
            self.best.x.clone_from(&self.x);
            self.best.objective = f;
        }
        Some(())
    }
}

pub(super) fn try_solve(
    p: &XepaModel,
    q: &SparseHessian,
    o: XepaOptions,
    start: Instant,
) -> Option<XepaSolution> {
    if p.num_cols > 512 || p.num_rows > 512 || p.a_matrix.nnz() > 16384 {
        return None;
    }
    let free =
        |j: usize| p.integrality[j] == Integrality::Continuous && p.col_lower[j] != p.col_upper[j];
    if q.couplings().iter().any(|&(i, j, _)| free(i) && free(j)) {
        return None;
    }
    let mut discrete = Vec::new();
    let mut x = p.col_lower.clone();
    let mut last = p.col_upper.clone();
    let mut count = 1_usize;
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind == Integrality::Binary {
            x[j] = x[j].max(0.);
            last[j] = last[j].min(1.);
        }
        if !x[j].is_finite() || !last[j].is_finite() || last[j] < x[j] {
            return None;
        }
        if kind != Integrality::Continuous {
            x[j] = x[j].ceil();
            last[j] = last[j].floor();
            if last[j] < x[j] || x[j].abs().max(last[j].abs()) >= (1_u64 << 53) as f64 {
                return None;
            }
            discrete.push(j);
            count = count.checked_mul((last[j] - x[j] + 1.) as usize)?;
            if count > 16384 {
                return None;
            }
        }
    }
    let first = x.clone();
    let mut best = XepaSolution::empty(Status::Infeasible);
    best.objective = f64::INFINITY;
    best.bound = f64::INFINITY;
    let mut s = Search {
        p,
        q,
        rows: p.a_matrix.to_csr(),
        discrete,
        best,
        end: start + Duration::from_secs_f64((o.seconds * 0.25).min(0.05)),
        tol: o.tolerance,
        lo: x.clone(),
        hi: last.clone(),
        x,
        gradient: vec![0.; p.num_cols],
        tangent: super::branch::Tangent::new(p.num_cols),
    };
    for _ in 0..count {
        if Instant::now() >= s.end || xepa_core::execution::cancelled() {
            return None;
        }
        s.leaf()?;
        for &j in &s.discrete {
            if s.x[j] < last[j] {
                s.x[j] += 1.;
                break;
            }
            s.x[j] = first[j];
        }
    }
    if !s.best.x.is_empty() {
        if s.best.objective - s.best.bound > o.tolerance {
            return None;
        }
        s.best.bound = s.best.bound.min(s.best.objective);
        s.best.status = Status::Optimal;
    }
    Some(s.best)
}
