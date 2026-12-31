//! Short convex branch-and-bound before the general MILP reformulation.
//! A relaxation is only a source of candidate primal and dual vectors.
//! Every fathomed box needs a separate supporting bound or a contradiction.
use super::*;

pub(super) struct Tangent {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Tangent {
    pub(super) fn new(n: usize) -> Self {
        Self {
            lower: vec![0.; n],
            upper: vec![0.; n],
        }
    }

    fn enclose_gradient(&mut self, q: &SparseHessian, x: &[f64]) {
        for (j, &d) in q.diagonal().iter().enumerate() {
            self.lower[j] = (d * x[j]).next_down();
            self.upper[j] = (d * x[j]).next_up();
        }
        for &(i, j, a) in q.couplings() {
            for (k, v) in [(i, x[j]), (j, x[i])] {
                self.lower[k] = a.mul_add(v, self.lower[k]).next_down();
                self.upper[k] = a.mul_add(v, self.upper[k]).next_up();
            }
        }
    }

    // For non-dominant PSD matrices the signed pair squares are no longer
    // a minorant. Cut a single epigraph with a supporting hyperplane of
    // x'Qx/2. Pay for rounding the gradient over the entire variable box.
    pub(super) fn epigraph(
        &mut self,
        p: &XepaModel,
        q: &SparseHessian,
        at: &[f64],
        gradient: &[f64],
    ) -> Option<LinearRow> {
        self.enclose_gradient(q, at);
        let mut lower = 0_f64;
        let mut entries = Vec::new();
        for (j, (&v, &g)) in at.iter().zip(gradient).enumerate() {
            if q.diagonal()[j] == 0. {
                continue;
            }
            let (l, h) = (self.lower[j], self.upper[j]);
            if !g.is_finite() || !l.is_finite() || !h.is_finite() {
                return None;
            }
            let product = if v >= 0. { h * v } else { l * v };
            lower = (-0.5_f64).mul_add(product.next_up(), lower).next_down();
            let error = (g - l).max(h - g).next_up();
            let width = p.col_lower[j].abs().max(p.col_upper[j].abs());
            lower = (-error).mul_add(width, lower).next_down();
            if g != 0. {
                entries.push((j, -g));
            }
        }
        entries.push((at.len(), 1.));
        lower.is_finite().then_some(LinearRow {
            entries,
            lower,
            upper: f64::INFINITY,
        })
    }

    // At v, f(x) >= offset - v'Qv/2 + (c+Qv)'x. Enclose Qv first
    // so cancellation in a signed sum cannot invalidate the lower bound.
    pub(super) fn support(
        &mut self,
        p: &XepaModel,
        q: &SparseHessian,
        x: &[f64],
        lo: &[f64],
        hi: &[f64],
        y: &[f64],
    ) -> Option<f64> {
        self.enclose_gradient(q, x);
        let mut b = p.offset;
        for (i, &price) in y.iter().enumerate() {
            if price == 0. {
                continue;
            }
            let rhs = if price > 0. {
                p.row_lower[i]
            } else {
                p.row_upper[i]
            };
            if !rhs.is_finite() {
                return None;
            }
            b = price.mul_add(rhs, b).next_down();
        }
        for (j, &v) in x.iter().enumerate() {
            let (l, h) = (self.lower[j], self.upper[j]);
            let product = if v >= 0. { h * v } else { l * v };
            b = (-0.5_f64).mul_add(product.next_up(), b).next_down();
            let mut gl = (p.cost[j] + l).next_down();
            let mut gh = (p.cost[j] + h).next_up();
            if !y.is_empty() {
                let (rows, values) = p.a_matrix.col_slice(j);
                for (&i, &a) in rows.iter().zip(values) {
                    gl = (-a).mul_add(y[i], gl).next_down();
                    gh = (-a).mul_add(y[i], gh).next_up();
                }
            }
            if !gl.is_finite() || !gh.is_finite() {
                return None;
            }
            let at = |z: f64| if z >= 0. { gl * z } else { gh * z };
            b = (b + at(lo[j]).min(at(hi[j])).next_down()).next_down();
        }
        b.is_finite().then_some(b)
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
    let end = start + Duration::from_secs_f64((o.seconds * 0.5).min(0.2));
    let mut root = p.clone();
    let mut discrete = Vec::new();
    for (j, kind) in root.integrality.iter_mut().enumerate() {
        let (l, h) = (&mut root.col_lower[j], &mut root.col_upper[j]);
        if *kind == Integrality::Binary {
            *l = l.max(0.);
            *h = h.min(1.);
        }
        if *kind != Integrality::Continuous {
            *l = l.ceil();
            *h = h.floor();
            *kind = Integrality::Continuous;
            discrete.push(j);
        }
        if !l.is_finite() || !h.is_finite() || *l > *h {
            return None;
        }
    }
    let rows = p.a_matrix.to_csr();
    let mut tangent = Tangent::new(p.num_cols);
    let mut best = XepaSolution::empty(Status::Optimal);
    best.objective = f64::INFINITY;
    best.bound = f64::INFINITY;
    let mut open = vec![(root.col_lower.clone(), root.col_upper.clone())];
    let mut gradient = vec![0.; p.num_cols];
    while let Some((lo, hi)) = open.pop() {
        if best.nodes >= 64 || xepa_core::execution::cancelled() {
            return None;
        }
        let seconds = end.checked_duration_since(Instant::now())?.as_secs_f64();
        best.nodes += 1;
        if super::box_contradiction(p, &rows, &lo, &hi) {
            continue;
        }
        root.col_lower = lo;
        root.col_upper = hi;
        let solver = BoxedIpmSolver::new(IPMSettings {
            time_limit_secs: seconds,
            tolerance: (o.tolerance * 0.0001).min(1e-12),
            ..Default::default()
        });
        let r = solver
            .solve_problem_quadratic(&root, q, xepa_core::execution::token().as_deref())
            .ok()?;
        if matches!(r.status, IPMStatus::TimeLimit | IPMStatus::Cancelled) {
            return None;
        }
        // Divergent prices on a failed relaxation sometimes separate the
        // original rows and child box. A status by itself never prunes.
        if r.y.len() != p.num_rows || r.y.iter().any(|v| !v.is_finite()) {
            return None;
        }
        if r.primal_infeasibility > o.tolerance
            && xepa_core::certificate::separates(&(&root).into(), &r.y)
        {
            continue;
        }
        if r.x.len() != p.num_cols || r.x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        best.iterations += r.iterations;
        let (lo, hi) = (&root.col_lower, &root.col_upper);
        let b = tangent.support(p, q, &r.x, lo, hi, &r.y)?;
        if b >= best.objective {
            best.bound = best.bound.min(b);
            continue;
        }
        let mut x = r.x;
        let mut split = None;
        let mut fraction = 0.;
        for &j in &discrete {
            let v = x[j].clamp(lo[j], hi[j]);
            let delta = (v - v.round()).abs();
            if delta > fraction {
                fraction = delta;
                split = Some((j, v));
            }
            x[j] = v.round();
        }
        if fraction <= o.tolerance {
            q.product(&x, &mut gradient);
            let f = super::quadratic_cost(p.offset, &p.cost, &x, gradient.iter().copied());
            let activity = p.a_matrix.checked_activity(&x);
            let feasible = |v: &[f64], l: &[f64], u: &[f64]| {
                v.iter().enumerate().all(|(i, &t)| {
                    t.is_finite() && t >= l[i] - o.tolerance && t <= u[i] + o.tolerance
                })
            };
            if f.is_finite()
                && f >= b - o.tolerance
                && feasible(&x, lo, hi)
                && feasible(&activity, &p.row_lower, &p.row_upper)
            {
                if f < best.objective {
                    best.x = x;
                    best.objective = f;
                }
                if best.objective - b <= o.tolerance {
                    best.bound = best.bound.min(b);
                    continue;
                }
            }
        }
        let (j, v) = split?;
        let mut up = lo.clone();
        let mut down = hi.clone();
        up[j] = v.ceil();
        down[j] = v.floor();
        open.push((up, hi.clone()));
        open.push((lo.clone(), down));
        if v.round() > v {
            let n = open.len();
            open.swap(n - 1, n - 2);
        }
    }
    if best.x.is_empty() || best.objective - best.bound > o.tolerance {
        return None;
    }
    best.bound = best.bound.min(best.objective);
    Some(best)
}
