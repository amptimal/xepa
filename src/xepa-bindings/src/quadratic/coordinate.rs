//! Warm-startable dual coordinate ascent for strictly convex box QPs.
//!
//! With all other prices held fixed, row activity is monotone in its
//! multiplier. A scalar search solves that coordinate even across changes
//! of the active bounds. Every pruning bound is recomputed independently.
//! Failure to certify within the work budget defers to barrier or OA.
use super::{Integrality, Status, XepaModel, XepaOptions, XepaSolution};
use std::time::{Duration, Instant};
use xepa_core::CsrMatrix;

#[derive(Clone)]
struct Node {
    lo: Vec<f64>,
    hi: Vec<f64>,
    y: Vec<f64>,
}

struct Kernel<'a> {
    p: &'a XepaModel,
    q: &'a [f64],
    rows: CsrMatrix,
    end: Instant,
    tol: f64,
}

impl Kernel<'_> {
    fn sweep(&self, node: &mut Node, linear: &mut [f64]) -> Option<()> {
        self.p.a_matrix.matvec_transpose(&node.y, linear);
        for (j, d) in linear.iter_mut().enumerate() {
            *d -= self.p.cost[j];
        }
        for i in 0..self.p.num_rows {
            if i % 16 == 0 && (Instant::now() >= self.end || xepa_core::execution::cancelled()) {
                return None;
            }
            let (cols, values) = self.rows.row_slice(i);
            let old = node.y[i];
            let activity = |price: f64| -> f64 {
                cols.iter()
                    .zip(values)
                    .map(|(&j, &a)| {
                        let x = a.mul_add(price - old, linear[j]) / self.q[j];
                        a * x.clamp(node.lo[j], node.hi[j])
                    })
                    .sum()
            };
            let zero = activity(0.);
            let target = zero.clamp(self.p.row_lower[i], self.p.row_upper[i]);
            let price = if target == zero {
                0.
            } else {
                let mut left = 0_f64;
                let mut right = 0_f64;
                for (&j, &a) in cols.iter().zip(values) {
                    if a == 0. {
                        continue;
                    }
                    for x in [node.lo[j], node.hi[j]] {
                        let b = old + self.q[j].mul_add(x, -linear[j]) / a;
                        if !b.is_finite() {
                            return None;
                        }
                        left = left.min(b);
                        right = right.max(b);
                    }
                }
                if target > zero {
                    left = 0.;
                } else {
                    right = 0.;
                }
                for _ in 0..64 {
                    let mid = left.midpoint(right);
                    if mid == left || mid == right {
                        break;
                    }
                    let v = activity(mid);
                    if v == target {
                        left = mid;
                        right = mid;
                        break;
                    }
                    if v < target {
                        left = mid;
                    } else {
                        right = mid;
                    }
                }
                left.midpoint(right)
            };
            node.y[i] = price;
            for (&j, &a) in cols.iter().zip(values) {
                linear[j] = a.mul_add(price - old, linear[j]);
            }
        }
        Some(())
    }

    /// Tangent lower bound for the Lagrangian at x. For each column,
    /// minimize (c + Qx - A'y) z - x'Qx/2 over its full current box.
    /// Fused operations need one outward step per endpoint.
    fn bound(&self, node: &Node, x: &[f64]) -> Option<f64> {
        let mut bound = self.p.offset;
        for (i, &y) in node.y.iter().enumerate() {
            if y == 0. {
                continue;
            }
            let b = if y > 0. {
                self.p.row_lower[i]
            } else {
                self.p.row_upper[i]
            };
            bound = y.mul_add(b, bound).next_down();
        }
        for (j, &v) in x.iter().enumerate() {
            let g = self.q[j].mul_add(v, self.p.cost[j]);
            let (mut lo, mut hi) = (g.next_down(), g.next_up());
            let (ids, values) = self.p.a_matrix.col_slice(j);
            for (&i, &a) in ids.iter().zip(values) {
                lo = (-a).mul_add(node.y[i], lo).next_down();
                hi = (-a).mul_add(node.y[i], hi).next_up();
            }
            if !lo.is_finite() || !hi.is_finite() {
                return None;
            }
            let endpoint = |z: f64| if z >= 0. { lo * z } else { hi * z };
            let support = endpoint(node.lo[j]).min(endpoint(node.hi[j])).next_down();
            let square = (v * v).next_up();
            let penalty = ((square * self.q[j]).next_up() * 0.5).next_up();
            bound = ((bound + support).next_down() - penalty).next_down();
        }
        bound.is_finite().then_some(bound)
    }

    fn point(&self, node: &Node, linear: &[f64]) -> Option<XepaSolution> {
        let mut x = Vec::with_capacity(linear.len());
        let mut rc = Vec::with_capacity(linear.len());
        for (j, &d) in linear.iter().enumerate() {
            let v = (d / self.q[j]).clamp(node.lo[j], node.hi[j]);
            let reduced = self.q[j].mul_add(v, -d);
            if !v.is_finite() || !reduced.is_finite() {
                return None;
            }
            if (v > node.lo[j] && reduced > self.tol) || (v < node.hi[j] && reduced < -self.tol) {
                return None;
            }
            x.push(v);
            rc.push(reduced);
        }
        let objective = super::quadratic_cost(
            self.p.offset,
            &self.p.cost,
            &x,
            self.q.iter().zip(&x).map(|(d, v)| d * v),
        );
        let activity = self.p.a_matrix.checked_activity(&x);
        for (i, &v) in activity.iter().enumerate() {
            let (l, u) = (self.p.row_lower[i], self.p.row_upper[i]);
            if !v.is_finite()
                || v < l - self.tol
                || v > u + self.tol
                || (v > l + self.tol && node.y[i] > self.tol)
                || (v < u - self.tol && node.y[i] < -self.tol)
            {
                return None;
            }
        }
        let bound = self.bound(node, &x)?;
        let scale = objective.abs().max(1.);
        if !objective.is_finite() || (objective - bound).abs() > self.tol * scale {
            return None;
        }
        Some(XepaSolution {
            status: Status::Optimal,
            x,
            row_dual: node.y.clone(),
            col_dual: rc,
            basis: None,
            objective,
            bound: bound.min(objective),
            nodes: 0,
            iterations: 0,
        })
    }
}

pub(super) fn try_solve(p: &XepaModel, q: &[f64], opts: XepaOptions) -> Option<XepaSolution> {
    if p.num_rows > 512
        || p.num_cols > 2048
        || p.a_matrix.nnz() > 32768
        || q.iter().any(|&v| v <= 0.)
        || p.col_lower
            .iter()
            .chain(&p.col_upper)
            .any(|v| !v.is_finite())
        || p.row_lower.iter().zip(&p.row_upper).any(|(l, u)| l > u)
    {
        return None;
    }
    let end = Instant::now() + Duration::from_secs_f64((opts.seconds * 0.25).min(0.1));
    let mut root = Node {
        lo: p.col_lower.clone(),
        hi: p.col_upper.clone(),
        y: vec![0.; p.num_rows],
    };
    let mut discrete = Vec::new();
    for (j, &kind) in p.integrality.iter().enumerate() {
        if kind == Integrality::Binary {
            root.lo[j] = root.lo[j].max(0.);
            root.hi[j] = root.hi[j].min(1.);
        }
        if kind != Integrality::Continuous {
            root.lo[j] = root.lo[j].ceil();
            root.hi[j] = root.hi[j].floor();
            discrete.push(j);
        }
        if root.lo[j] > root.hi[j] {
            return None;
        }
    }
    let kernel = Kernel {
        p,
        q,
        rows: p.a_matrix.to_csr(),
        end,
        tol: opts.tolerance.min(1e-9),
    };
    let mut open = vec![root];
    let mut linear = vec![0.; p.num_cols];
    let (mut visited, mut sweeps) = (0, 0);
    let mut best: Option<XepaSolution> = None;
    let mut lower = f64::INFINITY;
    while let Some(mut node) = open.pop() {
        if visited >= 256 || Instant::now() >= end || xepa_core::execution::cancelled() {
            return None;
        }
        visited += 1;
        if super::box_contradiction(p, &kernel.rows, &node.lo, &node.hi) {
            continue;
        }
        let mut result = None;
        for _ in 0..32 {
            kernel.sweep(&mut node, &mut linear)?;
            // Recompute reduced gradients instead of certifying an
            // accumulated sequence of potentially cancelling updates.
            p.a_matrix.matvec_transpose(&node.y, &mut linear);
            for (v, c) in linear.iter_mut().zip(&p.cost) {
                *v -= c;
            }
            sweeps += 1;
            if let Some(r) = kernel.point(&node, &linear) {
                result = Some(r);
                break;
            }
        }
        let r = result?;
        if best.as_ref().is_some_and(|b| r.bound >= b.objective) {
            lower = lower.min(r.bound);
            continue;
        }
        let branch = discrete
            .iter()
            .copied()
            .filter(|&j| r.x[j].fract() != 0.)
            .max_by(|&i, &j| {
                (r.x[i] - r.x[i].round())
                    .abs()
                    .total_cmp(&(r.x[j] - r.x[j].round()).abs())
            });
        if let Some(j) = branch {
            let mut down = node.clone();
            down.hi[j] = r.x[j].floor();
            node.lo[j] = r.x[j].ceil();
            if r.x[j].round() == down.hi[j] {
                open.push(node);
                open.push(down);
            } else {
                open.push(down);
                open.push(node);
            }
        } else {
            lower = lower.min(r.bound);
            if best.as_ref().is_none_or(|b| r.objective < b.objective) {
                best = Some(r);
            }
        }
    }
    let mut r = best?;
    r.bound = lower;
    r.iterations = sweeps;
    if !discrete.is_empty() {
        r.nodes = visited;
        if !super::closes_gap(r.objective, r.bound, opts) {
            r.status = Status::Feasible;
        }
        r.row_dual.clear();
        r.col_dual.clear();
    }
    Some(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coupled() -> XepaModel {
        let text = "NAME coupled\nROWS\n N obj\n G a\n L b\nCOLUMNS\n x a 1\n y a 1 b -1\n z b -1\nRHS\n r a 2 b -1\nBOUNDS\n UP u x 3\n UP u y 3\n UP u z 3\nENDATA\n";
        XepaModel::from_owned_mps(xepa_core::mps::parse_mps_str(text).unwrap())
    }

    #[test]
    fn recovers_two_active_prices_and_certifies_branch_children() {
        let mut p = coupled();
        let q = [1., 2., 3.];
        let r = try_solve(&p, &q, Default::default()).unwrap();
        for (v, expected) in r.x.iter().zip([7. / 6., 5. / 6., 1. / 6.]) {
            assert!((v - expected).abs() < 1e-8);
        }
        assert!((r.row_dual[0] - 7. / 6.).abs() < 1e-8);
        assert!((r.row_dual[1] + 0.5).abs() < 1e-8);
        assert!(r.bound <= 17. / 12. + 1e-12);
        p.integrality[1] = Integrality::Binary;
        let r = try_solve(&p, &q, Default::default()).unwrap();
        assert!(r.nodes >= 3 && r.row_dual.is_empty());
        assert_eq!(r.x[1], 1.);
        assert!((r.objective - 1.5).abs() < 1e-9 && r.bound <= 1.5 && r.bound >= 1.5 - 1e-8);
        p.cost[1] = -100.;
        assert_eq!(try_solve(&p, &q, Default::default()).unwrap().x[1], 1.);
    }

    #[test]
    fn declines_unbounded_boxes_zero_curvature_and_interruption() {
        let mut p = coupled();
        assert!(try_solve(&p, &[1., 2., 0.], Default::default()).is_none());
        assert!(
            try_solve(
                &p,
                &[1.; 3],
                XepaOptions {
                    seconds: 0.,
                    ..Default::default()
                }
            )
            .is_none()
        );
        p.col_upper[0] = f64::INFINITY;
        assert!(try_solve(&p, &[1.; 3], Default::default()).is_none());
    }
}
