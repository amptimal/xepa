//! Nesterov–Todd directions in the homogeneous self-dual embedding.
//! A product of nonnegative scalars and Lorentz cones has the same
//! scalar border as the LP embedding. The only non-diagonal entries in
//! the primal scaling matrix are local to one cone.
use super::*;
use std::ops::Range;

fn norm(x: &[f64]) -> f64 {
    x.iter().fold(0_f64, |s, &x| s.hypot(x))
}

fn root_det(x: &[f64]) -> f64 {
    let r = norm(&x[1..]);
    (x[0] - r).sqrt() * (x[0] + r).sqrt()
}

fn jordan(a: &[f64], b: &[f64], out: &mut [f64]) {
    out[0] = dot(a, b);
    for k in 1..a.len() {
        out[k] = a[0].mul_add(b[k], b[0] * a[k]);
    }
}

// Solve lambda ∘ z = r in place.
fn divide(lambda: &[f64], r: &mut [f64]) {
    let root = root_det(lambda);
    r[0] = (lambda[0].mul_add(r[0], -dot(&lambda[1..], &r[1..])) / root) / root;
    for k in 1..r.len() {
        r[k] = (-lambda[k]).mul_add(r[0], r[k]) / lambda[0];
    }
}

struct Block {
    range: Range<usize>,
    // W is a positive scalar times a Lorentz boost. Its inverse
    // negates the spatial part and reciprocates the scalar.
    w: Vec<f64>,
    scale: f64,
    lambda: Vec<f64>,
}

fn boost(w: &[f64], scale: f64, inverse: bool, x: &[f64], out: &mut [f64]) {
    let sign = if inverse { -1. } else { 1. };
    let s = if inverse { 1. / scale } else { scale };
    let inner = dot(&w[1..], &x[1..]);
    let beta = sign * x[0] + inner / (1. + w[0]);
    out[0] = s * w[0].mul_add(x[0], sign * inner);
    for k in 1..x.len() {
        out[k] = s * w[k].mul_add(beta, x[k]);
    }
}

impl Block {
    fn new(range: Range<usize>) -> Self {
        Self {
            w: vec![0.; range.len()],
            lambda: vec![0.; range.len()],
            range,
            scale: 1.,
        }
    }

    // M = W² = r (2ww' - J), J = diag(1,-I), Mx = z.
    fn update(&mut self, p: &Point, diag: &mut [f64], edges: &mut [Edge], next: &mut usize) {
        let x = &p.x[self.range.clone()];
        let z = &p.z[self.range.clone()];
        let (a, b) = (root_det(x), root_det(z));
        let r = b / a;
        let den = (2. * (1. + (dot(x, z) / a) / b)).sqrt();
        for i in 0..x.len() {
            let jx = if i == 0 { x[i] } else { -x[i] };
            self.w[i] = (z[i] / b + jx / a) / den;
        }
        self.scale = r.sqrt();
        boost(&self.w, self.scale, false, x, &mut self.lambda);
        for (i, &v) in self.w.iter().enumerate() {
            diag[self.range.start + i] = r * (2. * v * v + if i == 0 { -1. } else { 1. });
            for &u in &self.w[..i] {
                edges[*next].2 = 2. * r * v * u;
                *next += 1;
            }
        }
    }

    // q = W L(lambda)^-1 (target*e - (W dx_aff) ∘ (W^-1 dz_aff)) - z.
    fn complement(
        &self,
        p: &Point,
        target: f64,
        aff: Option<&Point>,
        out: &mut [f64],
        scratch: &mut [f64],
    ) {
        let d = self.range.len();
        let (a, rest) = scratch.split_at_mut(d);
        let (b, rest) = rest.split_at_mut(d);
        let tmp = &mut rest[..d];
        if let Some(step) = aff {
            boost(&self.w, self.scale, false, &step.x[self.range.clone()], a);
            boost(&self.w, self.scale, true, &step.z[self.range.clone()], b);
            jordan(a, b, tmp);
            for v in tmp.iter_mut() {
                *v = -*v;
            }
        } else {
            tmp.fill(0.);
        }
        tmp[0] += target;
        divide(&self.lambda, tmp);
        boost(
            &self.w,
            self.scale,
            false,
            tmp,
            &mut out[self.range.clone()],
        );
        for j in self.range.clone() {
            out[j] -= p.z[j];
        }
    }
}

fn step(p: &Point, d: &Point, orthant: usize, blocks: &[Block]) -> f64 {
    let mut max = 1_f64;
    for (s, ds) in [(p.tau, d.tau), (p.kappa, d.kappa)] {
        if ds < 0. {
            max = max.min(-s / ds);
        }
    }
    for (v, dv) in [(&p.x, &d.x), (&p.z, &d.z)] {
        for i in 0..orthant {
            if dv[i] < 0. {
                max = max.min(-v[i] / dv[i]);
            }
        }
        for block in blocks {
            let k = block.range.start;
            let inside = |t: f64| {
                let r =
                    (k + 1..block.range.end).fold(0_f64, |r, j| r.hypot(t.mul_add(dv[j], v[j])));
                t.mul_add(dv[k], v[k]) > r
            };
            if !inside(max) {
                // Closed-form exact Lorentz cone boundary:
                // (v_0 + t dv_0)^2 - ||v_1 + t dv_1||^2 = a*t^2 + 2*b*t + c = 0.
                let v0 = v[k];
                let d0 = dv[k];
                let mut v1_sq = 0.0_f64;
                let mut d1_sq = 0.0_f64;
                let mut vd1 = 0.0_f64;
                for j in k + 1..block.range.end {
                    v1_sq = v[j].mul_add(v[j], v1_sq);
                    d1_sq = dv[j].mul_add(dv[j], d1_sq);
                    vd1 = v[j].mul_add(dv[j], vd1);
                }
                let a = d0 * d0 - d1_sq;
                let b = v0 * d0 - vd1;
                let c = v0 * v0 - v1_sq;
                let mut root = None;
                if c > 0.0 {
                    let disc = (b * b - a * c).max(0.0).sqrt();
                    if a.abs() <= 1e-15 * (b.abs() + c.abs()).max(1.0) {
                        if b < 0.0 {
                            root = Some(-c / (2.0 * b));
                        }
                    } else if a < 0.0 {
                        // Concave quadratic with c > 0 has one positive root: (-b - disc) / a = c / (-b + disc).
                        let denom = -b + disc;
                        if denom > 0.0 {
                            root = Some(c / denom);
                        }
                    } else if b < 0.0 {
                        // Convex quadratic with c > 0, b < 0: smaller positive root = c / (-b + disc).
                        let denom = -b + disc;
                        if denom > 0.0 {
                            root = Some(c / denom);
                        }
                    }
                }
                if let Some(t) = root.filter(|&t| t.is_finite() && t > 0.0 && t < max) {
                    let mut safe = t;
                    // Nudge back by a few ulps if rounding sits on the boundary.
                    for _ in 0..8 {
                        if inside(safe) {
                            break;
                        }
                        safe *= 1.0 - 1e-12;
                    }
                    if inside(safe) {
                        max = safe;
                        continue;
                    }
                }
                let mut lo = 0.;
                for _ in 0..52 {
                    let mid = (lo + max) * 0.5;
                    if inside(mid) {
                        lo = mid;
                    } else {
                        max = mid;
                    }
                }
                max = lo;
            }
        }
    }
    max
}

struct Cones {
    orthant: usize,
    blocks: Vec<Block>,
    diag: Vec<f64>,
    edges: Vec<Edge>,
    scratch: Vec<f64>,
}

impl Cones {
    fn new(n: usize, sizes: &[usize], budget: usize) -> Result<Self, String> {
        let mut orthant = n;
        let mut count = 0usize;
        for &d in sizes {
            if d < 2 || d > orthant {
                return Err("invalid Lorentz cone dimensions".into());
            }
            orthant -= d;
            count = count.saturating_add(d.saturating_mul(d - 1) / 2);
        }
        if count.saturating_mul(96) > budget || count > u32::MAX as usize {
            return Err("cone blocks exceed the factor memory limit".into());
        }
        let mut start = orthant;
        let mut blocks = Vec::with_capacity(sizes.len());
        let mut edges = Vec::with_capacity(count);
        for &d in sizes {
            blocks.push(Block::new(start..start + d));
            for j in start..start + d {
                for i in start..j {
                    edges.push((i, j, 0.));
                }
            }
            start += d;
        }
        Ok(Self {
            orthant,
            blocks,
            edges,
            diag: vec![0.; n],
            scratch: vec![0.; 3 * sizes.iter().max().copied().unwrap_or(0)],
        })
    }

    // Farkas alternative for equality form. Round b'y down and every
    // component of A'y outwards. The entire enclosure must lie in -K.
    // A small ray residual by itself cannot prove infeasibility.
    fn separates(&self, a: &CscMatrix, b: &[f64], y: &[f64]) -> bool {
        let mut lower = 0.;
        for (&v, &w) in b.iter().zip(y) {
            if v != 0. && w != 0. {
                lower = v.mul_add(w, lower).next_down();
            }
        }
        if !lower.is_finite() || lower <= 0. || y.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let price = |j: usize| {
            let (mut l, mut h) = (0., 0.);
            for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let v = y[a.row_indices[k]];
                let w = a.values[k];
                if v != 0. && w != 0. {
                    l = v.mul_add(w, l).next_down();
                    h = v.mul_add(w, h).next_up();
                }
            }
            (l, h)
        };
        for j in 0..self.orthant {
            let h = price(j).1;
            if !h.is_finite() || h > 0. {
                return false;
            }
        }
        for block in &self.blocks {
            let h = price(block.range.start).1;
            if !h.is_finite() || h > 0. {
                return false;
            }
            let mut radius = 0.;
            for j in block.range.clone().skip(1) {
                let (lo, hi) = price(j);
                let r = lo.abs().max(hi.abs());
                if !r.is_finite() {
                    return false;
                }
                if r != 0. {
                    radius = r.mul_add(r, radius).next_up();
                }
            }
            if radius != 0. && (!radius.is_finite() || radius.sqrt().next_up() > -h) {
                return false;
            }
        }
        true
    }

    fn violation(&self, v: &[f64]) -> f64 {
        if v.iter().any(|x| !x.is_finite()) {
            return f64::INFINITY;
        }
        let mut worst = v[..self.orthant].iter().fold(0_f64, |m, &x| m.max(-x));
        for block in &self.blocks {
            let x = &v[block.range.clone()];
            worst = worst.max(norm(&x[1..]) - x[0]);
        }
        worst
    }

    fn update(&mut self, p: &Point) -> bool {
        for j in 0..self.orthant {
            self.diag[j] = p.z[j] / p.x[j];
        }
        let mut next = 0;
        for block in &mut self.blocks {
            block.update(p, &mut self.diag, &mut self.edges, &mut next);
        }
        self.diag.iter().all(|&v| v.is_finite() && v > 0.)
            && self.edges.iter().all(|e| e.2.is_finite())
    }

    fn energy(&self, v: &[f64]) -> f64 {
        let mut sum = 0.;
        for j in 0..self.orthant {
            sum += self.diag[j] * v[j] * v[j];
        }
        for block in &self.blocks {
            let x = &v[block.range.clone()];
            let mut temp = 0.;
            let inner = dot(&block.w[1..], &x[1..]);
            let beta = x[0] + inner / (1. + block.w[0]);
            for i in 1..x.len() {
                temp += block.w[i].mul_add(beta, x[i]).powi(2);
            }
            temp += block.w[0].mul_add(x[0], inner).powi(2);
            sum += block.scale * block.scale * temp;
        }
        sum
    }

    fn complement(&mut self, p: &Point, target: f64, aff: Option<&Point>, z: &mut [f64]) {
        for j in 0..self.orthant {
            z[j] = (target - aff.map_or(0., |d| d.x[j] * d.z[j])) / p.x[j] - p.z[j];
        }
        for block in &self.blocks {
            block.complement(p, target, aff, z, &mut self.scratch);
        }
    }
}

impl BoxedIpmSolver {
    /// Minimize c'x with Ax=b and x in a product of cones. Leading
    /// columns are nonnegative. Each trailing block of the given sizes
    /// represents (t,u) with t >= ||u||₂. The returned y and s satisfy
    /// A'y + s = c at optimality. An unfinished trajectory has no proof
    /// significance and is never promoted to an infeasibility decision.
    pub fn solve_conic(
        &self,
        a: &CscMatrix,
        b: &[f64],
        c: &[f64],
        sizes: &[usize],
        cancel: Option<&AtomicBool>,
    ) -> Result<IPMResult, String> {
        let timer = Instant::now();
        let (n, m) = (c.len(), b.len());
        if n == 0
            || a.num_cols != n
            || a.num_rows != m
            || a.col_ptrs.len() != n + 1
            || a.col_ptrs.first() != Some(&0)
            || a.col_ptrs.last() != Some(&a.values.len())
            || !a.col_ptrs.is_sorted()
            || a.row_indices.len() != a.values.len()
            || a.row_indices.iter().any(|&i| i >= m)
            || a.col_ptrs
                .windows(2)
                .any(|w| a.row_indices[w[0]..w[1]].windows(2).any(|x| x[0] >= x[1]))
            || b.iter().chain(c).chain(&a.values).any(|v| !v.is_finite())
        {
            return Err("expected a finite conic LP with canonical CSC columns".into());
        }
        let settings = &self.settings;
        let tol = settings.tolerance;
        if !(tol > 0. && tol.is_finite() && tol < 1.) || settings.time_limit_secs.is_nan() {
            return Err("invalid conic solver tolerances or time limit".into());
        }
        let interrupted = || {
            if cancel.is_some_and(|f| f.load(Ordering::Relaxed))
                || xepa_core::execution::cancelled()
            {
                Some(IPMStatus::Cancelled)
            } else if timer.elapsed().as_secs_f64() >= settings.time_limit_secs {
                Some(IPMStatus::TimeLimit)
            } else {
                None
            }
        };
        if let Some(s) = interrupted() {
            return Ok(empty_result(n, m, s, timer));
        }
        let mut cones = Cones::new(n, sizes, settings.memory_limit_bytes)?;
        let mut kkt =
            AugmentedSystemSolver::with_budget(a, n, m, &cones.edges, settings.memory_limit_bytes)
                .map_err(|e| e.to_string())?;
        let slots = kkt.coupling_slots(&cones.edges)?;
        let mut p = Point::zeros(n, m);
        p.tau = 1.;
        p.kappa = 1.;
        p.x[..cones.orthant].fill(1.);
        for block in &cones.blocks {
            p.x[block.range.start] = 1.;
        }
        p.z.copy_from_slice(&p.x);
        let mut affine = Point::zeros(n, m);
        let mut corrector = Point::zeros(n, m);
        let mut rhs = vec![0.; n + m];
        let mut border = vec![0.; n + m];
        let mut sol = vec![0.; n + m];
        let mut rp = vec![0.; m];
        let mut rd = vec![0.; n];
        let degree = (cones.orthant + cones.blocks.len() + 1) as f64;
        let (bn, cn) = (norm_inf(b).max(1.), norm_inf(c).max(1.));
        let reg = settings.primal_regularization.clamp(1e-13, 1e-10);
        let mut it = 0;
        let status = loop {
            if let Some(s) = interrupted() {
                break s;
            }
            a.mul_vec(&p.x, &mut rp);
            a.mul_transpose_vec(&p.y, &mut rd);
            for i in 0..m {
                rp[i] = p.tau.mul_add(b[i], -rp[i]);
            }
            for j in 0..n {
                rd[j] = p.tau.mul_add(c[j], -rd[j]) - p.z[j];
            }
            let cost = dot(c, &p.x);
            let dual = dot(b, &p.y);
            let mu = (dot(&p.x, &p.z) + p.tau * p.kappa) / degree;
            if ![cost, dual, mu, p.tau, p.kappa]
                .iter()
                .all(|v| v.is_finite())
                || mu <= 0.
                || p.tau <= 0.
                || p.kappa <= 0.
                || rp.iter().chain(&rd).any(|x| !x.is_finite())
            {
                break IPMStatus::NumericalError;
            }
            if p.tau > p.kappa
                && norm_inf(&rp) <= tol * bn * p.tau
                && norm_inf(&rd) <= tol * cn * p.tau
                && (cost - dual).abs() <= tol * (p.tau + cost.abs() + dual.abs())
            {
                // Undo homogenization and independently recompute all
                // residuals. Scaled feasibility alone is insufficient.
                let mut result = empty_result(n, m, IPMStatus::Optimal, timer);
                for (dst, src) in [
                    (&mut result.x, &p.x),
                    (&mut result.s, &p.z),
                    (&mut result.y, &p.y),
                ] {
                    for (v, u) in dst.iter_mut().zip(src) {
                        *v = *u / p.tau;
                    }
                }
                result.iterations = it;
                result.primal_objective = dot(c, &result.x);
                result.dual_objective = dot(b, &result.y);
                result.complementarity_gap = dot(&result.x, &result.s).abs();
                let mut ax = vec![0.; m];
                let mut aty = vec![0.; n];
                a.mul_vec(&result.x, &mut ax);
                a.mul_transpose_vec(&result.y, &mut aty);
                for i in 0..m {
                    ax[i] -= b[i];
                }
                for j in 0..n {
                    aty[j] += result.s[j] - c[j];
                }
                result.primal_infeasibility = (norm_inf(&ax) / bn).max(cones.violation(&result.x));
                result.dual_infeasibility = (norm_inf(&aty) / cn).max(cones.violation(&result.s));
                let gap = tol * (1. + result.primal_objective.abs() + result.dual_objective.abs());
                if gap.is_finite()
                    && result
                        .y
                        .iter()
                        .chain(&ax)
                        .chain(&aty)
                        .all(|x| x.is_finite())
                    && result.primal_infeasibility <= tol
                    && result.dual_infeasibility <= tol
                    && result.complementarity_gap <= gap
                    && (result.primal_objective - result.dual_objective).abs() <= gap
                {
                    return Ok(result);
                }
            }
            if p.tau <= tol.sqrt() * p.kappa && cones.separates(a, b, &p.y) {
                let mut result = empty_result(n, m, IPMStatus::Infeasible, timer);
                result.iterations = it;
                result.y = p.y;
                return Ok(result);
            }
            if it >= settings.max_iterations {
                break IPMStatus::MaxIterations;
            }
            it += 1;
            if !cones.update(&p) {
                break IPMStatus::NumericalError;
            }
            kkt.set_couplings(&slots, &cones.edges);
            if kkt.factorize(a, &cones.diag, reg).is_err() {
                break IPMStatus::NumericalError;
            }
            rhs[..n].copy_from_slice(c);
            rhs[n..].copy_from_slice(b);
            kkt.solve_mut(&rhs, &mut border);
            let (bx, by) = border.split_at(n);
            let denom = p.kappa / p.tau + cones.energy(bx) + reg * dot(by, by);
            if !denom.is_finite() || denom <= 0. {
                break IPMStatus::NumericalError;
            }
            let direction = |cones: &mut Cones,
                             d: &mut Point,
                             target: f64,
                             aff: Option<&Point>,
                             rhs: &mut [f64],
                             sol: &mut [f64],
                             kkt: &mut AugmentedSystemSolver| {
                let qk = (target - aff.map_or(0., |h| h.tau * h.kappa)) / p.tau - p.kappa;
                cones.complement(&p, target, aff, &mut d.z);
                for j in 0..n {
                    rhs[j] = rd[j] - d.z[j];
                }
                rhs[n..].copy_from_slice(&rp);
                kkt.solve_mut(rhs, sol);
                let (dx, dy) = sol.split_at(n);
                d.tau = (cost - dual + p.kappa + qk + dot(c, dx) - dot(b, dy)) / denom;
                d.kappa = qk - p.kappa / p.tau * d.tau;
                for j in 0..n {
                    d.x[j] = d.tau.mul_add(bx[j], dx[j]);
                }
                for i in 0..m {
                    d.y[i] = d.tau.mul_add(by[i], dy[i]);
                }
                // Recover dz from the dual equations. Avoid subtracting
                // large, nearly parallel terms in the NT scaling matrix.
                a.mul_transpose_vec(&d.y, &mut d.z);
                for j in 0..n {
                    d.z[j] = d.tau.mul_add(c[j], rd[j] - d.z[j]);
                }
            };
            direction(
                &mut cones,
                &mut affine,
                0.,
                None,
                &mut rhs,
                &mut sol,
                &mut kkt,
            );
            let alpha = step(&p, &affine, cones.orthant, &cones.blocks);
            let sigma = (p.products(&affine, alpha) / (degree * mu))
                .clamp(0., 1.)
                .powi(3);
            if let Some(s) = interrupted() {
                break s;
            }
            direction(
                &mut cones,
                &mut corrector,
                sigma * mu,
                Some(&affine),
                &mut rhs,
                &mut sol,
                &mut kkt,
            );
            let alpha = settings.step_fraction.clamp(0.5, 0.99995)
                * step(&p, &corrector, cones.orthant, &cones.blocks);
            if !alpha.is_finite() || alpha <= 1e-13 {
                break IPMStatus::NumericalError;
            }
            p.advance(&corrector, alpha);
        };
        let mut result = empty_result(n, m, status, timer);
        result.iterations = it;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solver() -> BoxedIpmSolver {
        BoxedIpmSolver::new(IPMSettings::default())
    }

    #[test]
    fn nt_mapping_and_scaled_complementarity() {
        let mut p = Point::zeros(5, 0);
        p.x.copy_from_slice(&[2., 5., 3., -1., 2.]);
        p.z.copy_from_slice(&[3., 7., -2., 2., 1.]);
        let mut cones = Cones::new(5, &[4], usize::MAX).unwrap();
        assert!(cones.update(&p));
        let mut mz: Vec<_> = cones.diag.iter().zip(&p.x).map(|(d, v)| d * v).collect();
        for &(i, j, w) in &cones.edges {
            mz[i] += w * p.x[j];
            mz[j] += w * p.x[i];
        }
        assert!(mz.iter().zip(&p.z).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!((cones.energy(&p.x) - dot(&p.x, &p.z)).abs() < 1e-11);
        let mut q = [0.; 5];
        cones.complement(&p, 2., None, &mut q);
        let mut out = [0.; 4];
        for i in 0..5 {
            q[i] += p.z[i];
        }
        jordan(&p.x[1..], &q[1..], &mut out);
        assert!((out[0] - 2.).abs() < 1e-12 && norm(&out[1..]) < 1e-12);
    }

    #[test]
    fn strict_cone_separation_never_fathoms_a_feasible_boundary() {
        let a = CscMatrix {
            num_cols: 3,
            num_rows: 1,
            col_ptrs: vec![0, 1, 2, 2],
            row_indices: vec![0, 0],
            values: vec![1., 0.5],
        };
        let block = Cones::new(3, &[3], usize::MAX).unwrap();
        let r = solver()
            .solve_conic(&a, &[-2.], &[1., 0., 0.], &[3], None)
            .unwrap();
        assert_eq!(r.status, IPMStatus::Infeasible);
        assert!(block.separates(&a, &[-2.], &r.y));
        assert!(!block.separates(&a, &[0.], &r.y));
        let mut possible = a.clone();
        possible.values[1] = 1f64.next_up();
        assert!(!block.separates(&possible, &[-2.], &r.y));
    }

    #[test]
    fn mixed_product_primal_dual_and_interruptions() {
        // min 2s+t+u with s>=0, (t,3-s,4), (u,-12,5) in Q3.
        // The norm is 1-Lipschitz in s, so s=0 and the value is 18.
        let a = CscMatrix {
            num_cols: 7,
            num_rows: 4,
            col_ptrs: vec![0, 1, 1, 2, 3, 3, 4, 5],
            row_indices: vec![0, 0, 1, 2, 3],
            values: vec![1.; 5],
        };
        let c = [2., 1., 0., 0., 1., 0., 0.];
        let b = [3., 4., -12., 5.];
        let result = solver().solve_conic(&a, &b, &c, &[3, 3], None).unwrap();
        assert_eq!(
            result.status,
            IPMStatus::Optimal,
            "{:?} steps",
            result.iterations
        );
        assert!((result.primal_objective - 18.).abs() < 1e-6);
        assert!((result.dual_objective - 18.).abs() < 1e-6);
        for (&v, target) in result.y.iter().zip([0.6, 0.8, -12. / 13., 5. / 13.]) {
            assert!((v - target).abs() < 1e-4);
        }
        let stopped = AtomicBool::new(true);
        assert_eq!(
            solver()
                .solve_conic(&a, &b, &c, &[3, 3], Some(&stopped))
                .unwrap()
                .status,
            IPMStatus::Cancelled
        );
        assert!(solver().solve_conic(&a, &b, &c, &[1], None).is_err());
        assert!(solver().solve_conic(&a, &b, &c, &[3, 5], None).is_err());
        let mut invalid = a.clone();
        invalid.row_indices[1] = 4;
        assert!(
            solver()
                .solve_conic(&invalid, &b, &c, &[3, 3], None)
                .is_err()
        );
    }

    #[test]
    fn lorentz_support_functions_match_analytic_optima() {
        for d in 2..=13 {
            let a = CscMatrix {
                num_cols: d,
                num_rows: 1,
                col_ptrs: std::iter::once(0)
                    .chain(std::iter::repeat_n(1, d))
                    .collect(),
                row_indices: vec![0],
                values: vec![1.],
            };
            for seed in 0..40 {
                let radius = 1. + (seed % 8) as f64;
                let mut c: Vec<_> = (0..d)
                    .map(|i| ((123 * i + 71 * seed + 19 * i * seed) % 29) as f64 - 14.)
                    .collect();
                c[0] = 0.;
                let optimum = -radius * norm(&c[1..]);
                let r = solver().solve_conic(&a, &[radius], &c, &[d], None).unwrap();
                assert_eq!(r.status, IPMStatus::Optimal, "{seed} {d} {}", r.iterations);
                assert!((r.primal_objective - optimum).abs() < 1e-6 * (1. + optimum.abs()));
                assert!((r.dual_objective - optimum).abs() < 1e-6 * (1. + optimum.abs()));
            }
        }
    }
}
