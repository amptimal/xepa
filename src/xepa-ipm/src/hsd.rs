//! Homogeneous primal-dual embedding for boxed LPs.
//!
//! Ax = b τ, A' y + z − t = c τ, x + w = u τ,
//! c'x − b'y + u't + κ = 0. Bound equations are implicit and
//! free columns have neither z nor t. Eliminating z, t, w and κ
//! leaves a scalar border on the usual symmetric quasi-definite KKT.
//! A predictor and corrector share the factor and the border solve.

use super::*;

#[path = "hsd/soc.rs"]
mod soc;

struct Point {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
    t: Vec<f64>,
    tau: f64,
    kappa: f64,
}

impl Point {
    fn zeros(n: usize, m: usize) -> Self {
        Self {
            x: vec![0.; n],
            y: vec![0.; m],
            z: vec![0.; n],
            w: vec![0.; n],
            t: vec![0.; n],
            tau: 0.,
            kappa: 0.,
        }
    }

    fn interior(kinds: &[VarKind], m: usize) -> Self {
        let mut p = Self::zeros(kinds.len(), m);
        p.tau = 1.;
        p.kappa = 1.;
        for (j, &kind) in kinds.iter().enumerate() {
            match kind {
                VarKind::Free => continue,
                VarKind::NonNeg => p.x[j] = 1.,
                VarKind::Boxed(u) => {
                    p.x[j] = (0.5 * u).min(1.);
                    p.w[j] = u - p.x[j];
                    p.t[j] = 1. / p.w[j].max(1.);
                }
            }
            p.z[j] = 1.;
        }
        p
    }

    fn step(&self, kinds: &[VarKind], d: &Self) -> f64 {
        let (ap, ad) = max_step_lengths(
            kinds, &self.x, &self.w, &self.z, &self.t, &d.x, &d.w, &d.z, &d.t,
        );
        let mut alpha = ap.min(ad);
        if d.tau < 0. {
            alpha = alpha.min(-self.tau / d.tau);
        }
        if d.kappa < 0. {
            alpha = alpha.min(-self.kappa / d.kappa);
        }
        alpha
    }

    fn advance(&mut self, d: &Self, a: f64) {
        for (v, dv) in [
            (&mut self.x, &d.x),
            (&mut self.y, &d.y),
            (&mut self.z, &d.z),
            (&mut self.w, &d.w),
            (&mut self.t, &d.t),
        ] {
            for (x, dx) in v.iter_mut().zip(dv) {
                *x += a * dx;
            }
        }
        self.tau += a * d.tau;
        self.kappa += a * d.kappa;
    }

    fn products(&self, d: &Self, a: f64) -> f64 {
        let mut sum = (self.tau + a * d.tau) * (self.kappa + a * d.kappa);
        for j in 0..self.x.len() {
            sum += (self.x[j] + a * d.x[j]) * (self.z[j] + a * d.z[j])
                + (self.w[j] + a * d.w[j]) * (self.t[j] + a * d.t[j]);
        }
        sum
    }
}

pub(super) struct Embedding<'a> {
    pub a: &'a CscMatrix,
    pub b: &'a [f64],
    pub c: &'a [f64],
    pub kinds: &'a [VarKind],
    pub form: &'a BoxedForm,
    pub input: &'a View<'a>,
    pub row_scale: &'a [f64],
    pub primal_scale: &'a [f64],
    pub col_scale: &'a [f64],
}

impl Embedding<'_> {
    /// Mehrotra projected starting point for the HSD embedding:
    /// solves a single unit-diagonal projection for primal `x_0` and dual
    /// `(y_0, z_0)`, shifts non-free coordinates strictly positive, and keeps
    /// `Free` variables at their projected values. Falls back to `Point::interior`
    /// if the initial factorization fails.
    fn mehrotra_start(&self, kkt: &mut KktSolver) -> Point {
        let (m, n) = (self.a.num_rows, self.a.num_cols);
        let fallback = Point::interior(self.kinds, m);
        if m == 0 || n == 0 {
            return fallback;
        }
        let unit = vec![1.0_f64; n];
        if kkt.factorize(self.a, &unit).is_err() {
            return fallback;
        }
        let zeros_n = vec![0.0_f64; n];
        let zeros_m = vec![0.0_f64; m];
        let mut x0 = vec![0.0_f64; n];
        let mut y_tmp = vec![0.0_f64; m];
        if kkt
            .solve(self.a, &zeros_n, self.b, &mut x0, &mut y_tmp)
            .is_err()
            || x0.iter().any(|v| !v.is_finite())
        {
            return fallback;
        }
        let mut s0 = vec![0.0_f64; n];
        let mut y0 = vec![0.0_f64; m];
        if kkt
            .solve(self.a, self.c, &zeros_m, &mut s0, &mut y0)
            .is_err()
            || y0.iter().chain(&s0).any(|v| !v.is_finite())
        {
            return fallback;
        }
        // Compute dual residual z0 = c - A^T y0.
        let mut aty = vec![0.0_f64; n];
        self.a.mul_transpose_vec(&y0, &mut aty);
        let mut p = Point::zeros(n, m);
        p.tau = 1.0;
        p.kappa = 1.0;
        p.y.copy_from_slice(&y0);

        let mut min_x = 0.0_f64;
        let mut min_z = 0.0_f64;
        for (j, &kind) in self.kinds.iter().enumerate() {
            let zj = self.c[j] - aty[j];
            match kind {
                VarKind::Free => {
                    p.x[j] = x0[j];
                }
                VarKind::NonNeg => {
                    min_x = min_x.min(x0[j]);
                    min_z = min_z.min(zj);
                }
                VarKind::Boxed(u) => {
                    let xj = x0[j].clamp(0.1 * u, 0.9 * u);
                    min_x = min_x.min(xj);
                    min_z = min_z.min(zj);
                }
            }
        }
        let dx = (-1.5 * min_x).max(1.0);
        let dz = (-1.5 * min_z).max(1.0);
        for (j, &kind) in self.kinds.iter().enumerate() {
            let zj = self.c[j] - aty[j];
            match kind {
                VarKind::Free => {}
                VarKind::NonNeg => {
                    p.x[j] = (x0[j] + dx).max(1.0);
                    p.z[j] = (zj + dz).max(1.0);
                }
                VarKind::Boxed(u) => {
                    let xj = x0[j].clamp(0.1 * u, 0.9 * u);
                    p.x[j] = xj.max(1e-2 * u.min(1.0));
                    p.w[j] = (u - p.x[j]).max(1e-2 * u.min(1.0));
                    if zj >= 0.0 {
                        p.z[j] = (zj + dz).max(1.0);
                        p.t[j] = (1.0 / p.w[j].max(1.0)).max(1e-2);
                    } else {
                        p.t[j] = (-zj + dz).max(1.0);
                        p.z[j] = (1.0 / p.x[j].max(1.0)).max(1e-2);
                    }
                }
            }
        }
        p
    }

    pub fn solve(
        &self,
        settings: &IPMSettings,
        kkt: &mut KktSolver,
        timer: Instant,
        interrupted: impl Fn() -> Option<IPMStatus>,
    ) -> IPMResult {
        let (m, n) = (self.a.num_rows, self.a.num_cols);
        let mut p = self.mehrotra_start(kkt);
        let mut aff = Point::zeros(n, m);
        let mut dir = Point::zeros(n, m);
        let mut corr_d = Point::zeros(n, m);
        let mut cand = Point::zeros(n, m);
        let zero_m = vec![0.; m];
        let mut refinement = None;
        let mut krylov = fgmres::Workspace::for_lp(settings, n, m).map(|ws| (ws, vec![0.; n]));
        let mut diagonal = vec![0.; n];
        let mut border_x = vec![0.; n];
        let mut border_y = vec![0.; m];
        let mut gradient = vec![0.; n];
        let mut rhs = vec![0.; n];
        let mut rp = vec![0.; m];
        let mut rd = vec![0.; n];
        let mut ru = vec![0.; n];
        let degree =
            (1 + self.form.num_boxed + self.kinds.iter().filter(|&&k| k != VarKind::Free).count())
                as f64;
        let tol = settings.tolerance;
        let scale_b = norm_inf(self.b).max(1.);
        let scale_c = norm_inf(self.c).max(1.);
        let mut it = 0;
        let status = loop {
            if let Some(s) = interrupted() {
                break s;
            }
            // Periodic homogenization renormalization: keep tau + kappa = O(1)
            // so iterates never drift into underflow/overflow on long runs.
            let tk = p.tau + p.kappa;
            if tk > 1e3 || tk < 1e-3 {
                let s = 2.0 / tk.max(1e-30);
                for v in
                    p.x.iter_mut()
                        .chain(&mut p.y)
                        .chain(&mut p.z)
                        .chain(&mut p.w)
                        .chain(&mut p.t)
                {
                    *v *= s;
                }
                p.tau *= s;
                p.kappa *= s;
            }
            let mu = p.products(&aff, 0.) / degree;
            if !(mu > 0. && mu.is_finite() && p.tau > 0. && p.kappa > 0.) {
                break IPMStatus::NumericalError;
            }

            self.a.mul_vec(&p.x, &mut rp);
            self.a.mul_transpose_vec(&p.y, &mut rd);
            let cost = dot(self.c, &p.x);
            let mut dual = dot(self.b, &p.y);
            for (r, b) in rp.iter_mut().zip(self.b) {
                *r = p.tau * b - *r;
            }
            for (j, &kind) in self.kinds.iter().enumerate() {
                rd[j] = p.tau * self.c[j] - rd[j] - p.z[j] + p.t[j];
                let mut shift = 0.;
                diagonal[j] = if kind == VarKind::Free {
                    settings
                        .primal_regularization
                        .max(if matches!(kkt, KktSolver::Iterative(_)) {
                            1e-6
                        } else {
                            1e-14
                        })
                } else {
                    (p.z[j] / p.x[j]).max(1e-12) + settings.primal_regularization.max(1e-12)
                };
                if let VarKind::Boxed(u) = kind {
                    ru[j] = u * p.tau - p.x[j] - p.w[j];
                    dual -= u * p.t[j];
                    shift = u * (p.t[j] / p.w[j]);
                    diagonal[j] += (p.t[j] / p.w[j]).max(1e-12);
                }
                rhs[j] = self.c[j] - shift;
                gradient[j] = self.c[j] + shift;
            }
            if p.tau > p.kappa
                && norm_inf(&rp) <= tol * p.tau * scale_b
                && norm_inf(&rd) <= tol * p.tau * scale_c
                && (cost - dual).abs() <= tol * (p.tau + cost.abs() + dual.abs())
                && let Some(r) = self.optimum(&p, it, tol, timer)
            {
                return r;
            }
            if p.tau <= tol.sqrt() * p.kappa
                && let Some(r) = self.certificate(&p, it, timer)
            {
                return r;
            }
            if it >= settings.max_iterations {
                break IPMStatus::MaxIterations;
            }
            it += 1;
            if diagonal.iter().any(|&v| v <= 0. || !v.is_finite()) {
                break IPMStatus::NumericalError;
            }
            let mut factored = false;
            let mut retries = 0usize;
            for attempt in 0..4 {
                if kkt.factorize(self.a, &diagonal).is_ok() {
                    factored = true;
                    retries = attempt;
                    break;
                }
                kkt.bump_regularization();
            }
            if !factored {
                break IPMStatus::NumericalError;
            }
            if retries == 0 && it > 2 {
                kkt.relax_regularization(1e-12, 1e-12);
            }
            if let Some(s) = interrupted() {
                break s;
            }
            if let Err(reason) = kkt.solve(self.a, &rhs, self.b, &mut border_x, &mut border_y) {
                break reason;
            }
            // Evaluate the Schur complement as a sum of squares. The
            // difference of the three dot products loses all precision
            // near an active upper bound or a nearly optimal normal solve.
            let reg = match kkt {
                #[cfg(xepa_accelerate)]
                KktSolver::Dense(d) => d.reg,
                KktSolver::Border(b) => b.reg,
                KktSolver::Iterative(pcg) => pcg.reg,
                KktSolver::Normal { base_reg, .. } => *base_reg,
                KktSolver::Augmented { dual_reg, .. } | KktSolver::CompactDual { dual_reg, .. } => {
                    *dual_reg
                }
            };
            let mut denom = p.kappa / p.tau + reg * dot(&border_y, &border_y);
            for (j, &v) in border_x.iter().enumerate() {
                if let VarKind::Boxed(u) = self.kinds[j] {
                    denom += (p.z[j] / p.x[j]) * v * v + (p.t[j] / p.w[j]) * (u - v) * (u - v);
                } else {
                    denom += diagonal[j] * v * v;
                }
            }
            if !denom.is_finite() || denom <= 0. {
                break IPMStatus::NumericalError;
            }

            let mut direction = |out: &mut Point, target: f64, correction: Option<&Point>| {
                let qk = (target - correction.map_or(0., |d| d.tau * d.kappa)) / p.tau - p.kappa;
                let mut gap_rhs = cost - dual + p.kappa + qk;
                for (j, &kind) in self.kinds.iter().enumerate() {
                    if kind != VarKind::Free {
                        out.z[j] =
                            (target - correction.map_or(0., |d| d.x[j] * d.z[j])) / p.x[j] - p.z[j];
                    }
                    if let VarKind::Boxed(u) = kind {
                        out.t[j] =
                            (target - correction.map_or(0., |d| d.w[j] * d.t[j]) - p.t[j] * ru[j])
                                / p.w[j]
                                - p.t[j];
                        gap_rhs += u * out.t[j];
                    }
                    rhs[j] = rd[j] - out.z[j] + out.t[j];
                }
                kkt.solve(self.a, &rhs, &rp, &mut out.x, &mut out.y)?;
                out.tau = (gap_rhs + dot(&gradient, &out.x) - dot(self.b, &out.y)) / denom;
                out.kappa = qk - (p.kappa / p.tau) * out.tau;
                for (dy, by) in out.y.iter_mut().zip(&border_y) {
                    *dy += out.tau * by;
                }
                for (dx, bx) in out.x.iter_mut().zip(&border_x) {
                    *dx += out.tau * bx;
                }
                // Slack elimination may subtract nearly equal numbers and
                // multiply the error by a large active-row weight. Correct
                // the *combined* Newton equation, before recovering prices.
                if correction.is_some()
                    && mu < 1e-4 * p.tau * p.tau
                    && settings.refinement_steps > 0
                {
                    let (rx, ry, cx, cy) = refinement.get_or_insert_with(|| {
                        (vec![0.; n], vec![0.; m], vec![0.; n], vec![0.; m])
                    });
                    if let Some((ws, unshifted)) = &mut krylov {
                        // Hold the scalar border step fixed. The combined
                        // RHS must include both tau-dependent shifts.
                        for (j, &kind) in self.kinds.iter().enumerate() {
                            unshifted[j] = if kind == VarKind::Free {
                                0.
                            } else {
                                diagonal[j]
                            };
                            let shift = if let VarKind::Boxed(u) = kind {
                                u * (p.t[j] / p.w[j])
                            } else {
                                0.
                            };
                            rx[j] = rhs[j] + out.tau * (self.c[j] - shift);
                        }
                        for i in 0..m {
                            ry[i] = rp[i] + out.tau * self.b[i];
                        }
                        let rhs_scale = rx
                            .iter()
                            .chain(ry.iter())
                            .fold(p.tau.max(1.0), |acc, &v| acc.max(v.abs()));
                        ws.correct(
                            self.a,
                            unshifted,
                            kkt,
                            (rx, ry),
                            (&mut out.x, &mut out.y),
                            tol * 0.01 * rhs_scale,
                            &interrupted,
                        )?;
                    } else {
                        for _ in 0..settings.refinement_steps {
                            self.a.mul_transpose_vec(&out.y, rx);
                            self.a.mul_vec(&out.x, ry);
                            for j in 0..n {
                                let shift = if let VarKind::Boxed(u) = self.kinds[j] {
                                    u * (p.t[j] / p.w[j])
                                } else {
                                    0.
                                };
                                rx[j] = diagonal[j].mul_add(out.x[j], rhs[j] - rx[j])
                                    + out.tau * (self.c[j] - shift);
                            }
                            for i in 0..m {
                                ry[i] = rp[i] - ry[i] + out.tau * self.b[i];
                            }
                            if norm_inf(rx).max(norm_inf(ry)) <= tol * p.tau * 0.01 {
                                break;
                            }
                            kkt.solve(self.a, rx, ry, cx, cy)?;
                            for (v, &dv) in out.x.iter_mut().zip(cx.iter()) {
                                *v += dv;
                            }
                            for (v, &dv) in out.y.iter_mut().zip(cy.iter()) {
                                *v += dv;
                            }
                        }
                    }
                }
                for (j, &kind) in self.kinds.iter().enumerate() {
                    if kind != VarKind::Free {
                        out.z[j] -= p.z[j] / p.x[j] * out.x[j];
                    }
                    if let VarKind::Boxed(u) = kind {
                        let delta = u * out.tau - out.x[j];
                        out.w[j] = ru[j] + delta;
                        out.t[j] -= p.t[j] / p.w[j] * delta;
                    }
                    // Recover the tighter bound multiplier via dual stationarity
                    // (`A^T dy + dz - dt = rd + c * dtau`) when `x` or `w` is near zero.
                    let tight_lower = kind != VarKind::Free && p.x[j] < 1e-7 && p.z[j] >= p.x[j];
                    let tight_upper =
                        matches!(kind, VarKind::Boxed(_)) && p.w[j] < 1e-7 && p.t[j] >= p.w[j];
                    if tight_lower || tight_upper {
                        let mut diff = rd[j] + out.tau * self.c[j];
                        for k in self.a.col_ptrs[j]..self.a.col_ptrs[j + 1] {
                            diff = (-self.a.values[k]).mul_add(out.y[self.a.row_indices[k]], diff);
                        }
                        if tight_lower && (!tight_upper || p.x[j] <= p.w[j]) {
                            out.z[j] = diff + out.t[j];
                        } else {
                            out.t[j] = out.z[j] - diff;
                        }
                    }
                }
                Ok::<(), IPMStatus>(())
            };
            if let Err(reason) = direction(&mut aff, 0., None) {
                break reason;
            }
            let sigma = (p.products(&aff, p.step(self.kinds, &aff)) / (degree * mu))
                .clamp(0., 1.)
                .powi(3);
            if let Some(s) = interrupted() {
                break s;
            }
            let sigma_mu = sigma * mu;
            if let Err(reason) = direction(&mut dir, sigma_mu, Some(&aff)) {
                break reason;
            }

            // Adaptive Gondzio multiple centrality correctors (up to 2) for HSD.
            let mut cur_alpha = p.step(self.kinds, &dir);
            if sigma_mu > 1e-25 && cur_alpha < 0.99 {
                let target_lo = 0.1 * sigma_mu;
                let target_hi = 10.0 * sigma_mu;
                let clamp_delta = 10.0 * sigma_mu;
                for _ in 0..2 {
                    if interrupted().is_some() || cur_alpha >= 0.99 {
                        break;
                    }
                    let a_try = (cur_alpha + 0.08).min(1.0);
                    let prod_tk = (p.tau + a_try * dir.tau) * (p.kappa + a_try * dir.kappa);
                    let d_tk = (prod_tk.clamp(target_lo, target_hi) - prod_tk)
                        .clamp(-clamp_delta, clamp_delta);
                    let qk = d_tk / p.tau;
                    let mut gap_rhs = qk;
                    let mut any_push = d_tk != 0.0;
                    for (j, &kind) in self.kinds.iter().enumerate() {
                        corr_d.z[j] = 0.0;
                        corr_d.t[j] = 0.0;
                        if kind != VarKind::Free {
                            let pxz = (p.x[j] + a_try * dir.x[j]) * (p.z[j] + a_try * dir.z[j]);
                            let d_xz = (pxz.clamp(target_lo, target_hi) - pxz)
                                .clamp(-clamp_delta, clamp_delta);
                            if d_xz != 0.0 {
                                any_push = true;
                            }
                            corr_d.z[j] = d_xz / p.x[j];
                        }
                        if let VarKind::Boxed(u) = kind {
                            let pwt = (p.w[j] + a_try * dir.w[j]) * (p.t[j] + a_try * dir.t[j]);
                            let d_wt = (pwt.clamp(target_lo, target_hi) - pwt)
                                .clamp(-clamp_delta, clamp_delta);
                            if d_wt != 0.0 {
                                any_push = true;
                            }
                            corr_d.t[j] = d_wt / p.w[j];
                            gap_rhs += u * corr_d.t[j];
                        }
                        rhs[j] = -corr_d.z[j] + corr_d.t[j];
                    }
                    if !any_push {
                        break;
                    }
                    if kkt
                        .solve(self.a, &rhs, &zero_m, &mut corr_d.x, &mut corr_d.y)
                        .is_err()
                    {
                        break;
                    }
                    corr_d.tau =
                        (gap_rhs + dot(&gradient, &corr_d.x) - dot(self.b, &corr_d.y)) / denom;
                    corr_d.kappa = qk - (p.kappa / p.tau) * corr_d.tau;
                    if !corr_d.tau.is_finite() || !corr_d.kappa.is_finite() {
                        break;
                    }
                    for (dy, by) in corr_d.y.iter_mut().zip(&border_y) {
                        *dy += corr_d.tau * by;
                    }
                    for (dx, bx) in corr_d.x.iter_mut().zip(&border_x) {
                        *dx += corr_d.tau * bx;
                    }
                    for (j, &kind) in self.kinds.iter().enumerate() {
                        if kind != VarKind::Free {
                            corr_d.z[j] -= (p.z[j] / p.x[j]) * corr_d.x[j];
                        }
                        if let VarKind::Boxed(u) = kind {
                            let delta = u * corr_d.tau - corr_d.x[j];
                            corr_d.w[j] = delta;
                            corr_d.t[j] -= (p.t[j] / p.w[j]) * delta;
                        }
                        let tight_lower =
                            kind != VarKind::Free && p.x[j] < 1e-7 && p.z[j] >= p.x[j];
                        let tight_upper =
                            matches!(kind, VarKind::Boxed(_)) && p.w[j] < 1e-7 && p.t[j] >= p.w[j];
                        if tight_lower || tight_upper {
                            let mut diff = corr_d.tau * self.c[j];
                            for k in self.a.col_ptrs[j]..self.a.col_ptrs[j + 1] {
                                diff = (-self.a.values[k])
                                    .mul_add(corr_d.y[self.a.row_indices[k]], diff);
                            }
                            if tight_lower && (!tight_upper || p.x[j] <= p.w[j]) {
                                corr_d.z[j] = diff + corr_d.t[j];
                            } else {
                                corr_d.t[j] = corr_d.z[j] - diff;
                            }
                        }
                        cand.x[j] = dir.x[j] + corr_d.x[j];
                        cand.z[j] = dir.z[j] + corr_d.z[j];
                        cand.w[j] = dir.w[j] + corr_d.w[j];
                        cand.t[j] = dir.t[j] + corr_d.t[j];
                    }
                    for i in 0..m {
                        cand.y[i] = dir.y[i] + corr_d.y[i];
                    }
                    cand.tau = dir.tau + corr_d.tau;
                    cand.kappa = dir.kappa + corr_d.kappa;
                    let a_cand = p.step(self.kinds, &cand);
                    if a_cand.is_finite()
                        && a_cand >= (cur_alpha + 0.02).min(cur_alpha * 1.05 + 0.005)
                    {
                        std::mem::swap(&mut dir, &mut cand);
                        cur_alpha = a_cand;
                    } else {
                        break;
                    }
                }
            }

            let alpha = settings.step_fraction.clamp(0.5, 0.99995) * cur_alpha;
            if !alpha.is_finite() || alpha <= 1e-13 {
                break IPMStatus::NumericalError;
            }
            p.advance(&dir, alpha);
        };
        let mut r = empty_result(self.input.a.num_cols, self.input.a.num_rows, status, timer);
        r.iterations = it;
        r
    }

    fn reconstruct(&self, p: &Point, scale: f64, ray: bool) -> (Vec<f64>, Vec<f64>) {
        let variable = |j: usize| self.primal_scale[j] * p.x[j] / scale;
        let base = |b| if ray { 0. } else { b };
        let x = self
            .form
            .col_map
            .iter()
            .map(|&map| match map {
                ColMap::Fixed(v) => base(v),
                ColMap::Free { idx } => variable(idx),
                ColMap::Shifted { idx, shift } => base(shift) + variable(idx),
                ColMap::Flipped { idx, upper } => base(upper) - variable(idx),
            })
            .collect();
        let y = self
            .form
            .mapped_rows()
            .map(|i| i.map_or(0., |i| self.row_scale[i] * p.y[i] / scale))
            .collect();
        (x, y)
    }

    /// Test bounds, stationarity and duality in input units. Never allow
    /// a large objective constant to hide a failed relative gap check.
    fn optimum(&self, p: &Point, it: usize, tol: f64, timer: Instant) -> Option<IPMResult> {
        let lp = self.input;
        let (x, mut y) = self.reconstruct(p, p.tau, false);
        let sign = self.form.sign;
        let mut activity = vec![0.; y.len()];
        lp.a.mul_vec(&x, &mut activity);
        let mut s = vec![0.; x.len()];
        lp.a.mul_transpose_vec(&y, &mut s);
        for (r, c) in s.iter_mut().zip(lp.cost) {
            *r = sign * c - *r;
        }
        let mut pri = 0f64;
        let mut dual = 0f64;
        let mut bound = 0.;
        for (values, prices, lo, hi) in [
            (&activity, &mut y, lp.row_lower, lp.row_upper),
            (&x, &mut s, lp.col_lower, lp.col_upper),
        ] {
            for (i, r) in prices.iter_mut().enumerate() {
                let v = values[i];
                if !v.is_finite() || !r.is_finite() {
                    return None;
                }
                pri = pri.max(lo[i] - v).max(v - hi[i]);
                let side = if *r >= 0. { lo[i] } else { hi[i] };
                if side.is_finite() {
                    bound += *r * side;
                } else {
                    dual = dual.max(r.abs());
                }
                *r *= sign;
            }
        }
        let obj = dot(lp.cost, &x);
        let gap = (sign * obj - bound).abs();
        if !obj.is_finite()
            || !bound.is_finite()
            || !lp.offset.is_finite()
            || pri > tol
            || dual > tol
            || gap > tol * (1. + obj.abs().max(bound.abs()))
            || !(obj + lp.offset).is_finite()
            || !(sign * bound + lp.offset).is_finite()
        {
            return None;
        }
        // Costs use the column scale even when primal units were
        // changed to normalize a cone. Homogeneous values also carry τ.
        let unscale = |v: &[f64]| {
            (0..self.form.n_vars)
                .map(|j| v[j] / p.tau / self.col_scale[j])
                .collect()
        };
        Some(IPMResult {
            bounds: Some(self.form.multipliers(&s, unscale(&p.z), unscale(&p.t))),
            x,
            y,
            s,
            status: IPMStatus::Optimal,
            iterations: it,
            primal_objective: obj + lp.offset,
            dual_objective: sign * bound + lp.offset,
            primal_infeasibility: pri,
            dual_infeasibility: dual,
            complementarity_gap: gap,
            solve_time_secs: timer.elapsed().as_secs_f64(),
        })
    }

    fn certificate(&self, p: &Point, it: usize, timer: Instant) -> Option<IPMResult> {
        let lp = self.input;
        let (mut x, mut y) = self.reconstruct(p, p.kappa, true);
        for (i, v) in y.iter_mut().enumerate() {
            if (*v > 0. && !lp.row_lower[i].is_finite())
                || (*v < 0. && !lp.row_upper[i].is_finite())
            {
                *v = 0.;
            }
        }
        // A finite interval has zero recession in either direction.
        for (j, v) in x.iter_mut().enumerate() {
            if lp.col_lower[j].is_finite() && lp.col_upper[j].is_finite() {
                *v = 0.;
            }
        }
        let mut r = empty_result(x.len(), y.len(), IPMStatus::Infeasible, timer);
        if separates(lp, &y) {
            r.y = y;
        } else if improving_ray(lp, &x, None) || {
            let (base, _) = self.reconstruct(p, p.tau, false);
            improving_ray(lp, &x, Some(&base))
        } {
            r.x = x;
            r.status = IPMStatus::Unbounded;
        } else {
            return None;
        }
        r.iterations = it;
        r.solve_time_secs = timer.elapsed().as_secs_f64();
        Some(r)
    }
}

fn original<'a>(lp: &View<'a>) -> xepa_core::certificate::Model<'a> {
    xepa_core::certificate::Model {
        col_ptrs: lp.a.col_ptrs,
        row_indices: lp.a.row_indices,
        values: lp.a.values,
        row_lower: lp.row_lower,
        row_upper: lp.row_upper,
        col_lower: lp.col_lower,
        col_upper: lp.col_upper,
        cost: lp.cost,
        minimize: lp.minimize,
    }
}

fn separates(lp: &View<'_>, y: &[f64]) -> bool {
    xepa_core::certificate::separates(&original(lp), y)
}

fn improving_ray(lp: &View<'_>, d: &[f64], start: Option<&[f64]>) -> bool {
    xepa_core::certificate::improving_ray(&original(lp), d, start)
}

#[cfg(test)]
mod tests {
    use super::*;
    const INF: f64 = f64::INFINITY;
    fn column(rows: usize) -> CscMatrix {
        CscMatrix {
            num_rows: rows,
            num_cols: 1,
            col_ptrs: vec![0, rows],
            row_indices: (0..rows).collect(),
            values: vec![1.; rows],
        }
    }

    #[test]
    fn separates_boxes_and_rejects_false_conflicts() {
        let a = column(2);
        let mut lp = BoxedLpInput {
            a: &a,
            row_lower: &[3., -INF],
            row_upper: &[INF, 1.],
            col_lower: &[0.],
            col_upper: &[5.],
            cost: &[1.],
            offset: 0.,
            minimize: true,
        };
        assert!(!separates(&lp.view(), &[1., 0.]));
        assert!(!separates(&lp.view(), &[f64::NAN, 0.]));
        assert!(separates(&lp.view(), &[1., -1.]));
        let r = BoxedIpmSolver::with_defaults().solve_homogeneous(&lp, None);
        assert_eq!(r.status, IPMStatus::Infeasible);
        assert!(separates(&lp.view(), &r.y));
        lp.row_lower = &[1., -INF];
        assert!(!separates(&lp.view(), &[1., -1.]));
        lp.col_upper = &[INF];
        assert!(!separates(&lp.view(), &[1., -0.9999999999999999]));
    }

    #[test]
    fn checks_feasible_base_and_improving_ray() {
        let a = column(1);
        for minimize in [true, false] {
            let cost = [if minimize { -1. } else { 1. }];
            let mut lp = BoxedLpInput {
                a: &a,
                row_lower: &[-2.],
                row_upper: &[INF],
                col_lower: &[-1.],
                col_upper: &[INF],
                cost: &cost,
                offset: 4.,
                minimize,
            };
            let r = BoxedIpmSolver::with_defaults().solve_homogeneous(&lp, None);
            assert_eq!(r.status, IPMStatus::Unbounded);
            assert!(improving_ray(&lp.view(), &r.x, None));
            assert!(!improving_ray(&lp.view(), &[-1.], None));
            lp.row_lower = &[1.];
            assert!(!improving_ray(&lp.view(), &r.x, None));
            let shifted = BoxedIpmSolver::with_defaults().solve_homogeneous(&lp, None);
            assert_eq!(shifted.status, IPMStatus::Unbounded);
            assert!(improving_ray(&lp.view(), &shifted.x, Some(&[1.])));
            lp.row_upper = &[3.];
            assert!(!improving_ray(&lp.view(), &r.x, None));
        }
    }

    #[test]
    fn boxed_free_fixed_flipped_and_range() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 4,
            col_ptrs: vec![0, 2, 3, 4, 5],
            row_indices: vec![0, 1, 0, 0, 1],
            values: vec![1.; 5],
        };
        // x0+x1+2 in [3,7], x0+x3=5. Maximizing x3 minimizes x0.
        let lp = BoxedLpInput {
            a: &a,
            row_lower: &[3., 5.],
            row_upper: &[7., 5.],
            col_lower: &[-INF, 1., 2., -INF],
            col_upper: &[INF, 3., 2., 8.],
            cost: &[0., 1., 1., 1.],
            offset: -4.,
            minimize: false,
        };
        let r = BoxedIpmSolver::with_defaults().solve_homogeneous(&lp, None);
        assert_eq!(r.status, IPMStatus::Optimal, "iterations {}", r.iterations);
        assert!((r.primal_objective - 8.).abs() < 1e-7);
        assert!((r.dual_objective - 8.).abs() < 1e-7);
        assert!((r.x[0] + 2.).abs() < 1e-7);
        assert!((r.y[0] + 1.).abs() < 1e-7);
        assert!((r.y[1] - 1.).abs() < 1e-7);
        assert!((r.s[2] - 2.).abs() < 1e-7);
        let cancel = AtomicBool::new(true);
        assert_eq!(
            BoxedIpmSolver::with_defaults()
                .solve_homogeneous(&lp, Some(&cancel))
                .status,
            IPMStatus::Cancelled
        );
    }

    #[test]
    fn ranged_polygons_match_independent_vertex_enumeration() {
        // Every polygon contains the origin strictly. Enumerate all
        // intersections, including those at bounds, without a solver.
        let mut seed = 99181u64;
        let mut draw = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) % 15) as f64 - 7.
        };
        let mut failed = Vec::new();
        let cases = std::env::var("XEPA_POLYGON_CASES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1000)
            .max(1000);
        for case in 0..cases {
            let mut rows = vec![(1., 0., 5.), (-1., 0., 3.), (0., 1., 8.), (0., -1., 2.)];
            let mut lo = vec![];
            let mut hi = vec![];
            let mut values = vec![0.; 8];
            for i in 0..4 {
                let x = draw();
                let y = if x == 0. { 1. } else { draw() };
                values[i] = x;
                values[i + 4] = y;
                lo.push(-1. - draw().abs());
                hi.push(1. + draw().abs());
                rows.push((x, y, hi[i]));
                rows.push((-x, -y, -lo[i]));
            }
            let a = CscMatrix {
                num_rows: 4,
                num_cols: 2,
                col_ptrs: vec![0, 4, 8],
                row_indices: vec![0, 1, 2, 3, 0, 1, 2, 3],
                values,
            };
            let c = [draw(), draw()];
            let lp = BoxedLpInput {
                a: &a,
                row_lower: &lo,
                row_upper: &hi,
                col_lower: &[-3., -2.],
                col_upper: &[5., 8.],
                cost: &c,
                offset: 11.,
                minimize: case % 2 == 0,
            };
            let sign = if lp.minimize { 1. } else { -1. };
            let mut best = f64::INFINITY;
            for (i, &(a, b, r)) in rows.iter().enumerate() {
                for &(d, e, s) in &rows[..i] {
                    let det = a * e - b * d;
                    if det == 0. {
                        continue;
                    }
                    let x = (r * e - b * s) / det;
                    let y = (a * s - r * d) / det;
                    if rows.iter().all(|&(u, v, h)| u * x + v * y <= h + 1e-11) {
                        best = best.min(sign * (c[0] * x + c[1] * y));
                    }
                }
            }
            let r = BoxedIpmSolver::with_defaults().solve_homogeneous(&lp, None);
            if r.status != IPMStatus::Optimal {
                failed.push((case, r.status, r.iterations));
                continue;
            }
            let prices = r.bounds.as_ref().unwrap();
            for j in 0..2 {
                let (z, t) = (prices.lower[j], prices.upper[j]);
                assert!(z >= 0. && t >= 0.);
                assert!((sign * r.s[j] - z + t).abs() < 1e-6, "stationarity {case}");
                assert!(
                    (z * (r.x[j] - lp.col_lower[j])).abs() < 1e-6,
                    "lower {case}"
                );
                assert!(
                    (t * (lp.col_upper[j] - r.x[j])).abs() < 1e-6,
                    "upper {case}"
                );
            }
            let obj = sign * best + lp.offset;
            assert!((r.primal_objective - obj).abs() < 1e-6, "case {case}");
            assert!((r.dual_objective - obj).abs() < 1e-6, "case {case}");
        }
        assert!(
            failed.is_empty(),
            "{}/{cases}: {:?}",
            failed.len(),
            &failed[..failed.len().min(12)]
        );
    }
}
