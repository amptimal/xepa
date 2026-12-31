//! Convex quadratic objectives in original model coordinates.
use super::*;
mod branch;
mod conditional;
mod coordinate;
use xepa_ipm::{BoxedIpmSolver, IPMSettings, IPMStatus};

fn quadratic_cost(offset: f64, cost: &[f64], x: &[f64], qx: impl Iterator<Item = f64>) -> f64 {
    xepa_core::certificate::dot(
        offset,
        x.iter()
            .zip(cost)
            .zip(qx)
            .flat_map(|((&v, &c), g)| [(c, v), (0.5 * g, v)]),
    )
}

/// Only outward-rounded box contradictions can discard a node
/// without a feasible point or an objective bound.
fn box_contradiction(p: &XepaModel, rows: &xepa_core::CsrMatrix, lo: &[f64], hi: &[f64]) -> bool {
    for i in 0..p.num_rows {
        let (cols, values) = rows.row_slice(i);
        let (mut low, mut high) = (0_f64, 0_f64);
        for (&j, &a) in cols.iter().zip(values) {
            let (l, h) = if a > 0. {
                (lo[j], hi[j])
            } else {
                (hi[j], lo[j])
            };
            low = a.mul_add(l, low).next_down();
            high = a.mul_add(h, high).next_up();
        }
        if low > p.row_upper[i] || high < p.row_lower[i] {
            return true;
        }
    }
    false
}

/// Minimize offset + c'x + x'diag(q)x/2 over a continuous linear model.
pub fn solve_diagonal(mut p: XepaModel, q: &[f64], o: XepaOptions) -> Result<XepaSolution, String> {
    o.validate()?;
    p.validate()?;
    if p.is_mip()
        || p.sense != ObjSense::Minimize
        || q.len() != p.num_cols
        || q.iter().any(|&d| !d.is_finite() || d < 0.)
    {
        return Err(
            "expected continuous minimization with finite nonnegative Hessian diagonal".into(),
        );
    }
    if o.seconds == 0. {
        return Ok(XepaSolution::empty(Status::Limit));
    }
    if q.iter().all(|&v| v == 0.) {
        return solve(p, o, None, None);
    }
    let start = Instant::now();
    if let Some(solution) = coordinate::try_solve(&p, q, o) {
        return Ok(solution);
    }
    let solver = BoxedIpmSolver::new(IPMSettings {
        time_limit_secs: (o.seconds - start.elapsed().as_secs_f64()).max(0.),
        tolerance: (o.tolerance * 0.0001).min(1e-12),
        ..Default::default()
    });
    let r = solver.solve_problem_diagonal(&p, q, xepa_core::execution::token().as_deref())?;
    if matches!(r.status, IPMStatus::TimeLimit | IPMStatus::Cancelled) {
        return Ok(XepaSolution::empty(Status::Limit));
    }
    let mut iterations = r.iterations;
    let mut candidate = r;
    let original_offset = p.offset;
    let linear = p.cost.clone();
    // A weakly active bound (zero multiplier at the solution) can leave
    // O(sqrt(mu)) error in x even at a tiny complementarity gap. Relax
    // only candidate weak bounds once and verify on the original model.
    for pass in 0..=1 {
        if candidate.x.len() != p.num_cols || candidate.y.len() != p.num_rows {
            return Err("missing QP point".into());
        }
        // Convexity makes the tangent LP a global lower estimator.
        let objective = quadratic_cost(
            original_offset,
            &linear,
            &candidate.x,
            q.iter().zip(&candidate.x).map(|(d, x)| d * x),
        );
        p.offset = original_offset;
        for j in 0..p.num_cols {
            let x = candidate.x[j];
            p.cost[j] = linear[j] + q[j] * x;
            p.offset -= 0.5 * q[j] * x * x;
        }
        let metrics = check_solution(&p, &candidate.x, &candidate.y).ok_or("nonfinite QP point")?;
        let mut col_dual = vec![0.; p.num_cols];
        p.a_matrix.matvec_transpose(&candidate.y, &mut col_dual);
        for (v, g) in col_dual.iter_mut().zip(&p.cost) {
            *v = *g - *v;
        }
        if metrics.acceptable(o.tolerance)
            && objective.is_finite()
            && (metrics.objective - objective).abs() <= o.tolerance * (1. + objective.abs())
            && candidate.dual_objective.is_finite()
            && (candidate.dual_objective - objective).abs() <= o.tolerance * (1. + objective.abs())
        {
            return Ok(XepaSolution {
                status: Status::Optimal,
                x: candidate.x,
                row_dual: candidate.y,
                col_dual,
                basis: None,
                objective,
                bound: candidate.dual_objective.min(objective),
                iterations,
                nodes: 0,
            });
        }
        let (mut lo, mut hi) = (p.col_lower.clone(), p.col_upper.clone());
        let near = o.tolerance.sqrt();
        let mut changed = false;
        for j in 0..p.num_cols {
            if pass > 0
                || q[j] == 0.
                || lo[j] == hi[j]
                || col_dual[j].abs() > near * (1. + p.cost[j].abs())
            {
                continue;
            }
            let x = candidate.x[j];
            if (x - lo[j]).abs() <= near * (1. + x.abs()) {
                lo[j] = f64::NEG_INFINITY;
                changed = true;
            }
            if (x - hi[j]).abs() <= near * (1. + x.abs()) {
                hi[j] = f64::INFINITY;
                changed = true;
            }
        }
        if !changed {
            return Err(format!(
                "uncertified QP ({:?}): {metrics:?}",
                candidate.status
            ));
        }
        let remaining = o.seconds - start.elapsed().as_secs_f64();
        if remaining <= 0. {
            return Ok(XepaSolution::empty(Status::Limit));
        }
        // Undo the tangent objective. Only the retry sees the relaxed
        // bounds. The next pass verifies against the original box.
        p.cost.copy_from_slice(&linear);
        p.offset = original_offset;
        std::mem::swap(&mut p.col_lower, &mut lo);
        std::mem::swap(&mut p.col_upper, &mut hi);
        let retry = BoxedIpmSolver::new(IPMSettings {
            time_limit_secs: remaining,
            tolerance: (o.tolerance * 0.0001).min(1e-12),
            ..Default::default()
        });
        let result = retry.solve_problem_diagonal(&p, q, xepa_core::execution::token().as_deref());
        std::mem::swap(&mut p.col_lower, &mut lo);
        std::mem::swap(&mut p.col_upper, &mut hi);
        candidate = result?;
        iterations += candidate.iterations;
        if matches!(
            candidate.status,
            IPMStatus::TimeLimit | IPMStatus::Cancelled
        ) {
            return Ok(XepaSolution::empty(Status::Limit));
        }
    }
    Err("uncertified QP".into())
}

// The linear master can be solved exactly while the epigraph still
// underestimates the quadratic cost. Test the original objective, using
// absolute tolerance alone at zero.
fn closes_gap(objective: f64, bound: f64, options: XepaOptions) -> bool {
    objective.is_finite()
        && bound.is_finite()
        && bound <= objective
        && objective - bound <= options.tolerance.max(options.gap * objective.abs())
}

/// Outer approximation for bounded separable convex mixed-integer models.
/// Each auxiliary variable represents q[j] * x[j]^2 / 2. The MILP relaxation
/// supplies lower bounds only. Incumbents are priced using the original
/// quadratic objective. Continuous columns can require many refinements.
pub fn solve_mixed_diagonal(
    mut p: XepaModel,
    q: &[f64],
    options: XepaOptions,
) -> Result<XepaSolution, String> {
    let start = Instant::now();
    options.validate()?;
    p.intersect_binary_bounds();
    p.validate()?;
    if !p.is_mip() {
        return solve_diagonal(p, q, options);
    }
    if p.sense != ObjSense::Minimize
        || q.len() != p.num_cols
        || q.iter().any(|&v| !v.is_finite() || v < 0.)
    {
        return Err("expected convex mixed-integer minimization".into());
    }
    if q.iter().all(|&v| v == 0.) {
        return solve(p, options, None, None);
    }
    if let Some(solution) = coordinate::try_solve(&p, q, options) {
        return Ok(solution);
    }
    outer_approximation(p, q, None, options, start)
}

/// Minimize a convex quadratic over a mixed-integer model. A signed
/// off-diagonal entry a contributes |a| (x_i + sign(a) x_j)^2 / 2,
/// using |a| of each diagonal. Only the original Q prices incumbents.
pub fn solve_mixed_sparse(
    mut p: XepaModel,
    q: &SparseHessian,
    options: XepaOptions,
) -> Result<XepaSolution, String> {
    if !p.is_mip() {
        return solve_sparse(p, q, options);
    }
    if q.couplings().is_empty() {
        return solve_mixed_diagonal(p, q.diagonal(), options);
    }
    let start = Instant::now();
    options.validate()?;
    p.intersect_binary_bounds();
    p.validate()?;
    if p.sense != ObjSense::Minimize || q.diagonal().len() != p.num_cols {
        return Err("expected convex minimization with a matching Hessian".into());
    }
    if let Some(solution) = conditional::try_solve(&p, q, options, start) {
        return Ok(solution);
    }
    if let Some(solution) = branch::try_solve(&p, q, options, start) {
        return Ok(solution);
    }
    outer_approximation(p, q.diagonal(), Some(q), options, start)
}

struct Square {
    i: usize,
    other: Option<(usize, f64)>,
    weight: f64,
}

impl Square {
    fn argument(&self, x: &[f64]) -> f64 {
        self.other
            .map_or(x[self.i], |(j, sign)| sign.mul_add(x[j], x[self.i]))
    }

    fn tangent(&self, slope: f64, conjugate: f64, epigraph: usize) -> LinearRow {
        let mut entries = vec![(self.i, -slope)];
        if let Some((j, sign)) = self.other {
            entries.push((j, -sign * slope));
        }
        entries.push((epigraph, 1.));
        LinearRow {
            entries,
            lower: -conjugate,
            upper: f64::INFINITY,
        }
    }
}

fn outer_approximation(
    mut p: XepaModel,
    q: &[f64],
    sparse: Option<&SparseHessian>,
    options: XepaOptions,
    start: Instant,
) -> Result<XepaSolution, String> {
    let n = p.num_cols;
    for (j, &d) in q.iter().enumerate() {
        if d > 0. && (!p.col_lower[j].is_finite() || !p.col_upper[j].is_finite()) {
            return Err("outer approximation needs bounded quadratic columns".into());
        }
    }
    let remainder = sparse.and_then(SparseHessian::diagonal_remainder);
    let general = sparse.filter(|_| remainder.is_none());
    let tangent = general.map(|h| (h, branch::Tangent::new(n)));
    let mut active = Vec::new();
    if general.is_none() {
        for (i, &weight) in remainder.as_deref().unwrap_or(q).iter().enumerate() {
            if weight > 0. {
                active.push(Square {
                    i,
                    other: None,
                    weight,
                });
            }
        }
        if let Some(h) = sparse {
            for &(i, j, a) in h.couplings() {
                active.push(Square {
                    i,
                    other: Some((j, a.signum())),
                    weight: a.abs(),
                });
            }
        }
    }
    let epigraphs = active.len() + usize::from(general.is_some());
    if n.saturating_add(epigraphs) > u32::MAX as usize {
        return Err("quadratic epigraph exceeds index range".into());
    }
    // Preserve the original column numbering. Epigraph columns have a
    // global zero lower bound, including when the variable can be negative.
    for j in 0..epigraphs {
        p.integrality.push(Integrality::Continuous);
        p.col_lower.push(0.);
        p.col_upper.push(f64::INFINITY);
        p.cost.push(1.);
        if !p.col_names.is_empty() {
            p.col_names.push(format!("epigraph_{j}"));
        }
        p.a_matrix.col_ptrs.push(p.a_matrix.nnz());
    }
    p.num_cols += epigraphs;
    p.a_matrix.ncols = p.num_cols;

    // Detect binary on/off indicators `l_i * z_i <= x_i <= u_i * z_i` (with
    // `x_i = 0` forced when `z_i = 0`, including semi-continuous UC generators)
    // for Perspective Cuts: `t_k >= slope * x_i - conjugate * z_i`.
    let handoff = xepa_presolve::PresolveHandoff::extract(&p);
    let mut indicator_bin: Vec<Option<usize>> = vec![None; n];
    for vb in &handoff.vubs {
        if vb.var < n
            && vb.bin < n
            && vb.var != vb.bin
            && vb.intercept.abs() <= 1e-12
            && vb.slope > 1e-8
            && p.col_lower[vb.var] >= -1e-12
            && indicator_bin[vb.var].is_none()
        {
            indicator_bin[vb.var] = Some(vb.bin);
        }
    }
    // Also detect semi-continuous VLB-paired indicators when `x_i >= l_i * z_i` and `x_i <= u_i * z_i`
    // has `p.col_lower[vb.var]` relaxed or shifted to 0 via `z_i = 0`.
    for vb in &handoff.vlbs {
        if vb.var < n
            && vb.bin < n
            && vb.var != vb.bin
            && vb.intercept.abs() <= 1e-12
            && vb.slope > 1e-8
            && p.col_lower[vb.var] >= -1e-12
            && p.col_upper[vb.var].is_finite()
            && indicator_bin[vb.var].is_none()
        {
            // Verify a matching VUB `x_i <= u_i * z_i` exists for the same binary `vb.bin`.
            if handoff.vubs.iter().any(|u| {
                u.var == vb.var && u.bin == vb.bin && u.intercept.abs() <= 1e-12 && u.slope > 1e-8
            }) {
                indicator_bin[vb.var] = Some(vb.bin);
            }
        }
    }

    // Single-Tree Lazy-Cut Outer Approximation via `xepa_mip::TreeObserver`:
    // separates exact outward-rounded quadratic tangent & perspective cuts live
    // inside ONE branch-and-bound tree whenever an integer incumbent is checked.
    let mut best = XepaSolution::empty(Status::Limit);
    best.bound = f64::NEG_INFINITY;
    let budget = options.seconds;
    let requested_gap = options.gap;
    let tol = options.tolerance;

    struct OaObserver<'a> {
        n: usize,
        q: &'a [f64],
        sparse: Option<&'a SparseHessian>,
        tangent: Option<(&'a SparseHessian, branch::Tangent)>,
        active: &'a [Square],
        indicator_bin: &'a [Option<usize>],
        model: &'a XepaModel,
        start: Instant,
        budget: f64,
        options: XepaOptions,
        pending: Vec<xepa_mip::cuts::Cut>,
        seen: std::collections::HashSet<(usize, u64)>,
        gradient: Vec<f64>,
        best_x: Vec<f64>,
        best_obj: f64,
        error: Option<String>,
    }

    impl xepa_mip::TreeObserver for OaObserver<'_> {
        fn progress(
            &mut self,
            _event: xepa_mip::MipProgressEvent,
            _best: Option<&[f64]>,
        ) -> xepa_mip::CallbackAction {
            if self.error.is_some()
                || self.start.elapsed().as_secs_f64() >= self.budget
                || xepa_core::execution::cancelled()
            {
                xepa_mip::CallbackAction::Interrupt
            } else {
                xepa_mip::CallbackAction::Continue
            }
        }

        fn separates_rows(&self) -> bool {
            true
        }

        fn accept_incumbent(&mut self, x: &[f64], lp_obj: f64) -> bool {
            self.pending.clear();
            let n = self.n;
            if x.len() < n {
                self.error = Some("short OA iterate".into());
                return false;
            }
            if let Some(h) = self.sparse {
                h.product(&x[..n], &mut self.gradient);
            } else {
                for j in 0..n {
                    self.gradient[j] = self.q[j] * x[j];
                }
            }
            let objective = quadratic_cost(
                self.model.offset,
                &self.model.cost,
                &x[..n],
                self.gradient.iter().copied(),
            );
            if !objective.is_finite() {
                self.error = Some("quadratic cost overflow".into());
                return false;
            }
            if self.best_x.is_empty() || objective < self.best_obj {
                self.best_obj = objective;
                self.best_x = x[..n].to_vec();
            }
            // Reserve half of the requested error for the master search.
            let allowance = self
                .options
                .tolerance
                .max(self.options.gap * objective.abs());
            if objective - lp_obj <= 0.5 * allowance {
                return true;
            }

            if let Some((h, tangent)) = self.tangent.as_mut() {
                let Some(cut) = tangent.epigraph(self.model, h, &x[..n], &self.gradient) else {
                    self.error = Some("cannot enclose quadratic tangent".into());
                    return false;
                };
                let lhs = cut
                    .entries
                    .iter()
                    .fold(0_f64, |sum, &(j, a)| a.mul_add(x[j], sum));
                if lhs < cut.lower - 1e-7 * (1.0 + cut.lower.abs()) {
                    let indices: Vec<usize> = cut.entries.iter().map(|&(j, _)| j).collect();
                    let mut coefficients: Vec<f64> = cut.entries.iter().map(|&(_, a)| a).collect();
                    let norm = coefficients
                        .iter()
                        .map(|v| v * v)
                        .sum::<f64>()
                        .sqrt()
                        .max(1.0);
                    for v in &mut coefficients {
                        *v /= norm;
                    }
                    self.pending.push(xepa_mip::cuts::Cut {
                        indices,
                        coefficients,
                        rhs: cut.lower / norm,
                        sense: xepa_mip::cuts::CutSense::Ge,
                        efficacy: ((cut.lower - lhs) / norm).max(1e-6),
                        cut_type: xepa_mip::cuts::CutType::Callback,
                        age: 0,
                    });
                }
            }
            for (k, square) in self.active.iter().enumerate() {
                let argument = square.argument(x);
                let slope = square.weight * argument;
                if !slope.is_finite() {
                    self.error = Some("quadratic slope overflow".into());
                    return false;
                }
                if slope == 0.0 {
                    continue;
                }
                let conjugate = (((slope.abs() / square.weight).next_up() * slope.abs()).next_up()
                    * 0.5)
                    .next_up();
                if !conjugate.is_finite() {
                    self.error = Some("quadratic intercept overflow".into());
                    return false;
                }
                let epi_col = n + k;
                // Strengthen into a Perspective Cut when `square` is a single diagonal
                // term `0.5 * w * x_i^2` controlled by binary indicator `z_i`:
                //   `t_k - slope * x_i + conjugate * z_i >= 0`
                let perspective_z = if square.other.is_none() {
                    self.indicator_bin[square.i]
                } else {
                    None
                };
                let (mut indices, mut coefficients, rhs) = if let Some(z_col) = perspective_z {
                    let lhs_p = x[epi_col] - slope * x[square.i] + conjugate * x[z_col];
                    if lhs_p >= -1e-7 * (1.0 + conjugate) {
                        continue;
                    }
                    (
                        vec![square.i, z_col, epi_col],
                        vec![-slope, conjugate, 1.0],
                        0.0,
                    )
                } else {
                    if slope.mul_add(argument, -conjugate) <= x[epi_col] + 1e-7 * (1.0 + conjugate)
                    {
                        continue;
                    }
                    let row = square.tangent(slope, conjugate, epi_col);
                    let idxs: Vec<usize> = row.entries.iter().map(|&(j, _)| j).collect();
                    let coefs: Vec<f64> = row.entries.iter().map(|&(_, a)| a).collect();
                    (idxs, coefs, row.lower)
                };
                let norm = coefficients
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
                    .max(1.0);
                for v in &mut coefficients {
                    *v /= norm;
                }
                let lhs_scaled: f64 = indices
                    .iter()
                    .zip(&coefficients)
                    .map(|(&j, &a)| a * x[j])
                    .sum();
                let rhs_scaled = rhs / norm;
                let slope_key = (slope * 1e6)
                    .round()
                    .clamp(i64::MIN as f64, i64::MAX as f64) as i64
                    as u64;
                if lhs_scaled < rhs_scaled - 1e-7 && self.seen.insert((k, slope_key)) {
                    // Ensure sorted unique column order.
                    if indices.len() == 3 && indices[0] > indices[1] {
                        indices.swap(0, 1);
                        coefficients.swap(0, 1);
                    }
                    self.pending.push(xepa_mip::cuts::Cut {
                        indices,
                        coefficients,
                        rhs: rhs_scaled,
                        sense: xepa_mip::cuts::CutSense::Ge,
                        efficacy: (rhs_scaled - lhs_scaled).max(1e-6),
                        cut_type: xepa_mip::cuts::CutType::Callback,
                        age: 0,
                    });
                }
            }
            self.pending.is_empty()
        }

        fn take_rows(&mut self) -> Vec<xepa_mip::cuts::Cut> {
            std::mem::take(&mut self.pending)
        }
    }

    let remaining = budget - start.elapsed().as_secs_f64();
    if remaining <= 0.0 || xepa_core::execution::cancelled() {
        return Ok(best);
    }
    let mip_cfg = xepa_mip::MipConfig {
        time_limit: std::time::Duration::from_secs_f64(remaining.max(0.0)),
        gap_tolerance: requested_gap * 0.5,
        abs_gap_tolerance: tol * 0.5,
        threads: options.threads.max(1),
        ..Default::default()
    };
    let mut mip = xepa_mip::MipSolver::with_config(p.clone(), mip_cfg);
    let mut observer = OaObserver {
        n,
        q,
        sparse,
        tangent,
        active: &active,
        indicator_bin: &indicator_bin,
        model: &p,
        start,
        budget,
        options,
        pending: Vec::new(),
        seen: std::collections::HashSet::new(),
        gradient: vec![0.0; n],
        best_x: Vec::new(),
        best_obj: f64::INFINITY,
        error: None,
    };
    let r = mip.solve_observed(&mut observer);
    if let Some(err) = observer.error {
        return Err(err);
    }
    best.nodes = r.stats.nodes_explored;
    if !observer.best_x.is_empty() {
        best.x = observer.best_x;
        best.objective = observer.best_obj;
        best.status = Status::Feasible;
    }
    if r.lower_bound.is_finite() {
        best.bound = best.bound.max(r.lower_bound);
    }
    if r.status == xepa_mip::MipStatus::Infeasible {
        if !best.x.is_empty() {
            return Err("outer approximation excluded incumbent".into());
        }
        best.status = Status::Infeasible;
        return Ok(best);
    }
    if !best.x.is_empty() {
        let scale = best.objective.abs().max(1.0);
        if best.bound > best.objective + tol * scale {
            return Err("inconsistent outer approximation bound".into());
        }
        if closes_gap(best.objective, best.bound, options) {
            best.status = Status::Optimal;
        }
    } else if r.status != xepa_mip::MipStatus::TimeLimit
        && r.status != xepa_mip::MipStatus::NodeLimit
    {
        best.status = Status::Unresolved;
    }
    Ok(best)
}

/// Continuous convex minimization with a certified symmetric Hessian.
/// Check the supporting LP using the original unscaled Q and coordinates.
pub fn solve_sparse(
    mut p: XepaModel,
    q: &SparseHessian,
    o: XepaOptions,
) -> Result<XepaSolution, String> {
    p.validate()?;
    o.validate()?;
    if p.is_mip() || p.sense != ObjSense::Minimize || q.diagonal().len() != p.num_cols {
        return Err("expected continuous minimization with a matching Hessian".into());
    }
    if q.couplings().is_empty() {
        return solve_diagonal(p, q.diagonal(), o);
    }
    if o.seconds == 0. || xepa_core::execution::cancelled() {
        return Ok(XepaSolution::empty(Status::Limit));
    }
    let solver = BoxedIpmSolver::new(IPMSettings {
        time_limit_secs: o.seconds,
        tolerance: (o.tolerance * 0.0001).min(1e-12),
        ..Default::default()
    });
    let r = solver.solve_problem_quadratic(&p, q, xepa_core::execution::token().as_deref())?;
    if matches!(r.status, IPMStatus::TimeLimit | IPMStatus::Cancelled) {
        return Ok(XepaSolution::empty(Status::Limit));
    }
    if r.x.len() != p.num_cols || r.y.len() != p.num_rows || !r.dual_objective.is_finite() {
        return Err(format!(
            "missing sparse quadratic solution ({:?})",
            r.status
        ));
    }
    let mut grad = vec![0.; p.num_cols];
    q.product(&r.x, &mut grad);
    let objective = quadratic_cost(p.offset, &p.cost, &r.x, grad.iter().copied());
    for ((c, &v), &x) in p.cost.iter_mut().zip(&grad).zip(&r.x) {
        p.offset -= 0.5 * v * x;
        *c += v;
    }
    let metrics = check_solution(&p, &r.x, &r.y).ok_or("nonfinite supporting LP")?;
    let gap = o.tolerance * (1. + objective.abs());
    if !metrics.acceptable(o.tolerance)
        || !objective.is_finite()
        || (metrics.objective - objective).abs() > gap
        || (r.dual_objective - objective).abs() > gap
    {
        return Err(format!(
            "uncertified sparse QP ({:?}): {metrics:?}",
            r.status
        ));
    }
    p.a_matrix.matvec_transpose(&r.y, &mut grad);
    for (d, &c) in grad.iter_mut().zip(&p.cost) {
        *d = c - *d;
    }
    Ok(XepaSolution {
        status: Status::Optimal,
        x: r.x,
        row_dual: r.y,
        col_dual: grad,
        objective,
        bound: r.dual_objective.min(objective),
        iterations: r.iterations,
        nodes: 0,
        basis: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_pair_outer_bounds_hold_without_the_small_search() {
        let text = "NAME pair\nROWS\n N cost\n E sum\nCOLUMNS\n x sum 1\n y sum 1\nRHS\n b sum 4\nBOUNDS\n UI u x 3\n UI u y 4\nENDATA\n";
        let p = XepaModel::from_owned_mps(xepa_core::mps::parse_mps_str(text).unwrap());
        assert!(p.is_mip());
        for (a, target) in [(-1., 4.), (1., 12.)] {
            let q = SparseHessian::from_upper(&CscMatrix::from_raw(
                vec![0, 1, 3],
                vec![0, 0, 1],
                vec![2., a, 2.],
                2,
                2,
            ))
            .unwrap();
            let r = outer_approximation(
                p.clone(),
                q.diagonal(),
                Some(&q),
                XepaOptions {
                    gap: 0.,
                    ..Default::default()
                },
                Instant::now(),
            )
            .unwrap();
            assert_eq!(r.status, Status::Optimal);
            assert!((r.objective - target).abs() < 1e-8 && (r.bound - target).abs() < 1e-8);
        }
    }

    #[test]
    fn general_psd_outer_bounds_match_enumeration_on_signed_boxes() {
        let text = "NAME gram\nROWS\n N cost\n E sum\nCOLUMNS\n x sum 1\n y sum 1\nRHS\n b sum 2\nBOUNDS\n LI u x -3\n UI u x 5\n LI u y -3\n UI u y 5\nENDATA\n";
        let mut p = XepaModel::from_owned_mps(xepa_core::mps::parse_mps_str(text).unwrap());
        assert!(p.is_mip());
        for a in [-3., -1.5, 1.5, 3.] {
            for d in [a * a, a * a + 1.] {
                let q = SparseHessian::from_upper(&CscMatrix::from_raw(
                    vec![0, 1, 3],
                    vec![0, 0, 1],
                    vec![1., a, d],
                    2,
                    2,
                ))
                .unwrap();
                assert!(q.diagonal_remainder().is_none());
                for c in [-8., 0., 4.] {
                    p.cost[0] = c;
                    let optimum = (-3..=5)
                        .map(|j| {
                            let x = j as f64;
                            let y = 2. - x;
                            c * x + 0.5 * (x * x + d * y * y) + a * x * y
                        })
                        .fold(f64::INFINITY, f64::min);
                    let opts = XepaOptions {
                        gap: 0.,
                        ..Default::default()
                    };
                    for r in [
                        outer_approximation(
                            p.clone(),
                            q.diagonal(),
                            Some(&q),
                            opts,
                            Instant::now(),
                        )
                        .unwrap(),
                        solve_mixed_sparse(p.clone(), &q, opts).unwrap(),
                    ] {
                        assert_eq!(r.status, Status::Optimal, "a={a}, d={d}, c={c}");
                        assert!((r.objective - optimum).abs() < 1e-7);
                        assert!(r.bound <= optimum + 1e-8 && r.bound >= optimum - 1e-7);
                    }
                }
            }
        }
    }
}
