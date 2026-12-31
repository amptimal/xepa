//! Sparse crossover for the signed-slack system A x + s = 0.
//! All pushes are proposals. LpSession recomputes the primal and dual
//! solution from a clean factorization before exposing a reusable basis.
use crate::{
    DualSimplexSolver, SimplexBasis, VarStatus,
    data::SimplexData,
    lu::{SparseLU, markowitz},
};
use std::time::Instant;
pub(crate) mod face;

/// Inverse diagonal of the barrier Hessian. A near-zero net reduced
/// cost need not mean a wide interior if both bound prices are large.
fn barrier_weight(left: f64, right: f64, z: f64, t: f64) -> Option<f64> {
    if !(z.is_finite() && t.is_finite() && z >= 0. && t >= 0.) {
        return None;
    }
    if left <= 0. || right <= 0. {
        return Some(0.);
    }
    let curvature = z / left + t / right;
    (curvature > 0.).then(|| curvature.recip())
}

/// Large bases amortize longer chains of sparse updates. On these
/// problems use stricter pivot checks and preserve the full-space
/// verification at the end of each attempt.
pub(crate) fn large(d: &SimplexData) -> bool {
    d.num_total > 2_000_000 || d.nnz() > 16_000_000
}

/// Rank selection and pivot safeguards must agree on the trial policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Attempt {
    pub width: f64,
    pub floor: f64,
    pub weighted: bool,
}

impl Attempt {
    pub fn standard(width: f64) -> Self {
        Self {
            width,
            floor: 1e-8,
            weighted: false,
        }
    }

    pub fn sequence(compact: bool, large: bool, total: usize) -> impl Iterator<Item = Self> {
        let initial = Self {
            weighted: large,
            ..Self::standard(1e-7)
        };
        // A failed exchange may reflect an inaccurate active set. Retry
        // with multiplier weights before falling back to a cold crash.
        let retry = !compact && !large && total >= 32_768;
        [1e-3, 1e-5]
            .into_iter()
            .filter(move |_| compact)
            .map(Self::standard)
            .chain([
                initial,
                Self {
                    floor: 1e-3,
                    ..initial
                },
            ])
            .chain(retry.then_some(Self {
                weighted: true,
                ..initial
            }))
    }
}

pub(crate) fn identify(
    d: &SimplexData,
    x: &[f64],
    y: &[f64],
    prices: Option<(&[f64], &[f64])>,
    end: Instant,
    attempt: Attempt,
) -> Option<(SimplexBasis, usize)> {
    identify_limited::<32_000_000>(d, x, y, prices, end, attempt)
}

// Bound each orientation of the active rank matrix and the cost of
// scanning the original matrix. Only entries on active rows in eligible
// columns need space in the rank kernel. Its fill budget is independent.
fn identify_limited<const MAX_RANK_NNZ: usize>(
    d: &SimplexData,
    x: &[f64],
    y: &[f64],
    prices: Option<(&[f64], &[f64])>,
    end: Instant,
    attempt: Attempt,
) -> Option<(SimplexBasis, usize)> {
    let n = d.num_cols;
    let m = d.num_rows;
    if m == 0
        || n == 0
        || d.nnz() > 256_000_000
        || Instant::now() >= end
        || x.len() != n
        || y.len() != m
        || x.iter().chain(y).any(|v| !v.is_finite())
    {
        return None;
    }
    let Attempt {
        width: tol,
        weighted,
        ..
    } = attempt;
    let mut values = x.to_vec();
    values.resize(d.num_total, 0.);
    for i in 0..m {
        if i % 4096 == 0 && (xepa_core::execution::cancelled() || Instant::now() >= end) {
            return None;
        }
        values[n + i] = -d.row_dot(i, &values);
    }
    let mut basis = crate::crash::slack_basis(d);
    let mut statuses = Vec::with_capacity(d.num_total);
    let mut dist = Vec::with_capacity(d.num_total);
    let mut residual = 0_f64;
    for (j, &v) in values.iter().enumerate() {
        let a = v - d.lower[j];
        let b = d.upper[j] - v;
        residual = residual.max(-a.min(b));
        dist.push(a.min(b));
        statuses.push(nearest(d, j, v));
    }
    drop(values);
    basis.var_status[..n].copy_from_slice(&statuses[..n]);
    let mut rows = vec![];
    let mut idx = vec![];
    let mut coeffs = vec![];
    let mut ptr = vec![0];
    let mut cols = vec![];
    let mut map = vec![usize::MAX; m];
    // Keep interior slacks basic. At a degenerate vertex a reduced
    // cost may round to either side of zero. Use the same relative
    // threshold for all columns, including those at their bounds.
    // This threshold controls membership in the candidate matrix only.
    // A near-feasible barrier iterate can miss the face by its
    // primal residual. Widen proposals only, never certificate checks.
    let tol = tol.max((4. * residual).min(1e-3));
    // Cleanup and the original-space certificate retain their tolerances.
    for i in 0..m {
        // Compare distance with the magnitude of the dual multiplier.
        // A strongly priced slack should be offered to rank selection
        // even when its activity missed the absolute width threshold.
        if dist[n + i] <= tol || (weighted && dist[n + i] <= y[i].abs()) {
            map[i] = rows.len();
            rows.push(i);
        }
    }
    let prices = prices.filter(|(z, t)| z.len() == n && t.len() == n);
    let mut candidates = Vec::new();
    for j in 0..n {
        if j % 4096 == 0 && (xepa_core::execution::cancelled() || Instant::now() >= end) {
            return None;
        }
        if statuses[j] == VarStatus::Fixed {
            continue;
        }
        let rc = (d.cost[j] - d.column_dot(j, y)).abs();
        let priced_bound = if weighted {
            dist[j] < rc && rc > tol
        } else {
            dist[j] <= tol && rc > tol * d.cost[j].abs().max(1.)
        };
        if priced_bound {
            continue;
        }
        // The signed reduced cost estimates the active bound price.
        // Free columns have infinite distance and receive first priority.
        let weight = prices
            .and_then(|(z, t)| barrier_weight(x[j] - d.lower[j], d.upper[j] - x[j], z[j], t[j]))
            .unwrap_or_else(|| dist[j].max(0.) / rc.max(1e-16));
        candidates.push((weight, j));
    }
    drop(dist);
    // Markowitz inserts each column at the head of its count list.
    // Supply the most complementary candidates last, so equally sparse
    // choices favor interior columns. Keep model order as a tie break.
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (k, (_, j)) in candidates.into_iter().enumerate() {
        if k % 4096 == 0 && (xepa_core::execution::cancelled() || Instant::now() >= end) {
            return None;
        }
        for (coordinate, coefficient) in d.column(j) {
            let i = map[coordinate];
            if i != usize::MAX {
                if idx.len() == MAX_RANK_NNZ {
                    return None;
                }
                idx.push(i);
                coeffs.push(coefficient);
            }
        }
        if idx.len() > *ptr.last().unwrap() {
            cols.push(j);
            ptr.push(idx.len());
        }
    }
    drop(map);
    if Instant::now() >= end || xepa_core::execution::cancelled() {
        return None;
    }
    let pairs = markowitz::independent_columns(rows.len(), &ptr, &idx, &coeffs, end)?;
    for &(r, c) in &pairs {
        let i = rows[r];
        basis.pivot(cols[c], i, statuses[n + i]);
    }
    Some((basis, pairs.len()))
}
use crate::lu::forrest::ForrestTomlin;
fn stable_column(column: &[f64], support: &[usize], pivot: f64) -> bool {
    let limit = 1e4 * pivot.abs();
    support
        .iter()
        .all(|&i| column[i].is_finite() && column[i].abs() <= limit)
}

struct Push {
    long_updates: bool,
    ft: Option<ForrestTomlin>,
    work: crate::lu::hyper::HyperWorkspace,
    indices: Vec<usize>,
    vals: Vec<f64>,
    column: Vec<f64>,
    support: Vec<usize>,
}
impl Push {
    fn solve(&mut self, d: &SimplexData, lu: &SparseLU, j: usize) {
        d.column_sparse(j, &mut self.indices, &mut self.vals);
        if let Some(ft) = self.ft.as_mut() {
            ft.form_spike(lu, &self.indices, &self.vals);
            ft.ftran_spike(lu, &mut self.column, &mut self.support);
            return;
        }
        lu.ftran_indexed(
            &self.indices,
            &self.vals,
            &mut self.column,
            &mut self.work,
            &mut self.support,
        );
    }
    fn exchange(
        &mut self,
        d: &SimplexData,
        b: &mut SimplexBasis,
        lu: &mut SparseLU,
        j: usize,
        k: usize,
        at: VarStatus,
    ) -> Option<bool> {
        if !self.column[k].is_finite() {
            return None;
        }
        // A cancellation in the transformed column may invalidate a
        // tentative pivot. Defer that coordinate to exact cleanup.
        if self.column[k].abs() < 1e-9 {
            return Some(false);
        }
        if self.long_updates
            && self.ft.is_none()
            && !stable_column(&self.column, &self.support, self.column[k])
        {
            return Some(false);
        }
        b.pivot(j, k, at);
        if let Some(ft) = self.ft.as_mut() {
            if !ft.replace(lu, k, self.column[k]) || ft.refactor(lu.initial_nnz) {
                *lu = DualSimplexSolver::with_defaults().factorize_basis(d, b)?;
                *ft = ForrestTomlin::new(lu);
            }
            return Some(true);
        }
        if !lu.update_positions(&self.column, k, self.support.iter().copied())
            || lu.ft_update_count >= if self.long_updates { 8192 } else { 1024 }
            || lu.ft_fill > (10 * lu.initial_nnz).clamp(650000, 9000000)
        {
            *lu = DualSimplexSolver::with_defaults().factorize_basis(d, b)?;
        }
        Some(true)
    }
}
fn nearest(d: &SimplexData, j: usize, v: f64) -> VarStatus {
    if d.lower[j] == d.upper[j] {
        VarStatus::Fixed
    } else if !d.lower[j].is_finite() && !d.upper[j].is_finite() {
        VarStatus::FreeNonbasic
    } else if v - d.lower[j] <= d.upper[j] - v {
        VarStatus::AtLower
    } else {
        VarStatus::AtUpper
    }
}

/// Experiments on very wide LPs can trade fewer pushes for many more
/// cleanup pivots. Keep the independently checked full pricing path as
/// the reference until a strategy improves total time across families.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WidePricing {
    Full,
    Face,
    Sift,
}

impl WidePricing {
    pub(crate) fn for_model(d: &SimplexData) -> Self {
        if d.num_cols < 8192 || d.num_rows == 0 || d.num_cols < 16 * d.num_rows {
            return Self::Full;
        }
        match std::env::var("XEPA_CROSSOVER_PRICING").as_deref() {
            Ok("face") => Self::Face,
            Ok("sift") => Self::Sift,
            _ => Self::Full,
        }
    }
}

/// Dual pushes merely propose a basis. On a very wide face keep the
/// original basics, columns away from bounds, sign violations, and the
/// nearest additional blocking candidates per unit column norm. The
/// primal pass and final simplex certification still see every column.
struct FaceRows {
    offsets: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl FaceRows {
    fn select(d: &SimplexData, b: &SimplexBasis, x: &[f64], rc: &[f64], tol: f64) -> Option<Self> {
        let (m, n) = (d.num_rows, d.num_cols);
        if m == 0 || n < 16 * m || n < 8192 {
            return None;
        }
        let mut keep = vec![false; n];
        let mut ranked = Vec::new();
        for j in 0..n {
            let margin = match b.var_status[j] {
                VarStatus::Fixed => continue,
                VarStatus::AtLower if (x[j] - d.lower[j]).abs() <= tol => rc[j],
                VarStatus::AtUpper if (x[j] - d.upper[j]).abs() <= tol => -rc[j],
                _ => 0.,
            };
            if margin > 0. && margin.is_finite() {
                let norm: f64 = d.column(j).map(|(_, a)| a.abs()).sum();
                if norm > 0. {
                    ranked.push((margin / norm, j));
                }
            } else {
                keep[j] = true;
            }
        }
        let limit = 3 * m;
        if ranked.len() < n / 2 + limit {
            return None;
        }
        ranked.select_nth_unstable_by(limit, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, j) in &ranked[..limit] {
            keep[j] = true;
        }
        drop(ranked);
        let mut offsets = Vec::with_capacity(m + 1);
        let mut entries = Vec::new();
        offsets.push(0);
        for i in 0..m {
            entries.extend(d.row(i).filter(|&(j, _)| keep[j]));
            offsets.push(entries.len());
        }
        Some(Self { offsets, entries })
    }
    fn row(&self, i: usize) -> &[(usize, f64)] {
        &self.entries[self.offsets[i]..self.offsets[i + 1]]
    }
}

pub(crate) fn push(
    d: &SimplexData,
    b: &mut SimplexBasis,
    lu: &mut SparseLU,
    x: &[f64],
    y: &[f64],
    end: Instant,
    attempt: Attempt,
) -> Option<(usize, usize)> {
    let n = d.num_cols;
    let m = d.num_rows;
    let size = d.num_total;
    // For tall problems with sparse factors the cost of repeated
    // refactorization can dominate even on a mostly logical basis.
    let structural = b.basic_vars.iter().filter(|&&j| j < n).count();
    let use_ft = match std::env::var("XEPA_FT").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => {
            ForrestTomlin::sparse_basis(m, lu.initial_nnz)
                || ((2_000..=200_000).contains(&m)
                    && structural >= m / 16
                    && lu.initial_nnz <= 5_000_000)
        }
    };
    let long_updates = attempt.weighted;
    let dual_floor = if long_updates { 1e-4 } else { 1e-8 };
    let primal_tol = if long_updates { 1e-9 } else { 1e-7 };
    let mut ws = Push {
        long_updates,
        ft: use_ft.then(|| ForrestTomlin::new(lu)),
        work: crate::lu::hyper::HyperWorkspace::new(m),
        indices: vec![],
        vals: vec![],
        column: vec![0.; m],
        support: vec![],
    };
    let mut z = x.to_vec();
    z.resize(size, 0.);
    for i in 0..m {
        z[n + i] = -d.row_dot(i, &z);
    }
    let mut rc: Vec<_> = (0..size).map(|j| d.cost[j] - d.column_dot(j, y)).collect();
    let face = match WidePricing::for_model(d) {
        WidePricing::Face | WidePricing::Sift => FaceRows::select(d, b, x, &rc, primal_tol),
        WidePricing::Full => None,
    };
    let mut rho = vec![0.; m];
    let mut rows = vec![];
    let mut alpha = vec![0.; size];
    let mut seen = vec![false; size];
    let mut touched = vec![];
    let mut dual = 0;
    let mut primal = 0;
    // Driving c_B - B^T y to zero one component at a time. Each move is
    // along B^-T e_k. If a nonbasic reduced cost hits zero first, pivot
    // that variable in instead. Other basic reduced costs are unchanged.
    let mut order = (0..m).collect::<Vec<_>>();
    // Correct large price errors first to avoid accumulating roundoff
    // on columns with nearly zero reduced costs.
    order.sort_by(|&a, &t| {
        rc[b.basic_vars[t]]
            .abs()
            .total_cmp(&rc[b.basic_vars[a]].abs())
    });
    for (num, k) in order.into_iter().enumerate() {
        if num % 32 == 0 && (xepa_core::execution::cancelled() || Instant::now() >= end) {
            return None;
        }
        let leave = b.basic_vars[k];
        let mut step = rc[leave];
        if !step.is_finite() {
            return None;
        }
        if step.abs() < 1e-7 {
            continue;
        }
        let at = nearest(d, leave, z[leave]);
        if let Some(ft) = ws.ft.as_mut() {
            ft.btran_unit(lu, k, &mut rho, &mut rows);
        } else {
            lu.btran_indexed_clean(&[k], &[1.], &mut rho, &mut ws.work, &mut rows);
        }
        for &i in &rows {
            let mut accumulate = |(j, coefficient): (usize, f64)| {
                if b.is_basic(j) || b.var_status[j] == VarStatus::Fixed {
                    return;
                }
                if !seen[j] {
                    seen[j] = true;
                    touched.push(j);
                }
                alpha[j] += rho[i] * coefficient;
            };
            if let Some(face) = &face {
                face.row(i).iter().copied().for_each(&mut accumulate);
            } else {
                d.row(i).for_each(&mut accumulate);
            }
            let j = n + i;
            if !b.is_basic(j) && b.var_status[j] != VarStatus::Fixed {
                alpha[j] = rho[i];
                touched.push(j);
            }
        }
        let mut enter = None;
        let sign = step.signum();
        let mut best = 0.;
        for &j in &touched {
            let a = alpha[j];
            if a.abs() <= dual_floor
                || (a * sign > 0. && b.var_status[j] == VarStatus::AtUpper)
                || (a * sign < 0. && b.var_status[j] == VarStatus::AtLower)
            {
                continue;
            }
            let t = (sign * rc[j] / a).max(0.);
            if t < step.abs() - 1e-12 || (t <= step.abs() && a.abs() > best) {
                step = sign * t;
                best = a.abs();
                enter = Some(j);
            }
        }
        for j in touched.drain(..) {
            rc[j] -= step * alpha[j];
            alpha[j] = 0.;
            seen[j] = false;
        }
        rc[leave] -= step;
        if let Some(j) = enter {
            if let Some(ft) = ws.ft.as_mut() {
                d.column_sparse(j, &mut ws.indices, &mut ws.vals);
                ft.form_spike(lu, &ws.indices, &ws.vals);
                ws.column[k] = d.column_dot(j, &rho);
            } else {
                ws.solve(d, lu, j);
            }
            // The transpose and forward solves must agree on the
            // pivot magnitude before extending a long update chain.
            let pivot = ws.column[k].abs();
            if long_updates && ws.ft.is_none() && (pivot - best).abs() > 1e-6 * pivot.max(best) {
                continue;
            }
            let exchanged = ws.exchange(d, b, lu, j, k, at)?;
            // The FT dual pass writes only the pivot, outside the support
            // of an ordinary forward solve. Leave no value for primal pushes.
            if ws.ft.is_some() {
                ws.column[k] = 0.;
            }
            if !exchanged {
                continue;
            }
            rc[j] = 0.;
            dual += 1;
        }
    }
    // Move each nonbasic interior coordinate to its indicated bound while
    // keeping A*x+s constant. A blocking basic variable takes its place.
    // Variables deferred by tight pivot thresholds enter a superbasic queue
    // for a second relaxed pass, and bounded nonbasics can flip across bounds
    // when unobstructed (push BFRT).
    let mut superbasics = Vec::new();
    for pass in 0..2 {
        let floor = if pass == 0 {
            attempt.floor
        } else {
            attempt.floor.min(1e-11)
        };
        let iter_len = if pass == 0 { size } else { superbasics.len() };
        for idx in 0..iter_len {
            let j = if pass == 0 { idx } else { superbasics[idx] };
            if idx % 32 == 0 && (xepa_core::execution::cancelled() || Instant::now() >= end) {
                return None;
            }
            let target = match b.var_status[j] {
                VarStatus::Basic => continue,
                VarStatus::AtLower | VarStatus::Fixed => d.lower[j],
                VarStatus::AtUpper => d.upper[j],
                VarStatus::FreeNonbasic => 0.,
            };
            let mut step = target - z[j];
            if !step.is_finite() {
                return None;
            }
            if step.abs() <= primal_tol {
                continue;
            }
            // Push BFRT: if j is bounded on both sides and the opposite bound is
            // strictly closer with negligible reduced cost, push toward it instead.
            if d.lower[j].is_finite()
                && d.upper[j].is_finite()
                && d.lower[j] < d.upper[j]
                && rc[j].abs() <= 1e-7 * d.cost[j].abs().max(1.0)
            {
                let alt_status = if b.var_status[j] == VarStatus::AtLower {
                    VarStatus::AtUpper
                } else {
                    VarStatus::AtLower
                };
                let alt_target = if alt_status == VarStatus::AtUpper {
                    d.upper[j]
                } else {
                    d.lower[j]
                };
                let alt_step = alt_target - z[j];
                if alt_step.abs() < step.abs() {
                    b.var_status[j] = alt_status;
                    step = alt_step;
                    if step.abs() <= primal_tol {
                        continue;
                    }
                }
            }
            ws.solve(d, lu, j);
            let mut leave = None;
            let sign = step.signum();
            let mut best = 0.;
            let mut had_tiny_blocker = false;
            // Harris two-pass test. Several basics can hit a bound within
            // the error of the incoming point. First bound the move by a
            // small absolute feasibility allowance and the entering bound.
            let mut relaxed = step.abs();
            for &k in &ws.support {
                let i = b.basic_vars[k];
                let a = ws.column[k] * sign;
                if a.abs() < floor {
                    if a.abs() > 1e-13 {
                        had_tiny_blocker = true;
                    }
                    continue;
                }
                let margin = if a > 0. {
                    z[i] - d.lower[i]
                } else {
                    d.upper[i] - z[i]
                };
                relaxed = relaxed.min((margin + 1e-9).max(0.) / a.abs());
            }
            // Take the strongest eligible pivot at its true bound. The
            // subsequent refactor and original-space checks stay strict.
            for &k in &ws.support {
                let a = ws.column[k] * sign;
                if a.abs() < floor || a.abs() <= best {
                    continue;
                }
                let i = b.basic_vars[k];
                let bound = if a > 0. { d.lower[i] } else { d.upper[i] };
                let t = ((z[i] - bound) / a).max(0.);
                if t <= relaxed {
                    step = sign * t;
                    best = a.abs();
                    leave = Some((k, nearest(d, i, bound)));
                }
            }
            if leave.is_none() && had_tiny_blocker && pass == 0 {
                superbasics.push(j);
                continue;
            }
            z[j] += step;
            for &k in &ws.support {
                z[b.basic_vars[k]] -= ws.column[k] * step;
            }
            if let Some((k, at)) = leave {
                if ws.exchange(d, b, lu, j, k, at)? {
                    primal += 1;
                } else if pass == 0 {
                    // Undo z move and defer j into the superbasic queue.
                    z[j] -= step;
                    for &k2 in &ws.support {
                        z[b.basic_vars[k2]] += ws.column[k2] * step;
                    }
                    superbasics.push(j);
                }
            }
        }
    }
    Some((dual, primal))
}

#[cfg(test)]
mod tests {
    use super::barrier_weight;

    #[test]
    fn primal_push_prefers_a_strong_pivot_only_within_the_feasibility_allowance() {
        use super::*;
        // Move x down from 1. The first row blocks at 0.5 with a tiny
        // pivot. The second offers a unit pivot at 0.5 - delta.
        for (delta, leaving) in [(1e-10, 1), (1e-3, 0)] {
            let d = SimplexData::from_raw(
                2,
                1,
                &[0, 2],
                &[0, 1],
                &[1e-4, 1.],
                &[0.],
                &[0.],
                &[f64::INFINITY],
                &[5e-5, 0.5 - delta],
                &[f64::INFINITY; 2],
            );
            let mut b = crate::crash::slack_basis(&d);
            let mut lu = DualSimplexSolver::with_defaults()
                .factorize_basis(&d, &b)
                .unwrap();
            let end = Instant::now() + std::time::Duration::from_secs(2);
            let counts = push(
                &d,
                &mut b,
                &mut lu,
                &[1.],
                &[0.; 2],
                end,
                Attempt::standard(1e-7),
            );
            assert_eq!(counts, Some((0, 1)));
            assert_eq!(b.basic_vars[leaving], 0);
        }
    }

    #[test]
    fn weighted_retry_only_changes_the_active_set_after_standard_attempts() {
        use super::Attempt;
        let seq = |small, large, n| Attempt::sequence(small, large, n).collect::<Vec<_>>();
        assert_eq!(seq(true, false, 200).len(), 4);
        assert_eq!(seq(false, false, 32_767).len(), 2);
        let medium = seq(false, false, 32_768);
        assert_eq!(medium.len(), 3);
        assert!(!medium[0].weighted && !medium[1].weighted);
        assert!(medium[2].weighted && medium[2].floor == medium[0].floor);
        assert!(medium[1].floor > medium[0].floor);
        let large = seq(false, true, 3_000_000);
        assert_eq!(large.len(), 2);
        assert!(large.iter().all(|a| a.weighted));
    }

    #[test]
    fn wide_dual_push_keeps_interior_columns_and_wrong_sign_prices() {
        use super::*;
        let n = 8192;
        let d = SimplexData::from_raw(
            1,
            n,
            &(0..=n).collect::<Vec<_>>(),
            &vec![0; n],
            &vec![1.; n],
            &vec![1.; n],
            &vec![0.; n],
            &vec![1.; n],
            &[1.],
            &[1.],
        );
        let b = crate::crash::slack_basis(&d);
        let mut x = vec![0.; n];
        x[100] = 0.5;
        let mut rc = vec![1.; n];
        rc[101] = -1.;
        rc[n - 1] = 1e-12;
        let face = FaceRows::select(&d, &b, &x, &rc, 1e-7).unwrap();
        assert_eq!(
            face.row(0),
            &[(0, 1.), (1, 1.), (100, 1.), (101, 1.), (n - 1, 1.)]
        );
    }

    #[test]
    fn long_updates_reject_disproportionate_columns() {
        use super::stable_column;
        let values = [1., -50., f64::NAN];
        assert!(stable_column(&values, &[0, 1], -0.01));
        assert!(!stable_column(&values, &[0, 1], 0.001));
        assert!(!stable_column(&values, &[2], 1.));
    }

    #[test]
    fn rank_budget_counts_only_live_rows_and_columns() {
        use super::*;
        use xepa_core::{lp::LpProblem, mps::parse_mps_str};
        let mps = "NAME  t\nROWS\n N obj\n G need\n L spare\nCOLUMNS\n x obj 4 need 1\n x spare 1\n y obj 7 need 1\n y spare 1\nRHS\n rhs need 1 spare 3\nBOUNDS\n UP b x 2\n UP b y 4\nENDATA\n";
        let mut p = LpProblem::from_parsed_mps(&parse_mps_str(mps).unwrap());
        let d = SimplexData::from_lp(&p);
        let end = Instant::now() + std::time::Duration::from_secs(2);
        assert_eq!(d.nnz(), 4);
        let x = [1., 0.];
        let y = [4., 0.];
        // Only the demand row and the interior first column survive.
        let (b, count) =
            identify_limited::<1>(&d, &x, &y, None, end, Attempt::standard(1e-7)).unwrap();
        assert_eq!(count, 1);
        assert!(b.is_basic(0) && b.is_basic(3));
        assert!(identify_limited::<0>(&d, &x, &y, None, end, Attempt::standard(1e-7)).is_none());
        // A zero reduced cost admits a second eligible column.
        p.cost[1] = 4.;
        let d = SimplexData::from_lp(&p);
        assert!(identify_limited::<1>(&d, &x, &y, None, end, Attempt::standard(1e-7)).is_none());
        assert!(identify_limited::<2>(&d, &x, &y, None, end, Attempt::standard(1e-7)).is_some());
    }

    #[test]
    fn both_prices_contribute_even_when_net_reduced_cost_is_zero() {
        assert_eq!(barrier_weight(1., 1., 2., 2.), Some(0.25));
        assert_eq!(barrier_weight(1., 1., 1., 1.), Some(0.5));
        assert_eq!(barrier_weight(f64::INFINITY, 2., 0., 4.), Some(0.5));
        assert_eq!(barrier_weight(-1e-12, 2., 1., 0.), Some(0.));
        assert_eq!(barrier_weight(1., 1., f64::NAN, 0.), None);
        assert_eq!(barrier_weight(1., 1., -1., 0.), None);
        assert_eq!(barrier_weight(1., 1., 0., 0.), None);
    }
}
